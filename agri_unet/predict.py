"""Map a whole season folder with a trained checkpoint. No labels needed.

Outputs in --out:
  crop_map.tif       uint8 class index (255 = never observed clear)
  confidence.tif     uint8 0-100, probability of the chosen class
  crop_map.png       quicklook with legend
  map_summary.json   area per class, dates, checkpoint provenance
  fields.csv         per-polygon class shares (only with --fields)
  <tag>.json/.md     scores against labelled fields (only with --score and --config)
"""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import rasterio
import torch

from . import BAND_ORDER, IGNORE
from .features import reflectance
from .models import TemporalUNet, head_parents
from .season import grid_of, list_dates, read_date

BANDS_10M = ["B02", "B03", "B04", "B08"]
BANDS_20M = ["B05", "B06", "B07", "B8A", "B11", "B12"]
SCL_VALID = [4, 5, 6, 7]
PALETTE = {"bag": (142, 68, 173), "zeytinlik_meyvelik": (39, 174, 96),
           "yillik_tarla_sebze": (241, 196, 15), "tarim_disi": (189, 195, 199)}


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location="cpu")
    classes = list(ckpt["classes"])
    model = TemporalUNet(len(BAND_ORDER), len(classes), ckpt.get("base_width", 32),
                         parents=head_parents(ckpt, classes))
    model.load_state_dict(ckpt["model"])
    meta = {k: ckpt[k] for k in ("trained_on", "label_source", "epochs") if k in ckpt}
    return model.to(device).eval(), classes, meta


def season_cube(dates, cache_dir: Path, bands_10m, bands_20m, scl_valid, log=print):
    """Disk-backed [T, C, H, W] uint16 cube + [T, H, W] validity for the whole scene."""
    _, width, height, _ = grid_of(dates[0])
    cube = np.lib.format.open_memmap(cache_dir / "cube.npy", mode="w+", dtype=np.uint16,
                                     shape=(len(dates), len(BAND_ORDER), height, width))
    valid = np.lib.format.open_memmap(cache_dir / "valid.npy", mode="w+", dtype=bool,
                                      shape=(len(dates), height, width))
    for t, d in enumerate(dates):
        cube[t], valid[t] = read_date(d, bands_10m, bands_20m, scl_valid)
        log(f"  read {d.day} ({t + 1}/{len(dates)})")
    return cube, valid


def tile_origins(total: int, tile: int, stride: int) -> list[int]:
    if total <= tile:
        return [0]
    out = list(range(0, total - tile + 1, stride))
    if out[-1] != total - tile:
        out.append(total - tile)
    return out


@torch.no_grad()
def predict_probabilities(model, cube, valid, doy, n_classes, device, tile=128, stride=64,
                          batch_size=4, log=print) -> np.ndarray:
    """Overlapping tiles, averaged softmax. Returns float32 [K, H, W]."""
    t, c, h, w = cube.shape
    th, tw = min(tile, h), min(tile, w)
    pad_h, pad_w = (-th) % 8, (-tw) % 8          # U-Net needs multiples of 8
    acc = np.zeros((n_classes, h, w), dtype=np.float32)
    hits = np.zeros((h, w), dtype=np.float32)
    origins = [(r, col) for r in tile_origins(h, th, stride) for col in tile_origins(w, tw, stride)]
    doy_t = torch.from_numpy(np.asarray(doy, dtype=np.int64))
    for i in range(0, len(origins), batch_size):
        chunk = origins[i:i + batch_size]
        xb = np.stack([reflectance(cube[:, :, r:r + th, col:col + tw]) for r, col in chunk])
        vb = np.stack([valid[:, r:r + th, col:col + tw] for r, col in chunk])
        xb, vb = torch.from_numpy(xb), torch.from_numpy(vb)
        if pad_h or pad_w:
            xb = torch.nn.functional.pad(xb, (0, pad_w, 0, pad_h))
            vb = torch.nn.functional.pad(vb, (0, pad_w, 0, pad_h))
        logits = model(xb.to(device), vb.to(device),
                       doy_t[None].expand(len(chunk), -1).to(device))
        prob = torch.softmax(logits, dim=1)[:, :, :th, :tw].cpu().numpy()
        for (r, col), p in zip(chunk, prob):
            acc[:, r:r + th, col:col + tw] += p
            hits[r:r + th, col:col + tw] += 1
        if (i // batch_size) % 50 == 0:
            log(f"  tiles {min(i + batch_size, len(origins))}/{len(origins)}")
    return acc / np.maximum(hits, 1)


def write_maps(out_dir: Path, prob, observed, transform, crs, classes):
    cls = prob.argmax(axis=0).astype(np.uint8)
    conf = np.round(prob.max(axis=0) * 100).astype(np.uint8)
    cls[~observed] = IGNORE
    conf[~observed] = 0
    profile = dict(driver="GTiff", dtype="uint8", count=1, width=cls.shape[1],
                   height=cls.shape[0], crs=crs, transform=transform, compress="deflate",
                   tiled=True, blockxsize=256, blockysize=256)
    with rasterio.open(out_dir / "crop_map.tif", "w", nodata=IGNORE, **profile) as dst:
        dst.write(cls, 1)
        dst.update_tags(classes=json.dumps(classes))
        dst.write_colormap(1, {i: (*PALETTE.get(c, (52, 152, 219)), 255)
                               for i, c in enumerate(classes)})
    with rasterio.open(out_dir / "confidence.tif", "w", **profile) as dst:
        dst.write(conf, 1)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
        rgb = np.full((*cls.shape, 3), 255, dtype=np.uint8)
        for i, c in enumerate(classes):
            rgb[cls == i] = PALETTE.get(c, (52, 152, 219))
        fig, ax = plt.subplots(figsize=(10, 10 * cls.shape[0] / max(cls.shape[1], 1)))
        ax.imshow(rgb)
        ax.axis("off")
        ax.legend(handles=[Patch(color=np.array(PALETTE.get(c, (52, 152, 219))) / 255, label=c)
                           for c in classes], loc="lower left")
        fig.tight_layout()
        fig.savefig(out_dir / "crop_map.png", dpi=150)
        plt.close(fig)
    except ImportError:
        pass
    return cls, conf


def field_table(out_dir: Path, cls, conf, field_index, field_ids, classes) -> list[dict]:
    rows = []
    for i, fid in enumerate(field_ids):
        sel = (field_index == i) & (cls != IGNORE)
        if not sel.any():
            continue
        counts = np.bincount(cls[sel], minlength=len(classes))
        row = {"field_id": fid, "predicted_class": classes[int(counts.argmax())],
               "pixels": int(sel.sum()), "mean_confidence": round(float(conf[sel].mean()), 1)}
        row.update({f"share_{c}": round(float(counts[k] / sel.sum()), 3)
                    for k, c in enumerate(classes)})
        rows.append(row)
    if rows:
        with open(out_dir / "fields.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows


def run(season_dir, checkpoint, out_dir, fields_paths=None, cfg=None, score_tag=None,
        tile=128, stride=64, batch_size=4, cache_dir=None, log=print) -> dict:
    from .dataset import project_fields, rasterize_fields
    from .labels import field_labels, load_fields, load_negatives
    from .metrics import evaluate, save_report

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes, ckpt_meta = load_checkpoint(checkpoint, device)
    dates = list_dates(season_dir)
    transform, width, height, crs = grid_of(dates[0])
    b10 = (cfg or {}).get("bands_10m", BANDS_10M)
    b20 = (cfg or {}).get("bands_20m", BANDS_20M)
    scl = (cfg or {}).get("scl_valid", SCL_VALID)

    with tempfile.TemporaryDirectory(dir=cache_dir, ignore_cleanup_errors=True) as tmp:
        cube, valid = season_cube(dates, Path(tmp), b10, b20, scl, log)
        prob = predict_probabilities(model, cube, valid, [d.doy for d in dates],
                                     len(classes), device, tile, stride, batch_size, log)
        observed = np.asarray(valid).any(axis=0)
        del cube, valid
    cls, conf = write_maps(out_dir, prob, observed, transform, crs, classes)

    px_ha = abs(transform.a * transform.e) / 1e4
    summary = {"checkpoint": str(checkpoint), **ckpt_meta, "classes": classes,
               "dates": [d.day for d in dates], "crs": str(crs), "size_px": [width, height],
               "area_ha": {c: round(float((cls == i).sum() * px_ha), 1)
                           for i, c in enumerate(classes)},
               "not_observed_ha": round(float((cls == IGNORE).sum() * px_ha), 1),
               "mean_confidence": round(float(conf[cls != IGNORE].mean()), 1)
               if (cls != IGNORE).any() else None}

    if fields_paths or (cfg and score_tag):
        paths = fields_paths or cfg["paths"]["field_geometries"]
        fields = load_fields(paths)
        labels = {}
        if cfg and score_tag:
            labels, source = field_labels(cfg, fields)
            neg = cfg["labels"].get("negative_class")
            if neg in classes and cfg["paths"].get("negative_geometries"):
                negatives = load_negatives(cfg["paths"]["negative_geometries"])
                fields.update(negatives)
                labels.update({f: neg for f in negatives})
        buffer_m = cfg["sampling"]["interior_buffer_m"] if cfg else 7.1
        wanted = labels if labels else {f: None for f in fields}
        projected = project_fields(fields, wanted, crs, buffer_m)
        index, ids = rasterize_fields(projected, transform, width, height, 1)
        rows = field_table(out_dir, cls, conf, index, ids, classes)
        summary["fields_read"] = len(rows)
        if labels:
            keep = [i for i, f in enumerate(ids) if labels[f] in classes]
            fc = np.full(len(ids), -1, dtype=np.int64)
            for i in keep:
                fc[i] = classes.index(labels[ids[i]])
            sel = (index >= 0) & (cls != IGNORE)
            sel &= fc[np.clip(index, 0, None)] >= 0
            result = evaluate(fc[index[sel]], cls[sel].astype(np.int64), index[sel], fc, classes,
                              prob[:, sel].T, cfg["labels"].get("negative_class"))
            saw_local = any("local fields" in s for s in ckpt_meta.get("trained_on", []))
            meta = {"model": score_tag, "label_source": source, **ckpt_meta,
                    "fields": int(len(np.unique(index[sel]))), "pixels": int(sel.sum()),
                    "held_out": not saw_local,
                    "note": ("checkpoint was trained on these fields: NOT a test"
                             if saw_local else
                             "checkpoint never saw this region: transfer test")}
            save_report(out_dir, score_tag, result, classes, meta)
            summary["score"] = {"tag": score_tag, "held_out": not saw_local,
                                "field_macro_f1": result["field"]["macro_f1"],
                                "crop_field_macro_f1": result.get("crop_field", {})
                                .get("macro_f1"),
                                "pixel_macro_iou": result["pixel"]["macro_iou"]}

    (out_dir / "map_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                              encoding="utf-8")
    log(json.dumps({k: summary[k] for k in ("area_ha", "mean_confidence") if k in summary},
                   ensure_ascii=False))
    return summary


def main(argv=None) -> int:
    import argparse
    from .config import load_config, parse_overrides

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--season-dir", help="defaults to paths.season_dir of --config")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fields", nargs="*", help="GeoJSON polygons to summarise (no labels needed)")
    ap.add_argument("--config", help="needed for --score and custom band settings")
    ap.add_argument("--score", metavar="TAG",
                    help="score the map against the config's labelled fields, save as TAG")
    ap.add_argument("--stride", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--cache-dir", default=None, help="local scratch for the scene cube")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args(argv)
    cfg = load_config(args.config, parse_overrides(args.set)) if args.config else None
    season = args.season_dir or (cfg and cfg["paths"]["season_dir"])
    if not season:
        ap.error("--season-dir or --config is required")
    if args.score and not cfg:
        ap.error("--score needs --config")
    run(season, args.checkpoint, args.out, args.fields, cfg, args.score,
        stride=args.stride, batch_size=args.batch_size, cache_dir=args.cache_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
