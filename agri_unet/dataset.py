"""Build the training dataset from season rasters + labelled field polygons.

Outputs in paths.dataset_dir:
  pixels.npz      per-pixel time series for RF / TempCNN
  patches.npz     128x128 time-series patches with sparse label masks for U-Net
  manifest.json   counts, class distribution, folds, provenance
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyproj
from rasterio import features
import shapely
from shapely.geometry import shape

from . import BAND_ORDER, IGNORE
from .labels import field_labels, load_fields, load_negatives
from .season import grid_of, list_dates, read_date


BUILDER_VERSION = 2      # bump when folds or sampling change; run_all rebuilds on mismatch


# -- geometry -----------------------------------------------------------------

def project_fields(fields, labels, crs, buffer_m: float):
    """field_id -> (interior polygon in raster CRS, original projected polygon)."""
    tr = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform

    def project(coords):
        return np.column_stack(tr(coords[:, 0], coords[:, 1]))
    out = {}
    for fid in sorted(labels):
        geom = shapely.transform(shape(fields[fid].geometry), project)
        if not geom.is_valid:
            geom = geom.buffer(0)
        inner = geom.buffer(-buffer_m) if buffer_m else geom
        if not inner.is_empty:
            out[fid] = (inner, geom)
    return out


def rasterize_fields(projected, transform, width, height, min_pixels: int):
    """Field index raster (-1 = none). Pixels claimed by two fields are dropped."""
    ids = sorted(projected)
    index = np.full((height, width), -1, dtype=np.int32)
    claims = np.zeros((height, width), dtype=np.uint8)
    for i, fid in enumerate(ids):
        mask = features.rasterize([(projected[fid][0], 1)], out_shape=(height, width),
                                  transform=transform, fill=0, all_touched=False,
                                  dtype="uint8").astype(bool)
        claims[mask] += 1
        index[mask] = i
    index[claims > 1] = -1
    kept = []
    for i, fid in enumerate(ids):
        if (index == i).sum() >= min_pixels:
            kept.append(fid)
        else:
            index[index == i] = -1
    remap = {ids.index(f): n for n, f in enumerate(kept)}
    lut = np.full(len(ids) + 1, -1, dtype=np.int32)
    for old, new in remap.items():
        lut[old] = new
    return lut[index], kept        # index -1 maps to lut[-1] == -1


def field_groups(projected, field_ids, origin, block_size_m: float,
                 is_negative: np.ndarray | None = None) -> np.ndarray:
    """Group id per field: same spatial block or overlapping polygons share a group.

    Negative (non-farm) reference polygons are grouped by block only. They can be
    kilometres wide; letting them link everything they touch would merge most
    fields into one group. Pixels shared with a field are dropped at rasterisation.
    """
    if is_negative is None:
        is_negative = np.zeros(len(field_ids), dtype=bool)
    parent = list(range(len(field_ids)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        parent[find(a)] = find(b)

    blocks = {}
    for i, fid in enumerate(field_ids):
        c = projected[fid][1].centroid
        key = (int((c.x - origin[0]) // block_size_m), int((origin[1] - c.y) // block_size_m))
        if key in blocks:
            union(i, blocks[key])
        blocks[key] = i
    for i, a in enumerate(field_ids):
        if is_negative[i]:
            continue
        for j in range(i + 1, len(field_ids)):
            if not is_negative[j] and projected[a][1].intersects(projected[field_ids[j]][1]):
                union(i, j)
    roots = sorted({find(i) for i in range(len(field_ids))})
    return np.array([roots.index(find(i)) for i in range(len(field_ids))], dtype=np.int32)


def assign_folds(field_class: np.ndarray, groups: np.ndarray, n_folds: int,
                 seed: int) -> np.ndarray:
    """Fold per field; a group never spans folds. Class balance is best-effort."""
    from sklearn.model_selection import StratifiedGroupKFold

    # sklearn refuses n_splits above the largest class size
    n_folds = min(n_folds, len(np.unique(groups)), int(np.bincount(field_class).max()))
    if n_folds < 2:
        raise ValueError("need at least 2 independent field groups to split")
    folds = np.zeros(len(field_class), dtype=np.int32)
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, test) in enumerate(splitter.split(field_class, field_class, groups)):
        folds[test] = k
    return folds


# -- time series ----------------------------------------------------------------

def fill_gaps(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Linear interpolation of invalid dates along time. x [N, T, C], valid [N, T]."""
    x = x.astype(np.float32).copy()
    t = np.arange(x.shape[1])
    for n in range(x.shape[0]):
        v = valid[n]
        if v.all() or not v.any():
            continue
        for c in range(x.shape[2]):
            x[n, ~v, c] = np.interp(t[~v], t[v], x[n, v, c])
    return x


def patch_windows(field_index: np.ndarray, size: int, stride: int,
                  is_negative: np.ndarray | None = None, max_negative_only: int | None = None,
                  seed: int = 0):
    """Grid-aligned windows that contain at least one labelled pixel.

    Windows holding only negative (non-farm) reference pixels are capped at
    ``max_negative_only``, so large forests or lakes do not flood the patch set.
    """
    h, w = field_index.shape
    crop, neg_only = [], []
    for r in range(0, max(h - size, 0) + 1, stride):
        for c in range(0, max(w - size, 0) + 1, stride):
            ids = np.unique(field_index[r:r + size, c:c + size])
            ids = ids[ids >= 0]
            if not len(ids):
                continue
            if is_negative is not None and is_negative[ids].all():
                neg_only.append((r, c))
            else:
                crop.append((r, c))
    if max_negative_only is not None and len(neg_only) > max_negative_only:
        rng = np.random.default_rng(seed)
        pick = np.sort(rng.choice(len(neg_only), size=max_negative_only, replace=False))
        neg_only = [neg_only[i] for i in pick]
    return sorted(crop + neg_only)


# -- build ----------------------------------------------------------------------

def build(cfg: dict, log=print) -> dict:
    out_dir = Path(cfg["paths"]["dataset_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    classes = cfg["classes"]
    samp = cfg["sampling"]

    fields = load_fields(cfg["paths"]["field_geometries"])
    labels, source = field_labels(cfg, fields)
    neg_class = cfg["labels"].get("negative_class")
    negatives = {}
    if neg_class in classes and cfg["paths"].get("negative_geometries"):
        negatives = load_negatives(cfg["paths"]["negative_geometries"])
        fields.update(negatives)
        labels.update({fid: neg_class for fid in negatives})
    dates = list_dates(cfg["paths"]["season_dir"])
    transform, width, height, crs = grid_of(dates[0])

    projected = project_fields(fields, labels, crs, samp["interior_buffer_m"])
    field_index, field_ids = rasterize_fields(projected, transform, width, height,
                                              samp["min_field_pixels"])
    if not field_ids:
        raise ValueError("no labelled field has enough interior pixels on this grid")
    field_class = np.array([classes.index(labels[f]) for f in field_ids], dtype=np.int64)
    is_negative = np.array([f in negatives for f in field_ids])
    groups = field_groups(projected, field_ids, (transform.c, transform.f),
                          cfg["split"]["block_size_m"], is_negative)
    folds = assign_folds(field_class, groups, cfg["split"]["folds"], cfg["split"]["seed"])

    rows, cols = np.nonzero(field_index >= 0)
    size, stride = cfg["patches"]["size"], cfg["patches"]["stride"]
    windows = patch_windows(field_index, size, stride, is_negative,
                            cfg["patches"].get("max_negative_only"), cfg["split"]["seed"])
    n_t, n_c = len(dates), len(BAND_ORDER)
    px = np.zeros((len(rows), n_t, n_c), dtype=np.uint16)
    px_valid = np.zeros((len(rows), n_t), dtype=bool)
    pt = np.zeros((len(windows), n_t, n_c, size, size), dtype=np.uint16)
    pt_valid = np.zeros((len(windows), n_t, size, size), dtype=bool)

    for t, d in enumerate(dates):
        cube, valid = read_date(d, cfg["bands_10m"], cfg["bands_20m"], cfg["scl_valid"])
        px[:, t, :] = cube[:, rows, cols].T
        px_valid[:, t] = valid[rows, cols]
        for i, (r, c) in enumerate(windows):
            pt[i, t] = cube[:, r:r + size, c:c + size]
            pt_valid[i, t] = valid[r:r + size, c:c + size]
        log(f"[{t + 1}/{n_t}] {d.day} valid field pixels {px_valid[:, t].mean():.1%}")

    keep = px_valid.mean(axis=1) >= 1 - samp["max_invalid_dates_frac"]
    pixel_field = field_index[rows, cols]
    cap_field = samp.get("max_pixels_per_field")
    cap_neg = samp.get("max_pixels_per_negative", cap_field)
    if cap_field or cap_neg:   # stop a few very large polygons from dominating the table
        rng = np.random.default_rng(cfg["split"]["seed"])
        for i in range(len(field_ids)):
            cap = cap_neg if is_negative[i] else cap_field
            idx = np.nonzero(keep & (pixel_field == i))[0]
            if cap and len(idx) > cap:
                keep[rng.choice(idx, size=len(idx) - cap, replace=False)] = False
    doy = np.array([d.doy for d in dates], dtype=np.int16)
    np.savez_compressed(
        out_dir / "pixels.npz",
        x=px[keep], valid=px_valid[keep], field=pixel_field[keep],
        y=field_class[pixel_field[keep]], row=rows[keep], col=cols[keep],
        field_ids=np.array(field_ids), field_class=field_class, field_fold=folds,
        field_group=groups, doy=doy, classes=np.array(classes), bands=np.array(BAND_ORDER))

    patch_field = np.stack([field_index[r:r + size, c:c + size] for r, c in windows])
    np.savez_compressed(
        out_dir / "patches.npz",
        x=pt, valid=pt_valid, field=patch_field.astype(np.int32),
        origin=np.array(windows, dtype=np.int32), field_class=field_class,
        field_fold=folds, field_ids=np.array(field_ids), doy=doy,
        classes=np.array(classes), bands=np.array(BAND_ORDER))

    per_class = {c: {"fields": int((field_class == i).sum()),
                     "pixels": int((field_class[pixel_field[keep]] == i).sum())}
                 for i, c in enumerate(classes)}
    fold_table = [{c: int(((folds == k) & (field_class == i)).sum())
                   for i, c in enumerate(classes)} for k in range(int(folds.max()) + 1)]
    manifest = {
        "builder_version": BUILDER_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "label_source": source,
        "label_warning": ("weak labels are unverified map/producer claims; "
                          "metrics are a pipeline rehearsal, not a result"
                          if source == "weak" else None),
        "study_year": cfg["study_year"],
        "dates": [d.day for d in dates],
        "grid": {"crs": str(crs), "width": width, "height": height,
                 "origin": [transform.c, transform.f], "pixel_m": transform.a},
        "negative_source": ("map polygons (unverified), class " + neg_class
                            if negatives else None),
        "fields_with_label": len(labels), "fields_kept": len(field_ids),
        "independent_groups": int(groups.max()) + 1,
        "pixels": int(keep.sum()), "pixels_not_used": int((~keep).sum()),
        "patches": len(windows), "per_class": per_class,
        "fields_per_fold": fold_table,
        "ignore_index": IGNORE,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                           encoding="utf-8")
    log(json.dumps({k: manifest[k] for k in ("label_source", "fields_kept",
                                              "independent_groups", "pixels", "patches",
                                              "per_class")}, ensure_ascii=False))
    return manifest


def main(argv=None) -> int:
    import argparse
    from .config import load_config, parse_overrides

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. labels.source=verified")
    args = ap.parse_args(argv)
    build(load_config(args.config, parse_overrides(args.set)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
