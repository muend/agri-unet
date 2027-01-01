"""Temporal U-Net with sparse labels: grouped cross-validation on field patches.

The loss is computed only on pixels of training-fold fields (everything else is
ignore_index). Scores use only pixels of the held-out fold's fields.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import IGNORE
from .features import reflectance
from .metrics import evaluate, save_report
from .models import TemporalUNet, head_parents
from .train_pixel import class_weights, repeat


def load_patches(dataset_dir: str | Path) -> dict:
    d = np.load(Path(dataset_dir) / "patches.npz", allow_pickle=False)
    return {k: d[k] for k in d.files}


def label_mask(field: np.ndarray, field_class: np.ndarray, use_field: np.ndarray) -> np.ndarray:
    """Patch label raster: class for pixels of selected fields, IGNORE elsewhere."""
    out = np.full(field.shape, IGNORE, dtype=np.int64)
    sel = (field >= 0) & use_field[np.clip(field, 0, None)]
    out[sel] = field_class[field[sel]]
    return out


def augment(x, valid, y, rng):
    """Random flips / 90-degree rotations and random date dropout. Torch tensors."""
    k = int(rng.integers(4))
    if k:
        x, valid, y = (torch.rot90(a, k, dims=(-2, -1)) for a in (x, valid, y))
    if rng.random() < 0.5:
        x, valid, y = (torch.flip(a, dims=(-1,)) for a in (x, valid, y))
    return x, valid, y


def finite_state(state: dict) -> bool:
    return all(torch.isfinite(v).all() for v in state.values() if v.is_floating_point())


def train_model(model, batches, n_classes, epochs, lr, weights, device, log=print):
    """`batches(epoch)` yields dicts with x, valid, doy, y (and optional date_mask).

    A non-finite loss never reaches the weights: the batch is dropped, mixed
    precision is switched off, the last healthy weights are restored and the
    learning rate is halved on repeats.
    """
    import copy
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(epochs, 1))
    w = torch.as_tensor(weights, dtype=torch.float32, device=device)
    amp = str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    good, bad_total = copy.deepcopy(model.state_dict()), 0
    for epoch in range(epochs):
        model.train()
        total, steps, bad = 0.0, 0, 0
        for batch in batches(epoch):
            batch = {k: v.to(device) for k, v in batch.items()}
            if (batch["y"] != IGNORE).sum() == 0:
                continue
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp):
                logits = model(batch["x"], batch["valid"], batch["doy"],
                               batch.get("date_mask"))
                loss = F.cross_entropy(logits.float(), batch["y"], weight=w,
                                       ignore_index=IGNORE)
            if not torch.isfinite(loss):
                bad, bad_total = bad + 1, bad_total + 1
                model.load_state_dict(good)
                if amp:
                    amp, scaler = False, torch.amp.GradScaler("cuda", enabled=False)
                    log("    non-finite loss: mixed precision switched off, weights restored")
                else:
                    for g in opt.param_groups:
                        g["lr"] *= 0.5
                    log("    non-finite loss: weights restored, learning rate halved")
                if bad_total > 20:
                    log("    training stopped: loss keeps diverging; last healthy weights kept")
                    return model
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            total, steps = total + loss.item(), steps + 1
        sched.step()
        if bad == 0 and finite_state(model.state_dict()):
            good = copy.deepcopy(model.state_dict())
        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            log(f"    epoch {epoch + 1}/{epochs}: loss {total / max(steps, 1):.4f}")
    if not finite_state(model.state_dict()):
        model.load_state_dict(good)
    return model


@torch.no_grad()
def predict(model, x, valid, doy, device, batch_size=4) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), batch_size):
        xb = torch.from_numpy(reflectance(x[i:i + batch_size])).to(device)
        vb = torch.from_numpy(valid[i:i + batch_size]).to(device)
        db = torch.from_numpy(doy.astype(np.int64))[None].expand(len(xb), -1).to(device)
        out.append(torch.softmax(model(xb, vb, db).float(), dim=1).cpu().numpy())
    return np.concatenate(out)          # [N, K, H, W] probabilities


def load_pretrained(model, path: str | Path, log=print) -> None:
    """Load matching tensors from a checkpoint; a different head is re-initialised."""
    state = torch.load(path, map_location="cpu")
    state = state.get("model", state)
    own = model.state_dict()
    ok = {k: v for k, v in state.items() if k in own and v.shape == own[k].shape}
    model.load_state_dict(ok, strict=False)
    log(f"  loaded {len(ok)}/{len(own)} tensors from {path}")


def build_model(in_channels: int, classes: list[str], p: dict, device, log=print):
    """U-Net for `classes`; with a fine-class checkpoint it keeps the fine head.

    Returns (model, provenance) where provenance holds what must travel with the
    weights: trained_on and, for a fine head, the fine classes and their groups.
    """
    ckpt = torch.load(p["pretrained"], map_location="cpu") if p.get("pretrained") else {}
    parents = head_parents(ckpt, classes)
    model = TemporalUNet(in_channels, len(classes), p["base_width"], parents=parents).to(device)
    keep = {"trained_on": list(ckpt.get("trained_on", []))}
    if parents is not None:
        keep.update(fine_classes=ckpt["fine_classes"], fine_parents=ckpt["fine_parents"])
        log(f"  fine head kept: {len(parents)} fine classes under {len(classes)} groups")
    if ckpt:
        load_pretrained(model, p["pretrained"], log)
    return model, keep


def report_name(p: dict) -> str:
    return ("unet_pretrained" if p.get("pretrained") else "unet") + str(p.get("name_suffix") or "")


def freeze_encoder(model, log=print) -> None:
    """Keep the pre-trained per-date encoder fixed; only fusion, decoder and head adapt."""
    for q in model.enc.parameters():
        q.requires_grad_(False)
    log("  encoder frozen")


def make_batches(x, valid, y_train, train_idx, doy, batch_size, rng):
    """Epoch generator: shuffled patches, 80 % random dates, flips/rotations."""
    doy_t = torch.from_numpy(doy.astype(np.int64))

    def batches(epoch):
        order = rng.permutation(train_idx)
        for i in range(0, len(order), batch_size):
            idx = np.sort(order[i:i + batch_size])
            keep = (np.sort(rng.choice(len(doy), size=max(4, int(len(doy) * 0.8)),
                                       replace=False))
                    if len(doy) > 4 else np.arange(len(doy)))
            xb = torch.from_numpy(reflectance(x[idx][:, keep]))
            vb = torch.from_numpy(valid[idx][:, keep])
            yb = torch.from_numpy(y_train[idx])
            xb, vb, yb = augment(xb, vb, yb, rng)
            yield {"x": xb, "valid": vb, "y": yb,
                   "doy": doy_t[keep][None].expand(len(idx), -1)}

    return batches


def fit_final(cfg: dict, log=print) -> Path:
    """Train one model on every labelled field and save it for map production.

    This model has no held-out fields; report accuracy from cross_validate().
    """
    data = load_patches(cfg["paths"]["dataset_dir"])
    classes = [str(c) for c in data["classes"]]
    x, valid, field, doy = data["x"], data["valid"], data["field"], data["doy"]
    field_class = data["field_class"].astype(np.int64)
    p, seed = cfg["unet"], cfg["split"]["seed"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    y_train = label_mask(field, field_class, np.ones(len(field_class), dtype=bool))
    train_idx = np.arange(len(x))
    model, keep = build_model(x.shape[2], classes, p, device, log)
    trained_on = keep.pop("trained_on")
    weights = class_weights(y_train[y_train != IGNORE], len(classes))
    train_model(model, make_batches(x, valid, y_train, train_idx, doy, p["batch_size"], rng),
                len(classes), p["epochs"], p["lr"], weights, device, log)
    manifest = json.loads((Path(cfg["paths"]["dataset_dir"]) / "manifest.json")
                          .read_text(encoding="utf-8"))
    out = Path(cfg["paths"]["checkpoint_dir"]) / "final_unet.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "classes": classes,
                "base_width": p["base_width"], **keep,
                "trained_on": trained_on + [f"local fields ({manifest['label_source']} labels)"],
                "label_source": manifest["label_source"], "epochs": p["epochs"]}, out)
    log(f"final model saved: {out}")
    return out


def cross_validate(cfg: dict, log=print) -> dict:
    data = load_patches(cfg["paths"]["dataset_dir"])
    classes = [str(c) for c in data["classes"]]
    n_classes = len(classes)
    x, valid, field, doy = data["x"], data["valid"], data["field"], data["doy"]
    field_class, field_fold = data["field_class"].astype(np.int64), data["field_fold"]
    p = cfg["unet"]
    seed = cfg["split"]["seed"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    y_true, y_prob, f_all = [], [], []
    for k in np.unique(field_fold):
        torch.manual_seed(seed + int(k))
        rng = np.random.default_rng(seed + int(k))
        y_train = label_mask(field, field_class, field_fold != k)
        train_idx = np.nonzero((y_train != IGNORE).any(axis=(1, 2)))[0]
        test_sel = (field >= 0) & (field_fold[np.clip(field, 0, None)] == k)
        test_idx = np.nonzero(test_sel.any(axis=(1, 2)))[0]
        log(f"  fold {k}: {len(train_idx)} train patches, {len(test_idx)} test patches, "
            f"{int(test_sel.sum())} test px")
        if not len(train_idx) or not len(test_idx):
            continue

        model, _ = build_model(x.shape[2], classes, p, device, log)
        if p.get("pretrained") and p.get("freeze_encoder"):
            freeze_encoder(model, log)
        weights = class_weights(y_train[y_train != IGNORE], n_classes)
        batches = make_batches(x, valid, y_train, train_idx, doy, p["batch_size"], rng)
        train_model(model, batches, n_classes, p["epochs"], p["lr"], weights, device, log)
        pred = predict(model, x[test_idx], valid[test_idx], doy, device, p["batch_size"])
        sel = test_sel[test_idx]
        y_true.append(field_class[field[test_idx][sel]])
        y_prob.append(pred.transpose(0, 2, 3, 1)[sel])
        f_all.append(field[test_idx][sel])

    y_true, y_prob, f_all = map(np.concatenate, (y_true, y_prob, f_all))
    result = evaluate(y_true, y_prob.argmax(axis=1), f_all, field_class, classes,
                      y_prob, cfg["labels"].get("negative_class"))
    manifest = json.loads((Path(cfg["paths"]["dataset_dir"]) / "manifest.json")
                          .read_text(encoding="utf-8"))
    name = report_name(p)
    meta = {"model": name, "label_source": manifest["label_source"],
            "folds": int(field_fold.max()) + 1, "fields": int(len(field_class)),
            "patches": int(len(x)), "dates": manifest["dates"],
            "pretrained": p.get("pretrained"), "epochs": p["epochs"], "lr": p["lr"],
            "freeze_encoder": bool(p.get("freeze_encoder")),
            "note": "fixed epoch budget; no model selection on the test fold"}
    save_report(cfg["paths"]["results_dir"], name, result, classes, meta)
    log(f"{name}: field macro F1 {result['field']['macro_f1']}, "
        f"pixel macro F1 {result['pixel']['macro_f1']}, "
        f"pixel macro IoU {result['pixel']['macro_iou']}"
        + (f", crop-type field macro F1 {result['crop_field']['macro_f1']}"
           if "crop_field" in result else ""))
    return result


def main(argv=None) -> int:
    import argparse
    from .config import load_config, parse_overrides

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--seeds", type=int, default=1, help="repeat with N model seeds")
    ap.add_argument("--final", action="store_true",
                    help="train on all labelled fields and save a checkpoint (no scores)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, parse_overrides(args.set))
    if args.final:
        fit_final(cfg)
    else:
        repeat(cross_validate, cfg, report_name(cfg["unet"]), args.seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
