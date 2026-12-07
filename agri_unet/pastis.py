"""Pre-train the temporal U-Net on PASTIS (Garnot & Landrieu, 2021).

PASTIS semantic classes are mapped to the project's class groups; everything
else (meadow, fodder, void) is ignored in the loss. Folds 1-4 train, fold 5
validation. Expected layout of --root:

  metadata.geojson   DATA_S2/S2_<id>.npy [T,10,128,128]   ANNOTATIONS/TARGET_<id>.npy [3,128,128]

Training is resumable: `<out>.last.pt` is written every epoch and picked up on
the next run. `<out>` always holds the epoch with the best validation IoU.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import IGNORE
from .features import reflectance
from .metrics import confusion, scores
from .models import TemporalUNet
from .train_unet import augment

# PASTIS nomenclature id -> project class name
PASTIS_TO_GROUP = {
    0: "tarim_disi",                            # background: not a declared parcel
    8: "bag",                                   # grapevine
    16: "zeytinlik_meyvelik",                   # orchard
    **{i: "yillik_tarla_sebze" for i in (2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 15, 17, 18)},
}


def class_lut(classes: list[str]) -> np.ndarray:
    lut = np.full(256, IGNORE, dtype=np.int64)
    for pid, name in PASTIS_TO_GROUP.items():
        if name in classes:
            lut[pid] = classes.index(name)
    return lut


def read_metadata(root: Path) -> list[dict]:
    doc = json.loads((root / "metadata.geojson").read_text(encoding="utf-8"))
    out = []
    for feat in doc["features"]:
        p = feat["properties"]
        dates = p["dates-S2"]
        days = [dates[k] for k in sorted(dates, key=int)]
        doy = [date(d // 10000, d // 100 % 100, d % 100).timetuple().tm_yday for d in days]
        out.append({"id": int(p["ID_PATCH"]), "fold": int(p["Fold"]), "doy": doy})
    return out


def load_sample(root: Path, item: dict, lut: np.ndarray, max_dates: int | None, rng):
    x = np.load(root / "DATA_S2" / f"S2_{item['id']}.npy")
    y = lut[np.load(root / "ANNOTATIONS" / f"TARGET_{item['id']}.npy")[0].astype(np.uint8)]
    doy = np.array(item["doy"], dtype=np.int64)
    if max_dates and len(doy) > max_dates:
        keep = np.sort(rng.choice(len(doy), size=max_dates, replace=False))
        x, doy = x[keep], doy[keep]
    x = np.clip(x, 0, None)
    valid = np.broadcast_to((x.max(axis=1) > 0), (x.shape[0], *x.shape[2:])).copy()
    return reflectance(x), valid, doy, y


def collate(samples):
    """Pad to the longest sequence; returns tensors incl. date_mask."""
    t_max = max(len(s[2]) for s in samples)
    b, (c, h, w) = len(samples), samples[0][0].shape[1:]
    x = torch.zeros(b, t_max, c, h, w)
    valid = torch.zeros(b, t_max, h, w, dtype=torch.bool)
    doy = torch.zeros(b, t_max, dtype=torch.long)
    mask = torch.zeros(b, t_max, dtype=torch.bool)
    y = torch.stack([torch.as_tensor(s[3]) for s in samples])
    for i, (xs, vs, ds, _) in enumerate(samples):
        t = len(ds)
        x[i, :t], valid[i, :t] = torch.as_tensor(xs), torch.as_tensor(vs)
        doy[i, :t], mask[i, :t] = torch.as_tensor(ds), True
    return {"x": x, "valid": valid, "doy": doy, "date_mask": mask, "y": y}


class PastisDataset(torch.utils.data.Dataset):
    """One patch per item. Training items get random dates and flips/rotations."""

    def __init__(self, root, items, lut, max_dates, train: bool, seed: int = 0):
        self.root, self.items, self.lut = Path(root), items, lut
        self.max_dates, self.train, self.seed = max_dates, train, seed
        self.epoch = 0

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        # deterministic per (seed, epoch, item): identical with any worker count
        rng = np.random.default_rng([self.seed, self.epoch if self.train else 0, i])
        x, valid, doy, y = load_sample(self.root, self.items[i], self.lut, self.max_dates, rng)
        x, valid, y = torch.from_numpy(x), torch.from_numpy(valid), torch.from_numpy(y)
        if self.train:
            x, valid, y = augment(x, valid, y, rng)
        return x, valid, doy, y


def make_loader(dataset, batch_size, workers, shuffle, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
        collate_fn=collate, generator=gen, pin_memory=torch.cuda.is_available(),
        drop_last=False)


def loss_weights(root, items, lut, n_classes, sample=300) -> np.ndarray:
    """Inverse-frequency class weights from a sample of training targets, capped at 10."""
    counts = np.zeros(n_classes)
    for m in items[:sample]:
        y = lut[np.load(Path(root) / "ANNOTATIONS" / f"TARGET_{m['id']}.npy")[0]
                .astype(np.uint8)]
        counts += np.bincount(y[y != IGNORE], minlength=n_classes)
    present = counts > 0
    w = np.where(present, counts.sum() / (np.maximum(counts, 1) * present.sum()), 0.0)
    return np.clip(w, 0.0, 10.0).astype(np.float32)


@torch.no_grad()
def validate(model, loader, classes, device, amp=False):
    model.eval()
    cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
    for batch in loader:
        with torch.autocast("cuda", enabled=amp):
            logits = model(batch["x"].to(device), batch["valid"].to(device),
                           batch["doy"].to(device), batch["date_mask"].to(device))
        pred = logits.argmax(1).cpu()
        sel = batch["y"] != IGNORE
        cm += confusion(batch["y"][sel].numpy(), pred[sel].numpy(), len(classes))
    return scores(cm, classes)


def _probe(model, loader, weights, device, amp, steps: int) -> float:
    """Seconds per training step (forward + backward, no update), data loading included."""
    import time
    model.train()
    t0, n = None, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", enabled=amp):
            logits = model(batch["x"], batch["valid"], batch["doy"], batch["date_mask"])
            loss = F.cross_entropy(logits.float(), batch["y"], weight=weights,
                                   ignore_index=IGNORE)
        if torch.isfinite(loss):
            loss.backward()
        model.zero_grad(set_to_none=True)
        if device == "cuda":
            torch.cuda.synchronize()
        if t0 is None:
            t0 = time.time()            # first step is warm-up
        else:
            n += 1
        if n >= steps:
            break
    return (time.time() - t0) / max(n, 1) if t0 else 0.0


def pretrain(root, out_path, classes, epochs=20, batch_size=4, lr=5e-4, base_width=32,
             max_dates=20, limit=None, seed=42, workers=0, val_every=5, amp=None,
             max_minutes=None, probe_steps=12, log=print) -> dict:
    """`max_minutes` shrinks the epoch count to fit a time budget (measured, not guessed).
    A batch that does not fit in GPU memory is halved automatically."""
    import time
    root, out_path = Path(root), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    last_path = out_path.with_suffix(".last.pt")
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = (device == "cuda") if amp is None else (amp and device == "cuda")
    lut = class_lut(classes)
    meta = read_metadata(root)
    train = [m for m in meta if m["fold"] in (1, 2, 3, 4)][:limit]
    val = [m for m in meta if m["fold"] == 5][:limit]
    fixed = {"classes": classes, "base_width": base_width, "max_dates": max_dates,
             "train_patches": len(train), "lr": lr}

    state = None
    if last_path.exists():
        state = torch.load(last_path, map_location="cpu")
        if all(state.get("settings", {}).get(k) == v for k, v in fixed.items()):
            epochs = state["settings"]["epochs"]
            batch_size = state["settings"]["batch_size"]
        else:
            log("found a .last.pt with different settings; starting from scratch")
            state = None

    model = TemporalUNet(10, len(classes), base_width).to(device)
    weights = torch.from_numpy(loss_weights(root, train, lut, len(classes))).to(device)
    train_ds = PastisDataset(root, train, lut, max_dates, train=True, seed=seed)

    def loaders(bs):
        return (make_loader(train_ds, bs, workers, shuffle=True, seed=seed),
                make_loader(PastisDataset(root, val, lut, max_dates, train=False, seed=seed),
                            bs, workers, shuffle=False))

    train_loader, val_loader = loaders(batch_size)
    if state is None and (device == "cuda" or max_minutes):
        while True:
            try:
                step_s = _probe(model, train_loader, weights, device, amp, probe_steps)
                break
            except torch.cuda.OutOfMemoryError:
                if batch_size == 1:
                    raise
                batch_size //= 2
                torch.cuda.empty_cache()
                log(f"out of GPU memory; batch size reduced to {batch_size}")
                train_loader, val_loader = loaders(batch_size)
        epoch_min = step_s * len(train_loader) * 1.2 / 60     # +20 % for validation and saving
        log(f"measured {step_s:.2f} s/step, about {epoch_min:.1f} min/epoch")
        if max_minutes:
            fit = max(1, int(max_minutes / max(epoch_min, 1e-6)))
            if fit < epochs:
                log(f"time budget {max_minutes} min: {fit} epochs instead of {epochs}")
                epochs = fit
    val_every = max(1, min(val_every, epochs))
    settings = {**fixed, "epochs": epochs, "batch_size": batch_size}
    log(f"PASTIS: {len(train)} train / {len(val)} val patches, device {device}, amp {amp}, "
        f"width {base_width}, batch {batch_size}, max_dates {max_dates}, epochs {epochs}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=max(epochs * len(train_loader), 1), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    start, best, history = 0, {"iou": -1.0, "epoch": None, "val": None}, []
    if state is not None:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        start, best, history = state["epoch"], state["best"], state["history"]
        log(f"resuming after epoch {start} (best IoU so far {best['iou']})")

    t_start = time.time()
    for epoch in range(start, epochs):
        model.train()
        train_ds.epoch = epoch
        total, steps = 0.0, 0
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            if (batch["y"] != IGNORE).sum() == 0:
                sched.step()
                continue
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp):
                logits = model(batch["x"], batch["valid"], batch["doy"], batch["date_mask"])
                loss = F.cross_entropy(logits.float(), batch["y"], weight=weights,
                                       ignore_index=IGNORE)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total, steps = total + loss.item(), steps + 1
        entry = {"epoch": epoch + 1, "loss": round(total / max(steps, 1), 4)}
        # hard stop if the measured estimate was too optimistic
        over = bool(max_minutes) and (time.time() - t_start) / 60 > max_minutes * 1.3
        if (epoch + 1) % val_every == 0 or epoch + 1 == epochs or over:
            result = validate(model, val_loader, classes, device, amp)
            entry.update(val_macro_iou=result["macro_iou"], val_macro_f1=result["macro_f1"])
            if (result["macro_iou"] or 0) > best["iou"]:
                best = {"iou": result["macro_iou"] or 0, "epoch": epoch + 1, "val": result}
                torch.save({"model": model.state_dict(), "trained_on": ["PASTIS"],
                            "val": result, "best_epoch": epoch + 1, **settings}, out_path)
        history.append(entry)
        log(f"  epoch {entry['epoch']}/{epochs}: " +
            ", ".join(f"{k} {v}" for k, v in entry.items() if k != "epoch"))
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch + 1, "best": best, "history": history,
                    "settings": settings}, last_path)
        if over:
            log(f"stopped after epoch {epoch + 1}: time budget exceeded")
            break

    out_path.with_suffix(".json").write_text(json.dumps(
        {"dataset": "PASTIS", "val_patches": len(val), "best_epoch": best["epoch"],
         "history": history, **{k: v for k, v in settings.items() if k != "classes"},
         **(best["val"] or {})}, indent=2), encoding="utf-8")
    log(f"PASTIS best epoch {best['epoch']}: macro IoU {best['iou']} -> {out_path}")
    return best["val"]


def main(argv=None) -> int:
    import argparse
    from .config import load_config, parse_overrides

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--root", required=True, help="PASTIS folder")
    ap.add_argument("--out", required=True, help="checkpoint path (.pt)")
    ap.add_argument("--limit", type=int, default=None, help="use only N patches per split")
    ap.add_argument("--set", nargs="*", default=[], help="e.g. pastis.epochs=3")
    ap.add_argument("--max-minutes", type=float, default=None,
                    help="fit the epoch count into this training time budget")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, parse_overrides(args.set))
    p = cfg.get("pastis", {})
    pretrain(args.root, args.out, cfg["classes"], epochs=p.get("epochs", 20),
             batch_size=p.get("batch_size", 4), lr=p.get("lr", 5e-4),
             base_width=cfg["unet"]["base_width"], max_dates=p.get("max_dates", 20),
             limit=args.limit, seed=cfg["split"]["seed"], workers=p.get("workers", 0),
             val_every=p.get("val_every", 5), max_minutes=args.max_minutes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
