"""Grouped cross-validation of pixel time-series models: Random Forest and TempCNN.

Every field (and every spatial group of fields) is entirely in train or in test.
Predictions from all test folds are pooled, then scored at pixel and field level.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .features import INDEX_NAMES, pixel_features
from .metrics import evaluate, save_report


def load_pixels(dataset_dir: str | Path) -> dict:
    d = np.load(Path(dataset_dir) / "pixels.npz", allow_pickle=False)
    return {k: d[k] for k in d.files}


def class_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    w = np.where(counts > 0, counts.sum() / (np.maximum(counts, 1) * (counts > 0).sum()), 0.0)
    return w.astype(np.float32)


def fit_predict_rf(x_tr, y_tr, x_te, cfg, seed, n_classes):
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(
        n_estimators=cfg["rf"]["n_estimators"], min_samples_leaf=cfg["rf"]["min_samples_leaf"],
        class_weight="balanced", n_jobs=-1, random_state=seed)
    rf.fit(x_tr.reshape(len(x_tr), -1), y_tr)
    proba = np.zeros((len(x_te), n_classes), dtype=np.float32)
    proba[:, rf.classes_] = rf.predict_proba(x_te.reshape(len(x_te), -1))
    return proba


def fit_predict_tempcnn(x_tr, y_tr, x_te, cfg, seed, n_classes, log=print):
    import torch
    from .models import TempCNN

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mean = x_tr.mean(axis=(0, 1), keepdims=True)
    std = x_tr.std(axis=(0, 1), keepdims=True) + 1e-6
    xt = torch.from_numpy((x_tr - mean) / std)
    yt = torch.from_numpy(y_tr.astype(np.int64))
    xe = torch.from_numpy((x_te - mean) / std)
    p = cfg["tempcnn"]
    model = TempCNN(x_tr.shape[2], n_classes, p["hidden"], dropout=p["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, p["epochs"])
    loss_fn = torch.nn.CrossEntropyLoss(
        weight=torch.from_numpy(class_weights(y_tr, n_classes)).to(device))
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(p["epochs"]):
        model.train()
        perm = torch.randperm(len(xt), generator=gen)
        total = 0.0
        for i in range(0, len(perm), p["batch_size"]):
            idx = perm[i:i + p["batch_size"]]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            loss = loss_fn(model(xt[idx].to(device)), yt[idx].to(device))
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        if (epoch + 1) % 20 == 0:
            log(f"    epoch {epoch + 1}: loss {total / len(xt):.4f}")
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(xe), 4096):
            preds.append(torch.softmax(model(xe[i:i + 4096].to(device)), dim=1).cpu())
    return torch.cat(preds).numpy()


def cross_validate(cfg: dict, model: str, log=print) -> dict:
    data = load_pixels(cfg["paths"]["dataset_dir"])
    classes = [str(c) for c in data["classes"]]
    x = pixel_features(data["x"], data["valid"])
    y, field = data["y"].astype(np.int64), data["field"]
    fold_of_pixel = data["field_fold"][field]
    seed = cfg["split"]["seed"]
    proba = np.zeros((len(y), len(classes)), dtype=np.float32)
    for k in np.unique(fold_of_pixel):
        tr, te = fold_of_pixel != k, fold_of_pixel == k
        log(f"  fold {k}: train {tr.sum()} px / {len(np.unique(field[tr]))} fields, "
            f"test {te.sum()} px / {len(np.unique(field[te]))} fields")
        if model == "rf":
            proba[te] = fit_predict_rf(x[tr], y[tr], x[te], cfg, seed, len(classes))
        elif model == "tempcnn":
            proba[te] = fit_predict_tempcnn(x[tr], y[tr], x[te], cfg, seed, len(classes), log)
        else:
            raise ValueError(f"unknown model {model}")
    result = evaluate(y, proba.argmax(axis=1), field, data["field_class"], classes,
                      proba, cfg["labels"].get("negative_class"))
    manifest = json.loads((Path(cfg["paths"]["dataset_dir"]) / "manifest.json")
                          .read_text(encoding="utf-8"))
    meta = {"model": model, "label_source": manifest["label_source"],
            "folds": int(fold_of_pixel.max()) + 1, "fields": int(len(data["field_ids"])),
            "pixels": int(len(y)), "dates": manifest["dates"],
            "features": [str(b) for b in data["bands"]] + INDEX_NAMES}
    save_report(cfg["paths"]["results_dir"], model, result, classes, meta)
    log(f"{model}: field macro F1 {result['field']['macro_f1']}, "
        f"pixel macro F1 {result['pixel']['macro_f1']}, "
        f"pixel macro IoU {result['pixel']['macro_iou']}"
        + (f", crop-type field macro F1 {result['crop_field']['macro_f1']}"
           if "crop_field" in result else ""))
    return result


def repeat(run_once, cfg: dict, name: str, seeds: int, log=print) -> dict:
    """Run a cross-validation `seeds` times with different model seeds and pool it.

    Fold membership stays fixed (stored in the dataset); only model
    initialisation, shuffling and augmentation change between runs.
    """
    import copy
    from .metrics import pool, save_report

    if seeds <= 1:
        return run_once(cfg)
    results, base = [], cfg["split"]["seed"]
    for s in range(seeds):
        c = copy.deepcopy(cfg)
        c["split"]["seed"] = base + 1000 * s
        log(f"== run {s + 1}/{seeds} (seed {c['split']['seed']})")
        results.append(run_once(c))
    saved = json.loads((Path(cfg["paths"]["results_dir"]) / f"{name}.json")
                       .read_text(encoding="utf-8"))
    classes = list(saved["pixel"]["per_class"])
    pooled = pool(results, classes)
    save_report(cfg["paths"]["results_dir"], name, pooled, classes,
                {**saved["meta"], "runs": seeds})
    log(f"{name} over {seeds} runs: field macro F1 "
        f"{pooled['field']['runs_macro_f1_mean']} ± {pooled['field']['runs_macro_f1_std']}")
    return pooled


def main(argv=None) -> int:
    import argparse
    from .config import load_config, parse_overrides

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", choices=["rf", "tempcnn"], required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--seeds", type=int, default=1, help="repeat with N model seeds")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, parse_overrides(args.set))
    repeat(lambda c: cross_validate(c, args.model), cfg, args.model, args.seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
