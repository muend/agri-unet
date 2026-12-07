"""Confusion matrix, per-class precision/recall/F1/IoU, field-level voting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Rows = reference, columns = prediction."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    idx = y_true * n_classes + y_pred
    return np.bincount(idx, minlength=n_classes ** 2).reshape(n_classes, n_classes)


def scores(cm: np.ndarray, classes: list[str]) -> dict:
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp

    def div(a, b):
        return np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)

    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    f1 = div(2 * tp, 2 * tp + fp + fn)
    iou = div(tp, tp + fp + fn)
    present = cm.sum(axis=1) > 0        # macro over classes that exist in the reference
    rnd = lambda v: None if np.isnan(v) else round(float(v), 4)
    return {
        "per_class": {c: {"precision": rnd(precision[i]), "recall": rnd(recall[i]),
                          "f1": rnd(f1[i]), "iou": rnd(iou[i]), "support": int(cm[i].sum())}
                      for i, c in enumerate(classes)},
        "macro_f1": rnd(np.nanmean(f1[present])) if present.any() else None,
        "macro_iou": rnd(np.nanmean(iou[present])) if present.any() else None,
        "accuracy": rnd(tp.sum() / cm.sum()) if cm.sum() else None,
        "confusion": cm.astype(int).tolist(),
    }


def field_vote(field: np.ndarray, y_pred: np.ndarray, n_classes: int):
    """Majority vote per field. Returns (field indices, voted class)."""
    ids = np.unique(field)
    voted = np.array([np.bincount(y_pred[field == f], minlength=n_classes).argmax()
                      for f in ids])
    return ids, voted


def evaluate(y_true, y_pred, field, field_class, classes: list[str]) -> dict:
    """Pixel-level and field-level scores for one set of predictions."""
    n = len(classes)
    ids, voted = field_vote(field, y_pred, n)
    return {"pixel": scores(confusion(y_true, y_pred, n), classes),
            "field": scores(confusion(field_class[ids], voted, n), classes)}


def pool(results: list[dict], classes: list[str]) -> dict:
    """Combine repeated runs: summed confusion matrices plus per-run spread."""
    out = {}
    for level in ("pixel", "field"):
        cm = sum(np.array(r[level]["confusion"]) for r in results)
        out[level] = scores(cm, classes)
        f1 = [r[level]["macro_f1"] for r in results if r[level]["macro_f1"] is not None]
        out[level]["runs_macro_f1"] = f1
        out[level]["runs_macro_f1_mean"] = round(float(np.mean(f1)), 4) if f1 else None
        out[level]["runs_macro_f1_std"] = round(float(np.std(f1)), 4) if f1 else None
    return out


def save_report(out_dir: str | Path, name: str, result: dict, classes: list[str],
                meta: dict) -> Path:
    """Write <name>.json, a Markdown table and a confusion-matrix PNG."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(
        json.dumps({"meta": meta, **result}, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [f"# {name}", ""]
    if meta.get("label_source") == "weak":
        lines += ["> Weak (unverified) labels: pipeline rehearsal, not a result.", ""]
    for level in ("field", "pixel"):
        s = result[level]
        spread = (f" (runs: {s['runs_macro_f1_mean']} ± {s['runs_macro_f1_std']})"
                  if s.get("runs_macro_f1") else "")
        lines += [f"## {level} level: macro F1 {s['macro_f1']}{spread}, "
                  f"macro IoU {s['macro_iou']}, accuracy {s['accuracy']}", "",
                  "| class | precision | recall | F1 | IoU | support |", "|---|---|---|---|---|---|"]
        for c in classes:
            p = s["per_class"][c]
            lines.append(f"| {c} | {p['precision']} | {p['recall']} | {p['f1']} | "
                         f"{p['iou']} | {p['support']} |")
        lines.append("")
    (out_dir / f"{name}.md").write_text("\n".join(lines), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return out_dir / f"{name}.json"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, level in zip(axes, ("field", "pixel")):
        cm = np.array(result[level]["confusion"])
        ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{name} · {level}")
        ax.set_xticks(range(len(classes)), classes, rotation=30, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("prediction")
        ax.set_ylabel("reference")
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_confusion.png", dpi=150)
    plt.close(fig)
    return out_dir / f"{name}.json"
