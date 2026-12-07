import csv
import json
from pathlib import Path

import numpy as np
import pytest

from agri_unet import IGNORE, labels
from agri_unet.dataset import build, fill_gaps
from agri_unet.metrics import confusion, evaluate, scores

from .conftest import CLASSES


def test_scores_known_matrix():
    cm = confusion(np.array([0, 0, 1, 1, 2, 2]), np.array([0, 1, 1, 1, 2, 0]), 3)
    s = scores(cm, CLASSES)
    assert cm.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert s["per_class"]["zeytinlik_meyvelik"]["iou"] == round(2 / 3, 4)
    assert s["per_class"]["bag"]["f1"] == 0.5
    assert s["accuracy"] == round(4 / 6, 4)


def test_field_vote_overrides_minority_pixels():
    field = np.array([0, 0, 0, 1, 1, 1])
    r = evaluate(np.array([0, 0, 0, 1, 1, 1]), np.array([0, 0, 1, 1, 1, 0]),
                 field, np.array([0, 1]), CLASSES[:2])
    assert r["field"]["accuracy"] == 1.0 and r["pixel"]["accuracy"] == round(4 / 6, 4)


def test_fill_gaps_interpolates_and_keeps_valid():
    x = np.array([[[1.0], [99.0], [3.0], [99.0]]], dtype=np.float32)
    out = fill_gaps(x, np.array([[True, False, True, False]]))
    assert out[0, :, 0].tolist() == [1.0, 2.0, 3.0, 3.0]


def test_build_dataset_is_leak_free(world):
    cfg = world["cfg"]
    m = build(cfg, log=lambda *_: None)
    assert m["label_source"] == "weak" and m["label_warning"]
    assert m["fields_kept"] == 18 and m["patches"] == 9
    assert all(v["fields"] == 6 for v in m["per_class"].values())

    px = np.load(Path(cfg["paths"]["dataset_dir"]) / "pixels.npz")
    # strict interior: 20x20 field minus a one-pixel rim
    assert np.bincount(px["field"]).max() <= 18 * 18
    # labels agree with the raster the scene was generated from
    assert np.array_equal(px["y"], world["class_raster"][px["row"], px["col"]])
    # every group sits in exactly one fold
    for g in np.unique(px["field_group"]):
        assert len(np.unique(px["field_fold"][px["field_group"] == g])) == 1
    # cloud on date 2 reached the validity mask of the first field only
    assert not px["valid"][px["field"] == 0][:, 2].any()
    assert px["valid"][px["field"] == 17].all()
    # 20 m band sampled without shift: B8A equals NIR at the same location (noise aside)
    x = px["x"].astype(float)
    assert np.corrcoef(x[:, :, 6].ravel(), x[:, :, 7].ravel())[0, 1] > 0.98

    pt = np.load(Path(cfg["paths"]["dataset_dir"]) / "patches.npz")
    assert pt["x"].shape == (9, 6, 10, 128, 128) and pt["field"].max() == 17


def test_overlapping_fields_share_a_group_and_lose_shared_pixels(world):
    cfg = world["cfg"]
    geo = Path(cfg["paths"]["field_geometries"][0])
    doc = json.loads(geo.read_text())
    dup = json.loads(json.dumps(doc["features"][0]))
    dup["properties"]["field_id"] = "DUP"
    dup["properties"]["source_landuse"] = "orchard"
    doc["features"].append(dup)
    geo.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="enough interior"):
        cfg2 = json.loads(json.dumps(cfg))
        cfg2["labels"]["weak_rules"] = [{"property": "field_id", "values": ["f00", "dup"],
                                         "class": "bag"}]
        build(cfg2, log=lambda *_: None)        # both fields fully overlap -> no pixels left


def test_label_validator(world):
    cfg = world["cfg"]
    fields = labels.load_fields(cfg["paths"]["field_geometries"])
    good = {"field_id": "F00", "class": "bag", "crop_detail": "", "season_year": "2026",
            "evidence_type": "telefon", "evidence_date": "2026-12-10",
            "evidence_ref": "note 1", "confidence": "orta", "verified_by": "x", "notes": ""}
    assert labels.validate_labels([good], CLASSES, set(fields), 2026) == []
    bad = [dict(good, field_id="NOPE"), dict(good, **{"class": "karpuz"}),
           dict(good, season_year="2025", evidence_date="10.12.2026"), dict(good)]
    problems = labels.validate_labels(bad, CLASSES, set(fields), 2026)
    text = "\n".join(problems)
    for needle in ("no polygon", "karpuz", "season_year", "YYYY-MM-DD", "duplicate"):
        assert needle in text

    # verified source builds only from accepted rows
    with open(cfg["paths"]["labels_csv"], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=labels.COLUMNS)
        w.writeheader()
        for i, fid in enumerate(sorted(fields)[:6]):
            w.writerow(dict(good, field_id=fid, **{"class": CLASSES[i % 3]}))
    cfg["labels"]["source"] = "verified"
    m = build(cfg, log=lambda *_: None)
    assert m["label_source"] == "verified" and m["label_warning"] is None
    assert m["fields_kept"] == 6


def test_template_has_the_validator_columns():
    header = (Path(__file__).parents[1] / "templates/labels_template.csv").read_text(
        encoding="utf-8").splitlines()[0]
    assert header.split(",") == labels.COLUMNS
