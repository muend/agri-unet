import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from agri_unet import IGNORE, pastis, predict, train_pixel, train_unet  # noqa: E402
from agri_unet.dataset import build  # noqa: E402
from agri_unet.models import TemporalUNet, TempCNN  # noqa: E402

from .conftest import CLASSES  # noqa: E402


def test_model_shapes_and_padding_invariance():
    torch.manual_seed(0)
    assert TempCNN(14, 3, hidden=8)(torch.randn(5, 6, 14)).shape == (5, 3)
    net = TemporalUNet(10, 3, base_width=8).eval()
    x, v = torch.rand(2, 4, 10, 32, 32), torch.ones(2, 4, 32, 32, dtype=torch.bool)
    doy = torch.tensor([[60, 120, 180, 240]] * 2)
    out = net(x, v, doy)
    assert out.shape == (2, 3, 32, 32)
    # padded dates must not change the output
    xp = torch.cat([x, torch.rand(2, 2, 10, 32, 32)], dim=1)
    vp = torch.cat([v, torch.ones(2, 2, 32, 32, dtype=torch.bool)], dim=1)
    dp = torch.cat([doy, torch.tensor([[300, 330]] * 2)], dim=1)
    mask = torch.tensor([[True] * 4 + [False] * 2] * 2)
    assert torch.allclose(net(xp, vp, dp, mask), out, atol=1e-5)


def test_label_mask_hides_test_fields():
    field = np.array([[[0, 1], [-1, 1]]])
    y = train_unet.label_mask(field, np.array([2, 0]), np.array([True, False]))
    assert y.tolist() == [[[2, IGNORE], [IGNORE, IGNORE]]]


@pytest.mark.parametrize("model", ["rf", "tempcnn"])
def test_pixel_models_learn_synthetic_crops(world, model):
    cfg = world["cfg"]
    build(cfg, log=lambda *_: None)
    r = train_pixel.cross_validate(cfg, model, log=lambda *_: None)
    assert r["field"]["macro_f1"] >= 0.9 and r["pixel"]["macro_iou"] >= 0.8
    out = Path(cfg["paths"]["results_dir"])
    saved = json.loads((out / f"{model}.json").read_text())
    assert saved["meta"]["label_source"] == "weak"
    assert "rehearsal" in (out / f"{model}.md").read_text()
    assert (out / f"{model}_confusion.png").exists()


def test_unet_learns_synthetic_crops_and_reuses_pastis_weights(world, tmp_path):
    cfg = world["cfg"]
    build(cfg, log=lambda *_: None)

    # tiny PASTIS-shaped folder
    root = tmp_path / "pastis"
    (root / "DATA_S2").mkdir(parents=True)
    (root / "ANNOTATIONS").mkdir()
    rng = np.random.default_rng(0)
    feats = []
    for pid, fold in ((1, 1), (2, 2), (3, 4)):
        t = 5 + pid
        target = np.zeros((3, 32, 32), dtype=np.uint8)
        target[0, :16] = 8          # grapevine
        target[0, 16:, :16] = 3     # corn
        target[0, 16:, 16:] = 19    # void -> ignored
        data = rng.integers(200, 3000, (t, 10, 32, 32)).astype(np.int16)
        data[:, 6, :16] += 3000
        np.save(root / "DATA_S2" / f"S2_{pid}.npy", data)
        np.save(root / "ANNOTATIONS" / f"TARGET_{pid}.npy", target)
        feats.append({"properties": {"ID_PATCH": pid, "Fold": fold, "dates-S2": {
            str(i): 20190101 + 100 * i for i in range(t)}}})
    (root / "metadata.geojson").write_text(json.dumps({"features": feats}))

    assert pastis.class_lut(CLASSES)[[8, 16, 3, 0, 19]].tolist() == [0, 1, 2, IGNORE, IGNORE]
    assert pastis.class_lut(CLASSES + ["tarim_disi"])[[0, 1]].tolist() == [3, IGNORE]
    ckpt = tmp_path / "ckpt" / "pastis.pt"
    res = pastis.pretrain(root, ckpt, CLASSES, epochs=2, batch_size=2, base_width=8,
                          max_dates=6, log=lambda *_: None)
    assert ckpt.exists() and res["per_class"]["zeytinlik_meyvelik"]["support"] == 0
    # resumable: the next call continues after the stored epoch instead of restarting
    lines = []
    pastis.pretrain(root, ckpt, CLASSES, epochs=2, batch_size=2, base_width=8,
                    max_dates=6, log=lines.append)
    assert any("resuming after epoch 2" in str(l) for l in lines)
    hist = json.loads(ckpt.with_suffix(".json").read_text())
    assert hist["best_epoch"] == 2 and len(hist["history"]) == 2
    # a time budget shrinks the epoch count from a measured step time
    lines = []
    pastis.pretrain(root, tmp_path / "budget" / "p.pt", CLASSES, epochs=50, batch_size=1,
                    base_width=8, max_dates=6, max_minutes=0.0005, probe_steps=1,
                    log=lines.append)
    assert any("time budget" in str(l) and "instead of 50" in str(l) for l in lines)

    cfg["unet"]["pretrained"] = str(ckpt)
    lines = []
    r = train_unet.cross_validate(cfg, log=lines.append)
    assert any("loaded" in str(l) and "/" in str(l) for l in lines)
    assert r["field"]["macro_f1"] >= 0.8
    assert (Path(cfg["paths"]["results_dir"]) / "unet_pretrained.json").exists()

    # a checkpoint that never saw this scene: scoring it is a transfer test
    out = tmp_path / "zero_shot"
    summary = predict.run(cfg["paths"]["season_dir"], ckpt, out, cfg=cfg,
                          score_tag="zero_shot", log=lambda *_: None)
    assert summary["score"]["held_out"] is True
    assert json.loads((out / "zero_shot.json").read_text())["meta"]["trained_on"] == ["PASTIS"]


def test_negatives_final_model_and_label_free_map(world, tmp_path):
    import pyproj
    import rasterio
    from .conftest import ORIGIN

    cfg = world["cfg"]
    to_wgs = pyproj.Transformer.from_crs("EPSG:32635", "EPSG:4326", always_xy=True).transform
    feats = []
    for n, (r0, c0) in enumerate([(95, 95), (223, 223), (351, 351), (95, 351), (351, 95)]):
        x0, y1 = ORIGIN[0] + c0 * 10, ORIGIN[1] - r0 * 10
        ring = [(x0, y1), (x0 + 300, y1), (x0 + 300, y1 - 300), (x0, y1 - 300), (x0, y1)]
        feats.append({"type": "Feature", "properties": {"osm_id": f"way/{n}"},
                      "geometry": {"type": "Polygon",
                                   "coordinates": [[list(to_wgs(*q)) for q in ring]]}})
    neg = tmp_path / "neg.json"
    neg.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    cfg["classes"] = CLASSES + ["tarim_disi"]
    cfg["labels"]["negative_class"] = "tarim_disi"
    cfg["paths"]["negative_geometries"] = [str(neg)]
    cfg["paths"]["checkpoint_dir"] = str(tmp_path / "ckpt")
    cfg["unet"]["epochs"] = 25

    m = build(cfg, log=lambda *_: None)
    assert m["per_class"]["tarim_disi"]["fields"] == 5 and m["negative_source"]

    ckpt = train_unet.fit_final(cfg, log=lambda *_: None)
    out = tmp_path / "map"
    fields_only = predict.run(cfg["paths"]["season_dir"], ckpt, out,
                              fields_paths=cfg["paths"]["field_geometries"],
                              log=lambda *_: None)
    assert fields_only["fields_read"] == 18 and "score" not in fields_only
    with rasterio.open(out / "crop_map.tif") as src:
        cls = src.read(1)
        assert src.crs.to_epsg() == 32635 and cls.shape == (384, 384)
    truth = world["class_raster"]
    assert (cls[truth >= 0] == truth[truth >= 0]).mean() > 0.85
    # unlabelled background between fields is mostly mapped as non-farm
    bg = (truth < 0)
    assert (cls[bg] == 3).mean() > 0.6
    rows = (out / "fields.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0].startswith("field_id,predicted_class") and len(rows) == 19
    for name in ("confidence.tif", "crop_map.png", "map_summary.json"):
        assert (out / name).exists()

    scored = predict.run(cfg["paths"]["season_dir"], ckpt, tmp_path / "map2", cfg=cfg,
                         score_tag="final_on_train", log=lambda *_: None)
    assert scored["score"]["held_out"] is False


def test_tile_origins_cover_edges():
    assert predict.tile_origins(300, 128, 64) == [0, 64, 128, 172]
    assert predict.tile_origins(100, 128, 64) == [0]


def test_repeat_pools_runs(world):
    cfg = world["cfg"]
    build(cfg, log=lambda *_: None)
    pooled = train_pixel.repeat(lambda c: train_pixel.cross_validate(c, "rf", log=lambda *_: None),
                                cfg, "rf", 2, log=lambda *_: None)
    assert len(pooled["field"]["runs_macro_f1"]) == 2
    saved = json.loads((Path(cfg["paths"]["results_dir"]) / "rf.json").read_text())
    assert saved["meta"]["runs"] == 2
    assert sum(map(sum, saved["field"]["confusion"])) == 2 * 18
    assert "±" in (Path(cfg["paths"]["results_dir"]) / "rf.md").read_text(encoding="utf-8")


def test_non_finite_loss_never_reaches_the_weights():
    torch.manual_seed(0)
    model = TemporalUNet(10, 3, base_width=8)
    lines, calls = [], {"n": 0}

    def batches(epoch):
        for i in range(3):
            calls["n"] += 1
            x = torch.rand(1, 3, 10, 16, 16)
            if epoch == 1 and i == 1:
                x[0, 0, 0, 0, 0] = float("nan")          # poisoned batch
            yield {"x": x, "valid": torch.ones(1, 3, 16, 16, dtype=torch.bool),
                   "doy": torch.tensor([[50, 150, 250]]),
                   "y": torch.randint(0, 3, (1, 16, 16))}

    train_unet.train_model(model, batches, 3, 3, 1e-3, np.ones(3), "cpu", log=lines.append)
    assert train_unet.finite_state(model.state_dict())
    assert any("non-finite" in str(l) for l in lines) and calls["n"] == 9


def test_diverged_pastis_run_resumes_to_best_checkpoint(tmp_path):
    root = tmp_path / "pastis"
    (root / "DATA_S2").mkdir(parents=True)
    (root / "ANNOTATIONS").mkdir()
    rng = np.random.default_rng(0)
    feats = []
    for pid, fold in ((1, 1), (2, 5)):
        target = np.zeros((3, 16, 16), dtype=np.uint8)
        target[0, :8] = 8
        target[0, 8:] = 3
        np.save(root / "DATA_S2" / f"S2_{pid}.npy",
                rng.integers(200, 3000, (4, 10, 16, 16)).astype(np.int16))
        np.save(root / "ANNOTATIONS" / f"TARGET_{pid}.npy", target)
        feats.append({"properties": {"ID_PATCH": pid, "Fold": fold, "dates-S2": {
            str(i): 20190101 + 100 * i for i in range(4)}}})
    (root / "metadata.geojson").write_text(json.dumps({"features": feats}))
    ckpt = tmp_path / "p.pt"
    kw = dict(epochs=2, batch_size=1, base_width=8, max_dates=4, val_every=1)
    first = pastis.pretrain(root, ckpt, CLASSES, log=lambda *_: None, **kw)
    best_before = torch.load(ckpt)["best_epoch"]

    last = ckpt.with_suffix(".last.pt")
    state = torch.load(last)
    state["history"].append({"epoch": 3, "loss": float("nan")})
    state["epoch"] = 3
    key = next(iter(state["model"]))
    state["model"][key] = state["model"][key] * float("nan")
    state["settings"]["epochs"] = 40
    torch.save(state, last)

    lines = []
    again = pastis.pretrain(root, ckpt, CLASSES, log=lines.append, **kw)
    assert any("diverged after epoch 3" in str(l) for l in lines)
    assert again == first and torch.load(ckpt)["best_epoch"] == best_before
    assert train_unet.finite_state(torch.load(ckpt)["model"])
    assert json.loads(ckpt.with_suffix(".json").read_text())["diverged_after_epoch"] == 3


def test_pastis_weights_never_zero_for_an_unsampled_class(tmp_path):
    (tmp_path / "ANNOTATIONS").mkdir()
    items = []
    for pid in range(6):
        target = np.zeros((3, 8, 8), dtype=np.uint8)
        target[0] = 8 if pid == 5 else 3            # grapevine only in the last patch
        np.save(tmp_path / "ANNOTATIONS" / f"TARGET_{pid}.npy", target)
        items.append({"id": pid})
    lut = pastis.class_lut(CLASSES)
    w = pastis.loss_weights(tmp_path, items, lut, 3, sample=3)   # samples patches 0, 2, 4
    assert w[0] > 0 and w[0] == w.max() and w[1] == w.max()
    w_all = pastis.loss_weights(tmp_path, items, lut, 3, sample=6)
    assert w_all[0] > w_all[2] > 0


def test_frozen_encoder_stays_fixed_and_report_is_named(world, tmp_path):
    cfg = world["cfg"]
    build(cfg, log=lambda *_: None)
    model = TemporalUNet(10, 3, base_width=8)
    ckpt = tmp_path / "pre.pt"
    torch.save({"model": model.state_dict(), "classes": CLASSES, "base_width": 8,
                "trained_on": ["PASTIS"]}, ckpt)
    cfg["unet"].update(pretrained=str(ckpt), freeze_encoder=True, epochs=2,
                       name_suffix="_frozen")
    cfg["paths"]["checkpoint_dir"] = str(tmp_path / "ckpt")
    assert train_unet.report_name(cfg["unet"]) == "unet_pretrained_frozen"
    out = train_unet.fit_final(cfg, log=lambda *_: None)
    assert out.exists()
    train_unet.cross_validate(cfg, log=lambda *_: None)
    saved = json.loads((Path(cfg["paths"]["results_dir"]) / "unet_pretrained_frozen.json")
                       .read_text())
    assert saved["meta"]["freeze_encoder"] is True
    m2 = TemporalUNet(10, 3, base_width=8)
    m2.load_state_dict(model.state_dict())
    train_unet.freeze_encoder(m2, log=lambda *_: None)
    before = {k: v.clone() for k, v in m2.enc.state_dict().items()}

    def batches(epoch):
        yield {"x": torch.rand(1, 3, 10, 16, 16),
               "valid": torch.ones(1, 3, 16, 16, dtype=torch.bool),
               "doy": torch.tensor([[50, 150, 250]]), "y": torch.randint(0, 3, (1, 16, 16))}

    train_unet.train_model(m2, batches, 3, 2, 1e-2, np.ones(3), "cpu", log=lambda *_: None)
    assert all(torch.equal(before[k], v) for k, v in m2.enc.state_dict().items())
    assert not torch.equal(model.head.weight, m2.head.weight)


def _tiny_pastis(root, folds=((1, 1), (2, 2), (3, 5))):
    (root / "DATA_S2").mkdir(parents=True)
    (root / "ANNOTATIONS").mkdir()
    rng = np.random.default_rng(0)
    feats = []
    for pid, fold in folds:
        target = np.zeros((3, 32, 32), dtype=np.uint8)
        target[0, :16, :16] = 8         # grapevine
        target[0, :16, 16:] = 1         # meadow: a fine class without a group
        target[0, 16:, :16] = 3         # corn
        target[0, 16:, 16:] = 19        # void
        data = rng.integers(200, 3000, (6, 10, 32, 32)).astype(np.int16)
        data[:, 6, :16, :16] += 3000
        np.save(root / "DATA_S2" / f"S2_{pid}.npy", data)
        np.save(root / "ANNOTATIONS" / f"TARGET_{pid}.npy", target)
        feats.append({"properties": {"ID_PATCH": pid, "Fold": fold, "dates-S2": {
            str(i): 20190101 + 100 * i for i in range(6)}}})
    (root / "metadata.geojson").write_text(json.dumps({"features": feats}))


def test_group_logits_sum_the_fine_probabilities():
    torch.manual_seed(0)
    parents = [-1, 0, 2, 2, 1]
    net = TemporalUNet(10, 3, base_width=8, parents=parents).eval()
    x, v = torch.rand(1, 3, 10, 16, 16), torch.ones(1, 3, 16, 16, dtype=torch.bool)
    doy = torch.tensor([[60, 120, 180]])
    fine = torch.softmax(net(x, v, doy, fine=True), dim=1)
    group = torch.softmax(net(x, v, doy), dim=1)
    assert group.shape == (1, 3, 16, 16)
    expect = torch.stack([fine[:, 1], fine[:, 4], fine[:, 2] + fine[:, 3]], dim=1)
    assert torch.allclose(group, expect / expect.sum(dim=1, keepdim=True), atol=1e-5)
    with pytest.raises(ValueError):
        TemporalUNet(10, 3, base_width=8, parents=[0, 0, 1])
    y = torch.tensor([0, 1, 3, IGNORE])
    assert pastis.group_targets(y, parents).tolist() == [IGNORE, 0, 2, IGNORE]


def test_fine_class_pretraining_feeds_coarse_fine_tuning(world, tmp_path):
    cfg = world["cfg"]
    build(cfg, log=lambda *_: None)
    root = tmp_path / "pastis"
    _tiny_pastis(root)
    assert pastis.fine_parents(CLASSES)[:4] == [None, None, "yillik_tarla_sebze",
                                                "yillik_tarla_sebze"]
    ckpt = tmp_path / "ckpt" / "fine.pt"
    lines = []
    res = pastis.pretrain(root, ckpt, CLASSES, epochs=2, batch_size=2, base_width=8,
                          max_dates=6, val_every=1, fine=True, doy_jitter=10,
                          log=lines.append)
    assert any("fine classes 19" in str(l) and "doy jitter 10" in str(l) for l in lines)
    saved = torch.load(ckpt)
    assert saved["fine_classes"] == pastis.PASTIS_FINE and saved["classes"] == CLASSES
    assert saved["model"]["head.weight"].shape[0] == 19
    # group scores keep the usual layout; fine scores sit beside them
    assert set(res["per_class"]) == set(CLASSES)
    assert res["fine"]["per_class"]["meadow"]["support"] > 0
    assert res["per_class"]["bag"]["support"] == res["fine"]["per_class"]["grapevine"]["support"]
    # a run without the options does not resume a fine checkpoint
    lines = []
    pastis.pretrain(root, ckpt, CLASSES, epochs=1, batch_size=2, base_width=8, max_dates=6,
                    log=lines.append)
    assert any("different settings" in str(l) for l in lines)
    pastis.pretrain(root, ckpt, CLASSES, epochs=2, batch_size=2, base_width=8,
                    max_dates=6, val_every=1, fine=True, doy_jitter=10, log=lambda *_: None)

    # coarse local labels fine-tune the fine head through the group logits
    cfg["unet"]["pretrained"] = str(ckpt)
    cfg["paths"]["checkpoint_dir"] = str(tmp_path / "out")
    lines = []
    r = train_unet.cross_validate(cfg, log=lines.append)
    assert any("fine head kept: 19" in str(l) for l in lines)
    loaded = [str(l) for l in lines if "loaded" in str(l)][0].split()[1]
    assert loaded.split("/")[0] == loaded.split("/")[1]          # head included
    assert r["field"]["macro_f1"] >= 0.8
    final = train_unet.fit_final(cfg, log=lambda *_: None)
    assert torch.load(final)["fine_parents"] == pastis.fine_parents(CLASSES)
    model, classes, _ = predict.load_checkpoint(final, "cpu")
    assert classes == CLASSES and model.head.out_channels == 19
    summary = predict.run(cfg["paths"]["season_dir"], final, tmp_path / "map",
                          log=lambda *_: None)
    assert set(summary["area_ha"]) == set(CLASSES)
