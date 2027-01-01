import json
import sys
from pathlib import Path

import yaml

from agri_unet import run_all


def test_runner_isolates_failures_and_resumes(world, tmp_path):
    cfg = world["cfg"]
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    flag = tmp_path / "flaky.flag"
    py = [sys.executable, "-c"]
    steps = lambda: [
        {"name": "a", "needs": [], "cmd": py + ["print('hello from a')"]},
        {"name": "flaky", "needs": [], "retries": 2, "retry_wait_s": 0,
         "cmd": py + [f"import pathlib,sys; p=pathlib.Path(r'{flag}'); "
                      "e=p.exists(); p.write_text('x'); sys.exit(0 if e else 3)"]},
        {"name": "bad", "needs": ["a"], "cmd": py + ["raise SystemExit(2)"]},
        {"name": "after_bad", "needs": ["bad"], "cmd": py + ["print('never')"]},
        {"name": "independent", "needs": ["a"],
         "cmd": lambda log, execute: execute(py + ["print('still runs')"])},
    ]
    status = run_all.run(cfg_path, tmp_path, steps=steps())
    assert {k: v["state"] for k, v in status.items()} == {
        "a": "ok", "flaky": "ok", "bad": "failed", "after_bad": "skipped",
        "independent": "ok"}
    res = Path(cfg["paths"]["results_dir"])
    log = (res / "RUN_LOG.txt").read_text(encoding="utf-8")
    assert "hello from a" in log and "still runs" in log and "never" not in log
    assert "attempt 1/2" in log
    assert yaml.safe_load((res / "run_config.yaml").read_text())["classes"] == cfg["classes"]

    again = run_all.run(cfg_path, tmp_path, steps=steps())
    log = (res / "RUN_LOG.txt").read_text(encoding="utf-8")
    assert log.count("hello from a") == 1 and "a: already done" in log
    assert again["bad"]["state"] == "failed"
    assert json.loads((res / "RUN_STATUS.json").read_text())["a"]["state"] == "ok"


def test_plan_orders_baselines_before_pastis_and_preflight_reports(world, tmp_path, monkeypatch):
    cfg = world["cfg"]
    cfg["paths"]["checkpoint_dir"] = str(tmp_path / "ckpt")
    names = [s["name"] for s in run_all.plan("cfg.yaml", tmp_path, cfg, tmp_path, 90, 5, 3, 16)]
    assert names.index("rf") < names.index("pastis_train") < names.index("map_final")
    assert names[-1] == "pastis_cache" and names[-2] == "unet_scratch_cv"
    assert {"unet_pretrained_short_cv", "unet_pretrained_lowlr_cv",
            "unet_pretrained_frozen_cv"} <= set(names)
    monkeypatch.delenv("CDSE_CLIENT_ID", raising=False)
    problems = run_all.preflight(cfg, tmp_path, lambda *_: None)
    text = " | ".join(problems)
    assert "colab_season_download.py" in text and "CDSE_CLIENT_ID" in text


def test_tag_separates_results_and_checkpoints(world, tmp_path):
    cfg = world["cfg"]
    cfg["paths"]["checkpoint_dir"] = str(tmp_path / "ckpt")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    run_all.run(cfg_path, tmp_path, steps=[], tag="long")
    eff = yaml.safe_load((Path(cfg["paths"]["results_dir"] + "_long") / "run_config.yaml")
                         .read_text())
    assert eff["paths"]["checkpoint_dir"] == str(tmp_path / "ckpt" / "long")
    assert not Path(cfg["paths"]["results_dir"]).exists()


def test_pastis_comes_from_cache_when_present(tmp_path, monkeypatch):
    import zipfile
    cache, target = tmp_path / "cache", tmp_path / "scratch"
    cache.mkdir()
    with zipfile.ZipFile(cache / "PASTIS.zip", "w") as z:
        z.writestr("PASTIS/metadata.geojson", "{}")
    monkeypatch.setattr(run_all, "PASTIS_BYTES", (cache / "PASTIS.zip").stat().st_size)
    monkeypatch.setattr(run_all, "NEEDED_FREE", 0)
    calls = []
    real = run_all.subprocess.run

    def fake(cmd, **kw):
        calls.append(cmd[0])
        if cmd[0] == "unzip":
            zipfile.ZipFile(cmd[3]).extractall(cmd[5])
            return None
        return real(cmd, **kw)

    monkeypatch.setattr(run_all.subprocess, "run", fake)
    lines = []
    run_all.download_pastis(target, lines.append, cache)
    assert "wget" not in calls and (target / "PASTIS" / "metadata.geojson").exists()
    assert any("copying PASTIS.zip" in l for l in lines)
    run_all.cache_pastis(target, cache, lines.append)
    assert any("already cached" in l for l in lines) and not (target / "PASTIS.zip").exists()
