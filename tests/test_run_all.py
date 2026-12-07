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
    assert names[-1] == "unet_scratch_cv"
    monkeypatch.delenv("CDSE_CLIENT_ID", raising=False)
    problems = run_all.preflight(cfg, tmp_path, lambda *_: None)
    text = " | ".join(problems)
    assert "colab_season_download.py" in text and "CDSE_CLIENT_ID" in text
