"""Unattended end-to-end run: one command, every step, resumable.

Steps run as separate processes so a crash or out-of-memory in one does not
take the others down. A failed step is logged and steps that do not depend on
it still run. Finished steps are skipped on a re-run (delete RUN_STATUS.json
or pass --force to redo). Progress is written to <results_dir>/RUN_LOG.txt and
RUN_STATUS.json after every step.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PASTIS_URL = "https://zenodo.org/records/5012942/files/PASTIS.zip"
PASTIS_BYTES = 28_760_245_504


def plan(cfg_path, root, cfg, scratch, pastis_minutes, seeds_pixel, seeds_unet,
         predict_batch) -> list[dict]:
    """Ordered steps: name, command (list or callable), names it depends on."""
    py = [sys.executable, "-u", "-m"]
    c = ["--config", str(cfg_path)]
    res = Path(cfg["paths"]["results_dir"])
    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    pastis_ckpt = ckpt_dir / "pastis_unet.pt"
    pre = ["--set", f"unet.pretrained={pastis_ckpt}"]
    pastis_root = Path(scratch) / "pastis" / "PASTIS"
    fields = [str(p) for p in cfg["paths"]["field_geometries"]]
    return [
        {"name": "season_download", "needs": [], "retries": 3,
         "cmd": [sys.executable, "-u", str(Path(root) / "code" / "colab_season_download.py"),
                 "--out-dir", cfg["paths"]["season_dir"]]},
        {"name": "dataset", "needs": ["season_download"], "cmd": py + ["agri_unet.dataset"] + c},
        {"name": "rf", "needs": ["dataset"],
         "cmd": py + ["agri_unet.train_pixel"] + c + ["--model", "rf", "--seeds", str(seeds_pixel)]},
        {"name": "tempcnn", "needs": ["dataset"],
         "cmd": py + ["agri_unet.train_pixel"] + c + ["--model", "tempcnn",
                                                       "--seeds", str(seeds_pixel)]},
        {"name": "pastis_download", "needs": [],
         "cmd": lambda log, execute: download_pastis(Path(scratch) / "pastis", log)},
        {"name": "pastis_train", "needs": ["pastis_download"],
         "cmd": py + ["agri_unet.pastis"] + c + ["--root", str(pastis_root), "--out",
                                                 str(pastis_ckpt), "--max-minutes",
                                                 str(pastis_minutes)]},
        {"name": "map_pastis_only", "needs": ["pastis_train", "season_download"],
         "cmd": py + ["agri_unet.predict"] + c + [
             "--checkpoint", str(pastis_ckpt), "--out", str(res / "map_pastis_only"),
             "--score", "transfer_pastis_only", "--cache-dir", str(scratch),
             "--batch-size", str(predict_batch)]},
        {"name": "unet_pretrained_cv", "needs": ["pastis_train", "dataset"],
         "cmd": py + ["agri_unet.train_unet"] + c + ["--seeds", str(seeds_unet)] + pre},
        # still produces a map when the PASTIS branch failed (then trained from scratch)
        {"name": "final_model", "needs": ["dataset"],
         "cmd": lambda log, execute: execute(
             py + ["agri_unet.train_unet"] + c + ["--final"]
             + (pre if pastis_ckpt.exists() else []))},
        {"name": "map_final", "needs": ["final_model"],
         "cmd": py + ["agri_unet.predict"] + c + [
             "--checkpoint", str(ckpt_dir / "final_unet.pt"), "--out", str(res / "map_final"),
             "--fields", *fields, "--cache-dir", str(scratch),
             "--batch-size", str(predict_batch)]},
        # ablation, least important: last
        {"name": "unet_scratch_cv", "needs": ["dataset"],
         "cmd": py + ["agri_unet.train_unet"] + c + ["--seeds", str(seeds_unet)]},
    ]


def download_pastis(target: Path, log) -> None:
    """Resumable download + extraction of PASTIS into <target>/PASTIS."""
    target.mkdir(parents=True, exist_ok=True)
    marker = target / "PASTIS" / "metadata.geojson"
    if marker.exists() and (target / "EXTRACTED").exists():
        log("PASTIS already extracted")
        return
    free = shutil.disk_usage(target).free
    if free < 65e9 and not (target / "PASTIS.zip").exists():
        raise RuntimeError(f"only {free / 1e9:.0f} GB free in {target}; PASTIS needs about 65 GB")
    zip_path = target / "PASTIS.zip"
    for attempt in range(6):
        if zip_path.exists() and zip_path.stat().st_size == PASTIS_BYTES:
            break
        subprocess.run(["wget", "-c", "-nv", "--tries=5", "-O", str(zip_path), PASTIS_URL],
                       check=False)
    if zip_path.stat().st_size != PASTIS_BYTES:
        raise RuntimeError(f"PASTIS.zip incomplete: {zip_path.stat().st_size} bytes")
    log("download complete, extracting")
    subprocess.run(["unzip", "-q", "-o", str(zip_path), "-d", str(target)], check=True)
    if not marker.exists():
        raise RuntimeError("archive extracted but PASTIS/metadata.geojson is missing")
    (target / "EXTRACTED").write_text("ok")
    zip_path.unlink()            # free 29 GB for the scene cube cache


def preflight(cfg, root, log) -> list[str]:
    """Problems that would waste the whole run. Empty list = good to go."""
    problems = []
    try:
        import torch
        if not torch.cuda.is_available():
            problems.append("no GPU: set the runtime type to a GPU and restart")
        else:
            gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            log(f"GPU: {torch.cuda.get_device_name(0)} ({gb:.0f} GB)")
    except ImportError:
        problems.append("torch is not installed")
    for path in cfg["paths"]["field_geometries"] + (cfg["paths"].get("negative_geometries") or []):
        if not Path(path).exists():
            problems.append(f"missing input file: {path}")
    if not (Path(root) / "code" / "colab_season_download.py").exists():
        problems.append("code/colab_season_download.py not found under the Drive root")
    season_done = (Path(cfg["paths"]["season_dir"]) / "SEASON_STATUS.json").exists()
    if not season_done:
        if not (os.environ.get("CDSE_CLIENT_ID") and os.environ.get("CDSE_CLIENT_SECRET")):
            problems.append("CDSE_CLIENT_ID / CDSE_CLIENT_SECRET are not in the environment "
                            "(grant this notebook access to the Colab Secrets)")
        else:
            try:
                import requests
                r = requests.post(
                    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE"
                    "/protocol/openid-connect/token", timeout=60,
                    data={"grant_type": "client_credentials",
                          "client_id": os.environ["CDSE_CLIENT_ID"],
                          "client_secret": os.environ["CDSE_CLIENT_SECRET"]})
                if r.status_code != 200:
                    problems.append(f"CDSE rejected the credentials (HTTP {r.status_code})")
                else:
                    log("CDSE credentials accepted")
            except Exception as exc:      # network problems are reported, not fatal to diagnose
                problems.append(f"could not reach CDSE: {exc}")
    return problems


def run(cfg_path, root, scratch="/content", pastis_minutes=90, seeds_pixel=5, seeds_unet=3,
        predict_batch=16, only=None, force=False, overrides=None, steps=None) -> dict:
    from .config import load_config

    import yaml

    cfg = load_config(cfg_path, overrides)
    res = Path(cfg["paths"]["results_dir"])
    res.mkdir(parents=True, exist_ok=True)
    # every step reads the same effective config (overrides included)
    cfg_path = res / "run_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                        encoding="utf-8")
    log_path, status_path = res / "RUN_LOG.txt", res / "RUN_STATUS.json"
    status = (json.loads(status_path.read_text(encoding="utf-8"))
              if status_path.exists() and not force else {})

    def log(msg):
        line = f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}Z] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def execute(cmd):
        with open(log_path, "a", encoding="utf-8") as f:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace")
            for line in proc.stdout:
                print(line, end="", flush=True)
                f.write(line)
            if proc.wait() != 0:
                raise RuntimeError(f"exit code {proc.returncode}")

    log("=" * 60)
    problems = preflight(cfg, root, log) if steps is None else []
    if problems:
        for p in problems:
            log(f"PREFLIGHT PROBLEM: {p}")
        log("Nothing was started. Fix the problems above and run the cell again.")
        return {"preflight": problems}
    log("PREFLIGHT OK - safe to leave. Steps follow.")

    steps = steps if steps is not None else plan(
        cfg_path, root, cfg, scratch, pastis_minutes, seeds_pixel, seeds_unet, predict_batch)
    for step in steps:
        name = step["name"]
        if only and name not in only:
            continue
        if status.get(name, {}).get("state") == "ok":
            log(f"-- {name}: already done, skipped")
            continue
        blocked = [n for n in step["needs"] if status.get(n, {}).get("state") != "ok"]
        if blocked:
            status[name] = {"state": "skipped", "reason": f"needs {blocked}"}
            log(f"-- {name}: SKIPPED, needs {blocked}")
        else:
            log(f"-- {name}: start")
            t0 = time.time()
            tries = step.get("retries", 1)
            for attempt in range(1, tries + 1):
                try:
                    if callable(step["cmd"]):
                        step["cmd"](log, execute)
                    else:
                        execute(step["cmd"])
                    status[name] = {"state": "ok",
                                    "minutes": round((time.time() - t0) / 60, 1)}
                    log(f"-- {name}: OK in {status[name]['minutes']} min")
                    break
                except Exception as exc:
                    status[name] = {"state": "failed", "error": str(exc)[:500],
                                    "minutes": round((time.time() - t0) / 60, 1)}
                    log(f"-- {name}: FAILED attempt {attempt}/{tries} ({exc})")
                    if attempt < tries:
                        time.sleep(step.get("retry_wait_s", 60))
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")

    log("SUMMARY: " + ", ".join(f"{k}={v['state']}" for k, v in status.items()))
    return status


def main(argv=None) -> int:
    import argparse
    from .config import parse_overrides

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--root", required=True, help="Drive project root (holds code/)")
    ap.add_argument("--scratch", default="/content")
    ap.add_argument("--pastis-minutes", type=float, default=90)
    ap.add_argument("--seeds-pixel", type=int, default=5)
    ap.add_argument("--seeds-unet", type=int, default=3)
    ap.add_argument("--predict-batch", type=int, default=16)
    ap.add_argument("--only", nargs="*", help="run only these step names")
    ap.add_argument("--force", action="store_true", help="ignore RUN_STATUS.json")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args(argv)
    status = run(args.config, args.root, args.scratch, args.pastis_minutes, args.seeds_pixel,
                 args.seeds_unet, args.predict_batch, args.only, args.force,
                 parse_overrides(args.set))
    return 1 if "preflight" in status else 0


if __name__ == "__main__":
    raise SystemExit(main())
