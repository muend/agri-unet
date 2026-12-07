"""Field label tables: verified labels (CSV template) and weak rehearsal labels."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

COLUMNS = ["field_id", "class", "crop_detail", "season_year", "evidence_type",
           "evidence_date", "evidence_ref", "confidence", "verified_by", "notes"]
EVIDENCE_TYPES = {"kaynak", "goruntu", "saha", "telefon"}
CONFIDENCE = {"yuksek", "orta", "dusuk"}


@dataclass
class Field:
    field_id: str
    geometry: dict            # GeoJSON geometry, EPSG:4326
    properties: dict


def load_fields(paths: list[str | Path]) -> dict[str, Field]:
    fields: dict[str, Field] = {}
    for path in paths:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        for feat in doc["features"]:
            props = feat.get("properties") or {}
            fid = props.get("field_id")
            geom = feat.get("geometry")
            if not fid or not geom or geom["type"] not in ("Polygon", "MultiPolygon"):
                continue
            if fid in fields:
                raise ValueError(f"duplicate field_id across geometry files: {fid}")
            fields[fid] = Field(fid, geom, props)
    return fields


def load_negatives(paths: list[str | Path], id_property: str = "osm_id") -> dict[str, Field]:
    """Non-agricultural reference polygons (forest, water, built-up ...)."""
    out: dict[str, Field] = {}
    for path in paths or []:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        for n, feat in enumerate(doc["features"]):
            geom = feat.get("geometry")
            if not geom or geom["type"] not in ("Polygon", "MultiPolygon"):
                continue
            props = feat.get("properties") or {}
            fid = f"NEG-{props.get(id_property) or n}"
            out[fid] = Field(fid, geom, props)
    return out


def read_csv(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [{k: (v or "").strip() for k, v in row.items()} for row in csv.DictReader(f)]


def validate_labels(rows: list[dict], classes: list[str], field_ids: set[str],
                    study_year: int) -> list[str]:
    """Return a list of human-readable problems; empty means the table is accepted."""
    problems, seen = [], set()
    if rows and set(COLUMNS) - set(rows[0]):
        return [f"missing columns: {sorted(set(COLUMNS) - set(rows[0]))}"]
    for n, row in enumerate(rows, start=2):       # header is line 1
        fid = row["field_id"]
        where = f"line {n} ({fid or '?'})"
        if not fid:
            problems.append(f"{where}: empty field_id")
            continue
        if fid in seen:
            problems.append(f"{where}: duplicate field_id")
        seen.add(fid)
        if fid not in field_ids:
            problems.append(f"{where}: no polygon with this field_id")
        if row["class"] not in classes:
            problems.append(f"{where}: class '{row['class']}' not in {classes}")
        if row["season_year"] != str(study_year):
            problems.append(f"{where}: season_year must be {study_year}")
        if row["evidence_type"] not in EVIDENCE_TYPES:
            problems.append(f"{where}: evidence_type must be one of {sorted(EVIDENCE_TYPES)}")
        if row["confidence"] not in CONFIDENCE:
            problems.append(f"{where}: confidence must be one of {sorted(CONFIDENCE)}")
        try:
            date.fromisoformat(row["evidence_date"])
        except ValueError:
            problems.append(f"{where}: evidence_date must be YYYY-MM-DD")
        if not row["evidence_ref"]:
            problems.append(f"{where}: evidence_ref is empty (URL, photo id or call note)")
    return problems


def weak_labels(fields: dict[str, Field], rules: list[dict]) -> dict[str, str]:
    """First matching rule wins. Values compare case-insensitively as substrings
    of ';'-separated property tokens."""
    out = {}
    for fid, field in fields.items():
        for rule in rules:
            raw = str(field.properties.get(rule["property"]) or "").lower()
            tokens = {t.strip() for t in raw.replace(",", ";").split(";")}
            if tokens & {str(v).lower() for v in rule["values"]}:
                out[fid] = rule["class"]
                break
    return out


def field_labels(cfg: dict, fields: dict[str, Field]) -> tuple[dict[str, str], str]:
    """field_id -> class name, plus the label source tag stored with the dataset."""
    source = cfg["labels"]["source"]
    if source == "verified":
        rows = read_csv(cfg["paths"]["labels_csv"])
        problems = validate_labels(rows, cfg["classes"], set(fields), cfg["study_year"])
        if problems:
            raise ValueError("label table rejected:\n  " + "\n  ".join(problems))
        labels = {r["field_id"]: r["class"] for r in rows}
    elif source == "weak":
        labels = weak_labels(fields, cfg["labels"]["weak_rules"])
    else:
        raise ValueError(f"labels.source must be weak or verified, got {source}")

    excluded = set()
    review = cfg["paths"].get("review_csv")
    bad = {v.lower() for v in cfg["labels"].get("exclude_review_values", [])}
    if review and bad and Path(review).exists():
        for row in read_csv(review):
            if row.get("visual_review", "").lower() in bad:
                excluded.add(row["field_id"])
    return {f: c for f, c in labels.items() if f not in excluded}, source


def main(argv=None) -> int:
    import argparse
    from .config import load_config, parse_overrides

    ap = argparse.ArgumentParser(description="Validate a verified label table.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--labels", help="defaults to paths.labels_csv")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args(argv)
    cfg = load_config(args.config, parse_overrides(args.set))
    fields = load_fields(cfg["paths"]["field_geometries"])
    rows = read_csv(args.labels or cfg["paths"]["labels_csv"])
    problems = validate_labels(rows, cfg["classes"], set(fields), cfg["study_year"])
    counts = {c: sum(r["class"] == c for r in rows) for c in cfg["classes"]}
    print(f"{len(rows)} rows, per class: {counts}")
    for p in problems:
        print("  PROBLEM", p)
    print("ACCEPTED" if not problems else f"REJECTED ({len(problems)} problems)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
