"""Read the per-date season files (10 m + native 20 m) on one common 10 m grid."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import rasterio

from . import BAND_ORDER


@dataclass
class SeasonDate:
    day: str
    path_10m: Path
    path_20m: Path

    @property
    def doy(self) -> int:
        return date.fromisoformat(self.day).timetuple().tm_yday


def list_dates(season_dir: str | Path) -> list[SeasonDate]:
    """Dates with a record file and both rasters present, sorted by day."""
    season_dir = Path(season_dir)
    out = []
    for rec_path in sorted(season_dir.glob("S2_*_record.json")):
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        p10 = season_dir / rec["files"]["10m"]["name"]
        p20 = season_dir / rec["files"]["20m"]["name"]
        if p10.exists() and p20.exists():
            out.append(SeasonDate(rec["day"], p10, p20))
    if not out:
        raise FileNotFoundError(f"no verified season dates in {season_dir}")
    return sorted(out, key=lambda d: d.day)


def grid_of(season_date: SeasonDate):
    with rasterio.open(season_date.path_10m) as src:
        return src.transform, src.width, src.height, src.crs


def _index_20m(t10, w10, h10, t20, w20, h20):
    """Row/col of the native 20 m cell under each 10 m pixel centre."""
    xs = t10.c + (np.arange(w10) + 0.5) * t10.a
    ys = t10.f + (np.arange(h10) + 0.5) * t10.e
    cols = np.floor((xs - t20.c) / t20.a).astype(int)
    rows = np.floor((ys - t20.f) / t20.e).astype(int)
    if cols.min() < 0 or rows.min() < 0 or cols.max() >= w20 or rows.max() >= h20:
        raise ValueError("20 m raster does not cover the 10 m grid")
    return rows, cols


def read_date(season_date: SeasonDate, bands_10m: list[str], bands_20m: list[str],
              scl_valid: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Return (uint16 [10, H, W] in BAND_ORDER, bool valid [H, W]).

    20 m bands are repeated onto the 10 m grid (no interpolation).
    """
    with rasterio.open(season_date.path_10m) as s10, rasterio.open(season_date.path_20m) as s20:
        names10, names20 = list(s10.descriptions), list(s20.descriptions)
        if s10.crs != s20.crs:
            raise ValueError(f"{season_date.day}: CRS mismatch between 10 m and 20 m files")
        rows, cols = _index_20m(s10.transform, s10.width, s10.height,
                                s20.transform, s20.width, s20.height)
        layers = {}
        for b in bands_10m:
            layers[b] = s10.read(names10.index(b) + 1)
        for b in bands_20m:
            layers[b] = s20.read(names20.index(b) + 1)[np.ix_(rows, cols)]
        scl = s10.read(names10.index("SCL") + 1)
    cube = np.stack([layers[b] for b in BAND_ORDER]).astype(np.uint16)
    valid = np.isin(scl, scl_valid) & (cube.max(axis=0) > 0)
    return cube, valid
