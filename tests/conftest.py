"""Synthetic season + fields: three separable 'crops' on a small UTM grid."""

import json
from pathlib import Path

import numpy as np
import pyproj
import pytest
import rasterio
from rasterio.transform import from_origin

CLASSES = ["bag", "zeytinlik_meyvelik", "yillik_tarla_sebze"]
LANDUSE = {"bag": "vineyard", "zeytinlik_meyvelik": "orchard", "yillik_tarla_sebze": "farmland"}
ORIGIN = (464970.0, 4253610.0)
W = H = 384
DAYS = ["2026-03-09", "2026-04-26", "2026-06-10", "2026-07-20", "2026-09-03", "2026-10-18"]
B10 = ["B02", "B03", "B04", "B08", "SCL"]
B20 = ["B05", "B06", "B07", "B8A", "B11", "B12"]


def _nir_curve(cls: int, t: int) -> int:
    # class-specific seasonal NIR pattern
    return [[1500, 2500, 4200, 4500, 3800, 2000],
            [3200, 3300, 3400, 3400, 3300, 3200],
            [4500, 4800, 1500, 1200, 1300, 3000]][cls][t]


@pytest.fixture
def world(tmp_path):
    rng = np.random.default_rng(0)
    # 18 fields, 6 per class, 20x20 px each, spread over a 3x3 block layout
    fields, class_raster = [], np.full((H, W), -1, dtype=int)
    to_wgs = pyproj.Transformer.from_crs("EPSG:32635", "EPSG:4326", always_xy=True).transform
    n = 0
    for br in range(3):
        for bc in range(3):
            for k in range(2):
                cls = n % 3
                r0, c0 = br * 128 + 20 + k * 50, bc * 128 + 20 + k * 50
                class_raster[r0:r0 + 20, c0:c0 + 20] = cls
                x0, y1 = ORIGIN[0] + c0 * 10, ORIGIN[1] - r0 * 10
                ring = [(x0, y1), (x0 + 200, y1), (x0 + 200, y1 - 200), (x0, y1 - 200), (x0, y1)]
                fields.append({"type": "Feature",
                               "geometry": {"type": "Polygon",
                                            "coordinates": [[list(to_wgs(*p)) for p in ring]]},
                               "properties": {"field_id": f"F{n:02d}",
                                              "source_landuse": LANDUSE[CLASSES[cls]],
                                              "candidate_crop_type": "None"}})
                n += 1
    geo = tmp_path / "fields.json"
    geo.write_text(json.dumps({"type": "FeatureCollection", "features": fields}))

    season = tmp_path / "season"
    season.mkdir()
    for t, day in enumerate(DAYS):
        nir = np.full((H, W), 2500, dtype=np.float64)
        for cls in range(3):
            nir[class_raster == cls] = _nir_curve(cls, t)
        nir += rng.normal(0, 120, nir.shape)
        red = 3000 - nir / 2
        ten = np.stack([red * 0.6, red * 0.8, red, nir, np.full((H, W), 4)])
        if t == 2:
            ten[4, :60, :60] = 9                      # a cloud over the first field
        twenty = np.stack([nir[::2, ::2] * f for f in (0.7, 0.85, 0.95, 1.0, 0.6, 0.4)])
        stamp = day.replace("-", "")
        for name, arr, res, bands in ((f"S2_{stamp}_10m.tif", ten, 10, B10),
                                      (f"S2_{stamp}_20m.tif", twenty, 20, B20)):
            # 20 m grid starts 10 m west/north of the 10 m grid, as in the real season
            off = 10 if res == 20 else 0
            data = np.clip(arr, 0, 65535).astype("uint16")
            if res == 20:
                data = np.pad(data, ((0, 0), (1, 0), (1, 0)), mode="edge")
            with rasterio.open(season / name, "w", driver="GTiff", dtype="uint16",
                               count=data.shape[0], width=data.shape[2], height=data.shape[1],
                               crs="EPSG:32635",
                               transform=from_origin(ORIGIN[0] - off, ORIGIN[1] + off,
                                                     res, res)) as dst:
                dst.write(data)
                for i, b in enumerate(bands, 1):
                    dst.set_band_description(i, b)
        (season / f"S2_{stamp}_record.json").write_text(json.dumps({
            "day": day, "files": {"10m": {"name": f"S2_{stamp}_10m.tif"},
                                  "20m": {"name": f"S2_{stamp}_20m.tif"}}}))

    cfg = {
        "study_year": 2026,
        "paths": {"season_dir": str(season), "field_geometries": [str(geo)],
                  "labels_csv": str(tmp_path / "labels.csv"), "review_csv": None,
                  "dataset_dir": str(tmp_path / "dataset"),
                  "results_dir": str(tmp_path / "results")},
        "classes": CLASSES,
        "labels": {"source": "weak", "exclude_review_values": [],
                   "weak_rules": [
                       {"property": "source_landuse", "values": ["vineyard"], "class": "bag"},
                       {"property": "source_landuse", "values": ["orchard"],
                        "class": "zeytinlik_meyvelik"},
                       {"property": "source_landuse", "values": ["farmland"],
                        "class": "yillik_tarla_sebze"}]},
        "sampling": {"interior_buffer_m": 7.1, "min_field_pixels": 10,
                     "max_invalid_dates_frac": 0.5},
        "split": {"folds": 3, "block_size_m": 1280, "seed": 1},
        "patches": {"size": 128, "stride": 128},
        "bands_10m": ["B02", "B03", "B04", "B08"], "bands_20m": B20,
        "scl_valid": [4, 5, 6, 7],
        "rf": {"n_estimators": 40, "min_samples_leaf": 1},
        "tempcnn": {"epochs": 15, "batch_size": 128, "lr": 0.003, "hidden": 16, "dropout": 0.1},
        "unet": {"epochs": 12, "batch_size": 3, "lr": 0.003, "base_width": 8,
                 "pretrained": None},
    }
    return {"cfg": cfg, "tmp": Path(tmp_path), "class_raster": class_raster}
