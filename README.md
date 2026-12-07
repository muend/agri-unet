# agri-unet

Crop-type models for **sparse-label Sentinel-2 time series**: a Random Forest
baseline, a TempCNN (pixel time series) and a temporal U-Net trained with
partial labels. Built for a TÜBİTAK 2209-A crop-mapping study; data preparation
lives in [sentinel-crop-pipeline](https://github.com/muend/sentinel-crop-pipeline).

This repository contains code only. Imagery, field polygons, labels, weights
and results stay in private storage.

## Why sparse labels

Reference fields are small (often 50–200 Sentinel-2 pixels) and few. A classic
U-Net needs densely labelled tiles, so here:

- the U-Net sees whole 128×128 time-series patches, but the loss is computed
  only on pixels of labelled training fields (`ignore_index` elsewhere);
- its encoder is shared across dates and pooled over time, so it accepts any
  number of dates and can be pre-trained on PASTIS, then fine-tuned;
- RF and TempCNN work on per-pixel time series and serve as baselines.

## Train elsewhere, map anywhere

1. `agri_unet.pastis` trains the U-Net on PASTIS (France) with its classes
   grouped into vineyard / orchard / annual crops / non-farm.
2. `agri_unet.predict` maps any season folder with that checkpoint. No local
   labels are used; optional polygons get a per-field class table.
3. If local labelled fields exist, `--score` measures the transfer, and
   `train_unet --final` fine-tunes before the final map.

A model trained in one region is not guaranteed to work in another: crop
calendars, varieties and field sizes differ. Report the transfer score, not the
source-region score, for a new area.

## Evaluation rules

- A field is never split between train and test. Fields in the same spatial
  block (default 2.56 km) or with overlapping polygons share a fold.
- Scores are pooled over grouped cross-validation folds and reported at pixel
  level (F1, IoU) and field level (majority vote).
- `labels.source: weak` uses unverified map/producer claims. Reports from such
  runs are marked as a pipeline rehearsal and must not be cited as results.
- The U-Net uses a fixed epoch budget; nothing is tuned on a test fold.
  Test-fold pixels are visible as unlabelled input context in neighbouring
  training patches only when a field crosses a patch edge.

## Usage

```bash
pip install -e ".[torch,dev]"
pytest                                               # synthetic end-to-end tests

python -m agri_unet.dataset     --config configs/urla_v0.yaml
python -m agri_unet.train_pixel --config configs/urla_v0.yaml --model rf
python -m agri_unet.train_pixel --config configs/urla_v0.yaml --model tempcnn
python -m agri_unet.train_unet  --config configs/urla_v0.yaml
python -m agri_unet.pastis      --config configs/urla_v0.yaml --root PASTIS --out pastis_unet.pt
python -m agri_unet.train_unet  --config configs/urla_v0.yaml --final --set unet.pretrained=pastis_unet.pt
python -m agri_unet.predict     --season-dir SEASON --checkpoint final_unet.pt --out MAP
python -m agri_unet.labels      --config configs/urla_v0.yaml   # validate a label table
```

Any config value can be overridden with `--set key=value`.
`notebooks/urla_v0_colab.ipynb` runs the same steps in Google Colab.

## Inputs

- Season folder: per date `S2_<yyyymmdd>_10m.tif` (B02 B03 B04 B08 SCL),
  `S2_<yyyymmdd>_20m.tif` (B05 B06 B07 B8A B11 B12, native grid) and a record JSON.
- Field polygons: GeoJSON, EPSG:4326, property `field_id`.
- Verified labels: `templates/labels_template.csv` (class, season year,
  evidence type/date/reference, confidence). Rejected tables stop the build.

## License

Apache-2.0
