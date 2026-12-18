# Dataset Directory

## Source & Attribution
- **Dataset**: Bike Sharing Dataset (Capital Bikeshare, Washington D.C., 2011–2012)
- **Official UCI Repository**: https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset
- **Direct Archive URL**: https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip
- **Citation**: Fanaee-T, Hadi, and Gama, Joao (2013), "Event labeling combining ensemble detectors and background knowledge", *Progress in Artificial Intelligence*, pp. 1–15, Springer Berlin Heidelberg, doi:10.1007/s13748-013-0040-3.

## Contents
- `raw/hour.csv` (17,379 rows, 17 columns): Primary hourly rental dataset used for training, validation, testing, and drift baseline reference. Never modified in place.
- `raw/day.csv` (731 rows, 16 columns): Daily aggregated counts (included in archive, not used as primary model input).
- `raw/Readme.txt`: Original UCI dataset documentation.
- `processed/`: Chronologically split datasets (`train.csv`, `validation.csv`, `test.csv`) and data quality summary generated deterministically by the pipeline.

## Leakage & Feature Policy
- `casual` and `registered` are strictly excluded from predictive features (`casual + registered == cnt`).
- `instant` is strictly excluded as an arbitrary row index.
- `dteday` is used solely for chronological ordering and split verification.
- `yr` (0=2011, 1=2012) is evaluated in ablation experiments and excluded from the production inference interface so predictions generalize to arbitrary future dates based on cyclical calendar and weather patterns.
