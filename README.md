# Flight Departure Delay Prediction

Predicts whether a US flight leaves the gate at least 15 minutes late, using only information available
6 hours (T − 6 h) and 1 hour (T − 1 h) before its scheduled departure.

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |  macOS/Linux: source .venv/bin/activate
pip install -e ".[dev,ui]"
pytest -q
```

## Run

Run from the repository root, in this order. Data and feature files are git-ignored and created by these steps.

```bash
# 1. Download and clean the data
python scripts/download_data.py
python scripts/download_data.py --source airports
python scripts/build_dataset.py --stage clean
python scripts/download_data.py --source weather

# 2. Build features
python scripts/build_dataset.py --stage features --checkpoint 6 --checkpoint 1

# 3. Tune and cross-validate (repeat with --checkpoint 1)
python scripts/tune.py   --checkpoint 6 --all
python scripts/run_cv.py --checkpoint 6 --all

# 4. Extra analyses
python scripts/run_analysis.py
python scripts/run_leak_canary.py

# 5. Results tables
python scripts/make_tables.py
```

`scripts/run_test.py` scores the test period once. It has already been run, so it refuses to run again
(`reports/test/LOCK`). The lead-time analysis also needs the 12 h, 3 h and 30-minute feature tables from the
[lead-time release](https://github.com/Oct8Hacker/flight-delay-prediction/releases/tag/lead-time-features-2026-11-30),
extracted into `data/processed/`.

Settings are in `configs/default.yaml`. Results are written to `reports/`.

## Dashboard

```bash
python -m streamlit run scripts/flight_delay_app.py
```

Then open http://localhost:8501.
