# Swedish influenza XGBoost model

This repository contains `zhang-xgb`, a Poisson XGBoost model for the Swedish Influenza Forecast Hub.

## Model

For each forecast horizon, the model is fitted to pooled weekly observations from Sweden, Skåne, and Västra Götaland. It uses 22 features describing recent case counts, annual seasonality, school holidays, location, and calendar era. The latest observed count provides the starting level, and the trees learn a multiplicative adjustment. The 2020/21 season is excluded.

The model produces mean forecasts for horizons 0–3 using case data published by the hub. Features and hyperparameters were frozen on 1 November 2026; the trees are refitted weekly. See the [technical feature description](doc/feature-description.pdf) and [frozen settings](config/frozen-model.json) for details.

## Installation and tests

Use Python 3.13. From this repository's root, install dependencies and run tests with a local hub checkout:

```bash
python -m pip install -r requirements.txt
ZHANG_XGB_HUB_ROOT=/path/to/swedish_forecasting_hub \
  python -B -m unittest discover -s tests -v
```

## Create a forecast

Run the model from the root of an up-to-date local clone of `philipgerlee/swedish_forecasting_hub`:

```bash
python /path/to/swedish-influenza-xgb-model/run_forecast.py --hub-root .
```

The command selects the next reference Sunday from the published data and writes `model-output/zhang-xgb/YYYY-MM-DD-zhang-xgb.csv`. Live reference dates are supported from 8 November 2026 through 23 May 2027, with submissions due Sunday at 23:59 Europe/Stockholm.

Create all 33 retrospective 2025/26 forecast files in a fresh output directory:

```bash
PYTHONPATH=/path/to/swedish-influenza-xgb-model \
python /path/to/swedish-influenza-xgb-model/supplementary_code/prepare.py \
  --hub-root . --output-dir /path/to/new-output/zhang-xgb
```

The hub repository owns the weekly submission workflow. Once the [workflow template](automation/run-zhang-xgb.yml) is installed there, newly merged target data trigger model checkout, forecast generation, validation, and a forecast pull request. The hub operator reviews and merges the submission.

## License

Code is released under the [MIT License](LICENSE). Forecast output in the hub is released under CC BY 4.0.
