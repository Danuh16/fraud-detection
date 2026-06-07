# Notebooks

Each notebook is self-contained but reads from `../data/raw/` and writes artefacts to `../data/processed/` and `../models/`.

| Notebook                    | Inputs                                       | Outputs                                                 |
| --------------------------- | -------------------------------------------- | ------------------------------------------------------- |
| `eda-fraud-data.ipynb`      | `Fraud_Data.csv`, `IpAddress_to_Country.csv` | EDA charts, geo-merged snapshot                         |
| `eda-creditcard.ipynb`      | `creditcard.csv`                             | EDA charts                                              |
| `feature-engineering.ipynb` | raw CSVs                                     | `fraud_features.parquet`, `creditcard_features.parquet` |
| `modeling.ipynb`            | processed parquets                           | trained models in `../models/`                          |
| `shap-explainability.ipynb` | trained models + test sets                   | SHAP plots                                              |
