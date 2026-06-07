# Fraud Detection — Adey Innovations Inc.

End-to-end fraud detection pipeline covering e-commerce and bank credit-card transactions.

## Project Structure

```
fraud-detection/
├── .vscode/settings.json
├── .github/workflows/unittests.yml
├── data/
│   ├── raw/                  # Original datasets (gitignored)
│   └── processed/            # Cleaned & feature-engineered data (gitignored)
├── notebooks/
│   ├── eda-fraud-data.ipynb
│   ├── eda-creditcard.ipynb
│   ├── feature-engineering.ipynb
│   ├── modeling.ipynb
│   └── shap-explainability.ipynb
├── src/__init__.py
├── tests/__init__.py
├── models/                   # Saved model artefacts (gitignored)
├── scripts/
│   └── README.md
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
```

## Data

Place the three raw CSV files inside `data/raw/`:

| File                       | Description                                    |
| -------------------------- | ---------------------------------------------- |
| `Fraud_Data.csv`           | E-commerce transactions                        |
| `IpAddress_to_Country.csv` | IP range → country lookup                      |
| `creditcard.csv`           | Bank credit-card transactions (PCA-anonymised) |

## Notebooks

| Notebook                    | Purpose                                                              |
| --------------------------- | -------------------------------------------------------------------- |
| `eda-fraud-data.ipynb`      | EDA, geolocation merge, class imbalance analysis for e-commerce data |
| `eda-creditcard.ipynb`      | EDA and class imbalance analysis for credit-card data                |
| `feature-engineering.ipynb` | Velocity features, time features, scaling, encoding, SMOTE           |
| `modeling.ipynb`            | Model training and evaluation (LR, RF, XGBoost, LightGBM)            |
| `shap-explainability.ipynb` | SHAP global importance and force plots                               |

## Key Dates

- Interim-1 Submission: 07 Jun 2026 20:00 UTC
- Interim-2 Submission: 14 Jun 2026 20:00 UTC
- Final Submission: 16 Jun 2026 20:00 UTC
