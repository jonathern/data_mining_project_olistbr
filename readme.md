# Olist Brazilian E-Commerce: Data Mining Project

A data-mining analysis of the public [Olist Brazilian e-commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce): about 99,000 orders placed between September 2016 and October 2018, across 9 related tables.

The project answers four business questions:

1. **Market basket:** which product categories are frequently purchased together, and how can this increase sales?
2. **Seller segmentation:** how can sellers be grouped by sales and service characteristics, and how can Olist retain each group?
3. **Unusual orders:** which orders merit operational review, and why?
4. **Delivery prediction:** at purchase time, can we predict whether an order will arrive late and how many days it will take?

## Repository contents

```text
.
├── notebooks/
│   └── Notebook.ipynb     # the full analysis (code, outputs and commentary)
├── data/
│   └── raw/               # Kaggle CSV files, downloaded by the notebook (not committed)
├── report.md              # academic report of the methods and findings
├── requirements.txt       # pinned Python dependencies
└── readme.md
```

- **`notebooks/Notebook.ipynb`**: the complete, executable analysis. Each step is followed by a markdown cell that justifies the decision and interprets the output.
- **`report.md`**: the written report, covering the problem formulation, data limitations, methods, results, critical evaluation, responsible use and references. Every number in it is produced by the notebook.

## Setup

Requirements: **Python 3.11**. All packages are pinned in `requirements.txt` to the exact versions used to produce the results.

```bash
# 1. Create and activate a virtual environment (from the repository root)
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install the pinned requirements
pip install -r requirements.txt
```

The main packages are pandas, NumPy, scikit-learn, seaborn, matplotlib, DuckDB and kagglehub. `ipykernel` is included so the environment can be used as a notebook kernel.

## Running the analysis

1. Open `notebooks/Notebook.ipynb` in VS Code or Jupyter and select the `.venv` kernel.
2. Run all cells from top to bottom. A full run takes a few minutes.

The second cell downloads the dataset from Kaggle with `kagglehub` and copies it to `data/raw/brazilian-ecommerce/`. Run the notebook from the `notebooks/` folder: the data paths are relative (`../data/raw/...`). The CSV files are excluded from git (see `.gitignore`), so this download is needed on a fresh clone.

**Reproducibility:** every random component (k-means, Isolation Forest, gradient boosting, sampling, permutation importance) uses `random_state=42`, so a full run reproduces the reported results.

## Notebook structure

| Section | What it does |
|---|---|
| Data loading | Downloads the dataset and previews the 9 tables |
| Data exploration and preparation | Checks keys, duplicates, missing values and consistency. Fixes untranslated categories, keeps uncategorised products as `unknown`, cleans geolocation, keeps one review per order, then builds the order-item table `orders_products`. Ends with a summary table of every decision |
| Product categories frequently purchased together | Category-level association analysis (support, confidence, lift) at order and customer level, and recommendations to increase sales |
| Sellers Segmentation | K-means on 9 sales and service features. Five segments, and how Olist can serve and retain each |
| Unusual Orders | Twelve business rules plus an Isolation Forest, combined into a prioritised review queue with a written justification per order. Also checks undelivered or stuck orders |
| Delivery Arrival Delays Prediction | Gradient-boosting models using purchase-time features only, a time-based train/test split, baselines, threshold analysis, monthly stability and sensitivity checks |

## Key findings

- **Data quality matters:** several silent issues were fixed. For example, dropping uncategorised products would have created 29 false "overpaid" alerts.
- **Market basket:** only 0.76% of orders mix categories, but clear home, baby/kids, tech and beauty clusters emerge. For example, `bed_bath_table` + `home_confort` has lift ≈ 3.
- **Sellers:** the top 25% of sellers generate 79% of revenue. A small group (≈ 5%) is slow, mostly late and poorly reviewed. The cluster structure is weak (silhouette ≤ 0.21), so the segments are a practical typology rather than natural groups.
- **Unusual orders:** a review queue of 2,821 orders (2.9%). Model-flagged orders average 2.8 stars, against 4.2 for the others.
- **Delivery prediction:**
  - **Delivery days:** mean absolute error of 3.64 days on unseen months, against 4.64 days for the best baseline and 12.67 days for Olist's own estimate.
  - **Late orders:** scoring late risk as "predicted − promised days" gives ROC AUC 0.77.

See `report.md` for the full discussion, limitations and references.

## Data source and licence

Olist (2018). *Brazilian E-Commerce Public Dataset by Olist*. Kaggle. <https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce>. The data is anonymised and published by Olist under the licence stated on the Kaggle page (CC BY-NC-SA 4.0 at the time of writing). It is not redistributed in this repository.
