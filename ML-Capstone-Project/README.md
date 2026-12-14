# Egyptian Used-Car Price Analysis — ML Capstone

## Project overview
This project analyzes historical used-car listings from the supplied Hatla2ee dataset through three machine-learning tasks: **Regression** (predict listing price in EGP), **Binary Classification** (above vs. at/below the training-set median), and **K-Means Clustering** (exploratory groups based on year, mileage, and price). These historical asking prices are not live market valuations.

## Repository structure
```text
ML-Capstone-Project/
├── data/       # raw and cleaned datasets
├── notebooks/  # Jupyter Notebook and Python script
├── results/    # metric CSVs, cluster summaries, and figures
├── README.md
└── project_report.pdf
```

## Main results
- Best regression model by RMSE: **Random Forest Regressor** (RMSE 470,389 EGP; R² 0.6862).
- Best classification model by F1: **Logistic Regression** (F1 0.8962; accuracy 0.8947).
- Highest tested Silhouette Score: **K=3**, score **0.3970**.

## How to run
### Google Colab
1. Upload `data/hatla2ee_scraped_data.csv` to the runtime in a `data/` folder, or update `DATA_PATH` in the notebook.
2. Open `notebooks/01_Car_Price_Analysis.ipynb` in Colab.
3. Choose **Runtime → Run all**.

### Local
Install Python 3.10+ and dependencies: `pip install pandas numpy scikit-learn matplotlib jupyter`. Run the notebook, or run `python notebooks/01_Car_Price_Analysis.py` from the repository root.

## Reproducibility and limitations
The notebook uses random state 42 and fits supervised preprocessing on training data. Asking prices are not verified transaction prices; the classification threshold is relative to the training median; K-Means clusters are exploratory.

## Google Colab link (required)
**[Open the Google Colab notebook](https://colab.research.google.com/drive/1qragnEK-bE6YwFYrgN8TJAl3ZB9uc6jP?usp=sharing)**

Make sure sharing is set to “Anyone with the link — Viewer” if allowed by your course.

## Report
See `project_report.pdf`.
