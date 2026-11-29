"""
Run the full pipeline and save results.

  python run_pipeline.py                    # uses data/student_records.csv (generates demo if missing)
  python run_pipeline.py path/to/your.csv   # uses your own records file
"""
import os
import sys
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data_model import eda_summary, semester_table, validate_records
from src.generate_data import DEFAULT_PATH, generate
from src.modeling import run_all

OUT = "outputs"


def load(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        print(f"No file at {path}. Generating a synthetic demo dataset...")
        return generate(path)
    return pd.read_csv(path)


def main(path: str):
    os.makedirs(OUT, exist_ok=True)
    raw, notes = validate_records(load(path))
    for n in notes:
        print("NOTE:", n)

    semesters = semester_table(raw)
    eda = eda_summary(raw, semesters)

    print("\n== Module 1: Data & EDA ==")
    print(f"Students: {eda['students']} | Semesters: {eda['semesters']} | Subject records: {eda['subject_rows']}")
    print(f"Subject pass rate: {eda['pass_rate']:.1%}")
    print(eda["band_counts"].to_string())
    print(eda["sgpa_describe"].to_string())
    eda["corr_with_sgpa"].to_csv(f"{OUT}/corr_with_sgpa.csv")

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(semesters["sgpa"], bins=30, kde=True, ax=ax, color="#4c72b0")
    ax.axvline(6.0, color="red", ls="--", lw=1); ax.axvline(8.0, color="green", ls="--", lw=1)
    ax.set_title("SGPA distribution (red = 6.0, green = 8.0)")
    fig.tight_layout(); fig.savefig(f"{OUT}/sgpa_distribution.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(eda["corr_matrix"], annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation matrix (features + SGPA)")
    fig.tight_layout(); fig.savefig(f"{OUT}/correlation_heatmap.png", dpi=120); plt.close(fig)

    res = run_all(semesters, use_prev=True)

    print("\n== Module 2: Regression (SGPA) ==")
    print(res["regression"].round(3).to_string(index=False))
    res["regression"].to_csv(f"{OUT}/regression_results.csv", index=False)

    print("\n== Modules 3 & 5: Classification (band) + ensembles ==")
    print(res["classification"].round(3).to_string(index=False))
    res["classification"].to_csv(f"{OUT}/classification_results.csv", index=False)
    print(f"\nBest classifier: {res['best_classifier']}")
    print(res["best_confusion"].to_string())
    res["best_confusion"].to_csv(f"{OUT}/best_confusion_matrix.csv")

    fig, ax = plt.subplots(figsize=(7, 5))
    res["feature_importance"].sort_values().plot.barh(ax=ax, color="#55a868")
    ax.set_title("Random Forest feature importance")
    fig.tight_layout(); fig.savefig(f"{OUT}/feature_importance.png", dpi=120); plt.close(fig)

    print("\n== Module 4: Clustering ==")
    clus = res["clustering"]
    print(f"Chosen k = {clus['best_k']} (by silhouette)")
    print(clus["summary"].round(3).to_string(index=False))
    print(clus["profile"].to_string())
    clus["profile"].to_csv(f"{OUT}/cluster_profiles.csv")

    print(f"\nAll results saved to ./{OUT}/")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATH)
