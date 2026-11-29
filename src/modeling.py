"""
Modules 2–5 on the SGPA / band targets.
  2. Regression     : predict SGPA (0–10) — Linear, Polynomial (Ridge), RF, GB
  3. Classification : predict band — KNN, SVM, Decision Tree, Naive Bayes
  4. Clustering     : student behaviour profiles — K-Means, Agglomerative
  5. Evaluation & ensembles : accuracy, macro-F1, ROC-AUC, group CV; RF, GB
Splits are grouped by student so the same student never appears in train and test.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.ensemble import (
    GradientBoostingClassifier, GradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    accuracy_score, adjusted_rand_score, confusion_matrix, f1_score,
    mean_absolute_error, mean_squared_error, r2_score, roc_auc_score, silhouette_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import BANDS, RANDOM_STATE
from src.data_model import feature_list, student_profile

TEST_SIZE = 0.2


def split(semesters: pd.DataFrame, use_prev: bool):
    feats = feature_list(use_prev)
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    tr, te = next(gss.split(semesters, groups=semesters["student_id"]))
    d_tr, d_te = semesters.iloc[tr], semesters.iloc[te]
    return (
        d_tr[feats], d_te[feats], d_tr["sgpa"], d_te["sgpa"],
        d_tr["band"], d_te["band"], d_tr["student_id"],
    )


# ------------------------------------------------------------ Module 2: regression
def regression_models():
    return {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Polynomial Regression (deg=2, Ridge)": make_pipeline(
            StandardScaler(), PolynomialFeatures(degree=2, include_bias=False),
            StandardScaler(), Ridge(alpha=10.0),
        ),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }


def run_regression(X_tr, X_te, y_tr, y_te, groups):
    rows, preds = [], {}
    cv = GroupKFold(n_splits=5)
    for name, model in regression_models().items():
        model.fit(X_tr, y_tr)
        p = np.clip(model.predict(X_te), 0, 10)
        preds[name] = p
        rows.append({
            "Model": name,
            "MAE (SGPA pts)": mean_absolute_error(y_te, p),
            "RMSE": np.sqrt(mean_squared_error(y_te, p)),
            "R²": r2_score(y_te, p),
            "CV R² (5-fold)": cross_val_score(model, X_tr, y_tr, cv=cv, groups=groups, scoring="r2").mean(),
        })
    return pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True), preds


# ------------------------------------------------------------ Module 3 & 5: classification
def classification_models():
    return {
        "KNN (k=7)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(probability=True, random_state=RANDOM_STATE)),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
        "Naive Bayes": make_pipeline(StandardScaler(), GaussianNB()),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def run_classification(X_tr, X_te, y_tr, y_te, groups):
    le = LabelEncoder().fit(BANDS)
    y_tr_e, y_te_e = le.transform(y_tr), le.transform(y_te)
    cv = GroupKFold(n_splits=5)
    rows, preds, probas, models = [], {}, {}, {}
    for name, model in classification_models().items():
        model.fit(X_tr, y_tr_e)
        p = model.predict(X_te)
        pr = model.predict_proba(X_te)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_te_e, p),
            "Macro F1": f1_score(y_te_e, p, average="macro"),
            "ROC-AUC (OvR)": roc_auc_score(y_te_e, pr, multi_class="ovr", average="macro"),
            "CV Macro F1 (5-fold)": cross_val_score(model, X_tr, y_tr_e, cv=cv, groups=groups,
                                                    scoring="f1_macro").mean(),
        })
        preds[name] = le.inverse_transform(p)
        probas[name] = pr
        models[name] = model
    table = pd.DataFrame(rows).sort_values("Macro F1", ascending=False).reset_index(drop=True)
    return table, preds, probas, models


def confusion_table(y_true, y_pred) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=BANDS)
    return pd.DataFrame(cm, index=[f"True {b}" for b in BANDS], columns=[f"Pred {b}" for b in BANDS])


# ------------------------------------------------------------ Module 4: clustering
def run_clustering(semesters: pd.DataFrame, k_range=range(2, 8)):
    """Cluster students on behaviour (attendance, IA, study hours, backlog rate). No grades used to form clusters."""
    prof = student_profile(semesters)
    cols = ["attendance_pct", "ia_pct", "mid_pct", "study_hours_week", "backlog_rate"]
    Z = StandardScaler().fit_transform(prof[cols])

    sil = {}
    for k in k_range:
        lab = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit_predict(Z)
        sil[k] = silhouette_score(Z, lab)
    best_k = max(sil, key=sil.get)

    km = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE).fit(Z)
    ag = AgglomerativeClustering(n_clusters=best_k, linkage="ward").fit(Z)

    # Validation only: how well do behaviour clusters line up with the students' average-SGPA band?
    avg_band = pd.cut(prof["avg_sgpa"], [-np.inf, 6.0, 8.0, np.inf], labels=BANDS).astype(str)
    summary = pd.DataFrame({
        "Algorithm": ["K-Means", "Agglomerative (Ward)"],
        "k": [best_k, best_k],
        "Silhouette": [silhouette_score(Z, km.labels_), silhouette_score(Z, ag.labels_)],
        "ARI vs avg-SGPA band": [adjusted_rand_score(avg_band, km.labels_),
                                 adjusted_rand_score(avg_band, ag.labels_)],
    })
    profile = prof.assign(Cluster=km.labels_).groupby("Cluster").agg(
        Students=("avg_sgpa", "size"),
        **{c: (c, "mean") for c in cols},
        **{"Avg SGPA": ("avg_sgpa", "mean")},
    ).round(2)
    return {
        "best_k": best_k,
        "silhouette_curve": pd.DataFrame({"k": list(sil), "Silhouette": list(sil.values())}),
        "summary": summary,
        "profile": profile,
        "student_clusters": pd.Series(km.labels_, index=prof.index, name="Cluster"),
    }


# ------------------------------------------------------------ full pipeline
def run_all(semesters: pd.DataFrame, use_prev: bool = True):
    X_tr, X_te, yr_tr, yr_te, yc_tr, yc_te, groups = split(semesters, use_prev)
    reg_table, reg_preds = run_regression(X_tr, X_te, yr_tr, yr_te, groups)
    cls_table, cls_preds, cls_probas, cls_models = run_classification(X_tr, X_te, yc_tr, yc_te, groups)
    clus = run_clustering(semesters)

    best_cls = cls_table.iloc[0]["Model"]
    rf = cls_models["Random Forest"]
    importance = (pd.Series(rf.feature_importances_, index=X_tr.columns)
                  .sort_values(ascending=False).round(4))
    return {
        "features": list(X_tr.columns),
        "n_train": len(X_tr), "n_test": len(X_te),
        "regression": reg_table, "reg_preds": reg_preds, "y_reg_test": yr_te.values,
        "classification": cls_table, "cls_preds": cls_preds, "cls_probas": cls_probas,
        "y_cls_test": yc_te.values, "best_classifier": best_cls,
        "best_confusion": confusion_table(yc_te.values, cls_preds[best_cls]),
        "feature_importance": importance,
        "clustering": clus,
    }


def predict_sgpa(inputs: dict, semesters: pd.DataFrame, use_prev: bool = True) -> dict:
    """
    Train on all historical semesters and predict SGPA + band for one student's
    current semester, using only mid-semester information.
    inputs keys: attendance_pct, ia_pct, study_hours_week, subjects_below_attendance,
                 prev_sgpa, has_prev, prev_backlogs
    """
    feats = feature_list(use_prev)
    X = semesters[feats]
    reg = make_pipeline(StandardScaler(), LinearRegression()).fit(X, semesters["sgpa"])
    rf_reg = RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1).fit(X, semesters["sgpa"])
    le = LabelEncoder().fit(BANDS)
    clf = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1).fit(
        X, le.transform(semesters["band"]))

    x_new = pd.DataFrame([{f: inputs[f] for f in feats}])
    sgpa_lr = float(np.clip(reg.predict(x_new)[0], 0, 10))
    sgpa_rf = float(np.clip(rf_reg.predict(x_new)[0], 0, 10))
    proba = clf.predict_proba(x_new)[0]
    band = str(le.inverse_transform([int(np.argmax(proba))])[0])
    return {
        "sgpa": round((sgpa_lr + sgpa_rf) / 2, 2),
        "sgpa_linear": round(sgpa_lr, 2),
        "sgpa_forest": round(sgpa_rf, 2),
        "band": band,
        "band_probabilities": {str(c): float(p) for c, p in zip(le.classes_, proba)},
    }
