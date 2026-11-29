"""
SGPA / CGPA Performance Predictor — 100-mark subjects (Attendance 10 + IA 20 + Mid 20 + End 50)
Run with:  streamlit run app.py
"""
import warnings
warnings.filterwarnings("ignore")

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from config import (
    ATT_MARKS_TABLE, ATTENDANCE_MIN, BAND_EDGES, BANDS, END_MAX, GRADE_TABLE,
    IA_MAX, MID_MAX, PASS_TOTAL, SEMESTER_CREDITS,
)
from src.data_model import (
    calculate_cgpa, calculate_semester, eda_summary, semester_table, validate_records,
)
from src.generate_data import DEFAULT_PATH, generate
from src.modeling import confusion_table, predict_sgpa, run_all

st.set_page_config(page_title="SGPA Predictor", page_icon="🎓", layout="wide")


# ------------------------------------------------------------------ cached helpers
@st.cache_data(show_spinner=False)
def load_default() -> pd.DataFrame:
    if not os.path.exists(DEFAULT_PATH):
        return generate(DEFAULT_PATH)
    return pd.read_csv(DEFAULT_PATH)


@st.cache_data(show_spinner="Building semester table…")
def build_semesters(raw: pd.DataFrame) -> pd.DataFrame:
    return semester_table(raw)


@st.cache_data(show_spinner="Training all models…")
def train(semesters: pd.DataFrame, use_prev: bool):
    return run_all(semesters, use_prev=use_prev)


def template_csv() -> bytes:
    sample = pd.DataFrame([
        {"student_id": "R2024001", "year": 1, "semester": 1, "subject_code": "MA101", "subject_name": "Engineering Mathematics I",
         "component": "Theory", "credits": 4, "attendance_pct": 92, "ia_marks": 16, "mid_marks": 15, "end_marks": 38, "study_hours_week": 14},
        {"student_id": "R2024001", "year": 1, "semester": 1, "subject_code": "PH101L", "subject_name": "Physics Lab",
         "component": "Lab", "credits": 1, "attendance_pct": 88, "ia_marks": 18, "mid_marks": 17, "end_marks": 42, "study_hours_week": 14},
        {"student_id": "R2024001", "year": 1, "semester": 1, "subject_code": "CS101", "subject_name": "Programming in C",
         "component": "Theory", "credits": 3, "attendance_pct": 74, "ia_marks": 13, "mid_marks": 11, "end_marks": 30, "study_hours_week": 14},
    ])
    return sample.to_csv(index=False).encode()


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Upload your records CSV", type="csv",
                                help="One row per student × subject × semester.")
    st.download_button("Download CSV template", template_csv(), "records_template.csv", "text/csv")

    st.markdown("---")
    st.header("Model settings")
    use_prev = st.toggle("Use previous semester results", value=True,
                         help="Adds last semester's SGPA and backlogs as predictors.")

    st.markdown("---")
    st.markdown("**Grading rules (edit `config.py`)**")
    st.caption(f"Subject = Attendance (10) + IA ({IA_MAX}) + Mid-term ({MID_MAX}) + End-term ({END_MAX}) = 100")
    st.caption("Attendance marks: " + " · ".join(f"≥{t}% → {m}" for t, m in ATT_MARKS_TABLE)
               + f" · below {ATTENDANCE_MIN}% not eligible")
    st.caption(f"Pass: total ≥ {PASS_TOTAL}")
    st.caption(f"Semester load: {SEMESTER_CREDITS[0]}–{SEMESTER_CREDITS[1]} credits")

# ------------------------------------------------------------------ load + validate
if uploaded is not None:
    try:
        raw, notes = validate_records(pd.read_csv(uploaded))
        source_label = f"Your file: {uploaded.name}"
    except ValueError as e:
        st.error(f"Could not read your file: {e}")
        st.stop()
else:
    raw, notes = validate_records(load_default())
    source_label = "Demo data (synthetic, same format as your records). Upload your own CSV in the sidebar."

for n in notes:
    st.sidebar.info(n)

semesters = build_semesters(raw)
res = train(semesters, use_prev)
eda = eda_summary(raw, semesters)

st.title("🎓 SGPA / CGPA Performance Predictor")
st.caption(f"{source_label}  ·  {eda['students']} students · {eda['semesters']} semesters · "
           f"{eda['subject_rows']} subject records")

tabs = st.tabs([
    "1 · Data & EDA",
    "2 · Regression (SGPA)",
    "3 · Classification (band)",
    "4 · Clustering",
    "5 · Model comparison",
    "🔮 Predict mid-semester",
    "🧮 Calculator (SGPA/CGPA)",
])

# ------------------------------------------------------------------ Module 1
with tabs[0]:
    st.subheader("Module 1 · Data preprocessing & EDA")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students", eda["students"])
    c2.metric("Subject pass rate", f"{eda['pass_rate']:.1%}")
    c3.metric("Attendance eligible", f"{eda['eligible_rate']:.1%}")
    c4.metric("Mean SGPA", f"{semesters['sgpa'].mean():.2f}")

    left, right = st.columns(2)
    with left:
        st.markdown("**SGPA distribution** (red = 6.0, green = 8.0)")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        sns.histplot(semesters["sgpa"], bins=30, kde=True, ax=ax, color="#4c72b0")
        ax.axvline(BAND_EDGES[0], color="red", ls="--", lw=1)
        ax.axvline(BAND_EDGES[1], color="green", ls="--", lw=1)
        ax.set_xlabel("SGPA")
        st.pyplot(fig)
    with right:
        st.markdown("**Band counts (student-semesters)**")
        st.bar_chart(eda["band_counts"])
        st.markdown("**Subject grade distribution**")
        st.bar_chart(eda["grade_counts"])

    st.markdown("**Correlation with SGPA**")
    st.dataframe(eda["corr_with_sgpa"].to_frame("Pearson r"))
    with st.expander("Correlation heatmap and data preview"):
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(eda["corr_matrix"], annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax,
                    annot_kws={"size": 7})
        st.pyplot(fig)
        st.dataframe(raw.head(20))

# ------------------------------------------------------------------ Module 2
with tabs[1]:
    st.subheader("Module 2 · Regression: predicting SGPA (0–10)")
    st.caption("Target: semester SGPA. Features are available mid-semester (attendance, IA, mid-term, study hours, previous semester).")
    st.dataframe(res["regression"].style.format({
        "MAE (SGPA pts)": "{:.3f}", "RMSE": "{:.3f}", "R²": "{:.3f}", "CV R² (5-fold)": "{:.3f}",
    }), hide_index=True)
    st.markdown(f"**Best regressor:** {res['regression'].iloc[0]['Model']}")

    pick = st.selectbox("Actual vs predicted for:", list(res["reg_preds"].keys()))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(res["y_reg_test"], res["reg_preds"][pick], alpha=0.6, color="#4c72b0")
    ax.plot([0, 10], [0, 10], "r--", lw=1)
    ax.set_xlabel("Actual SGPA"); ax.set_ylabel("Predicted SGPA"); ax.set_title(pick)
    st.pyplot(fig)

# ------------------------------------------------------------------ Module 3
with tabs[2]:
    st.subheader("Module 3 · Classification: At Risk / Satisfactory / Distinction")
    cls = res["classification"]
    base = ["KNN (k=7)", "SVM (RBF)", "Decision Tree", "Naive Bayes"]
    st.markdown("**The four required algorithms**")
    st.dataframe(cls[cls["Model"].isin(base)].style.format(
        {c: "{:.3f}" for c in cls.columns if c != "Model"}), hide_index=True)

    names = list(res["cls_preds"].keys())
    pick = st.selectbox("Confusion matrix for:", names, index=names.index(res["best_classifier"]))
    st.dataframe(confusion_table(res["y_cls_test"], res["cls_preds"][pick]))
    st.caption("Rows = true band, columns = predicted band.")

# ------------------------------------------------------------------ Module 4
with tabs[3]:
    st.subheader("Module 4 · Clustering: learning-behaviour groups")
    clus = res["clustering"]
    st.write(
        "Students are grouped on **behaviour only**: attendance, IA, mid-term, study hours and backlog rate. "
        f"Grades are not used to form groups. k = **{clus['best_k']}** was chosen by silhouette score."
    )
    st.dataframe(clus["summary"].style.format({c: "{:.3f}" for c in ["Silhouette", "ARI vs avg-SGPA band"]}),
                 hide_index=True)
    left, right = st.columns(2)
    with left:
        st.markdown("**Silhouette vs k**")
        st.line_chart(clus["silhouette_curve"].set_index("k"))
    with right:
        st.markdown("**Cluster profiles**")
        st.dataframe(clus["profile"])

# ------------------------------------------------------------------ Module 5
with tabs[4]:
    st.subheader("Module 5 · Evaluation & ensembles")
    cls = res["classification"]
    st.markdown("**Ensembles (Random Forest, Gradient Boosting)**")
    st.dataframe(cls[cls["Model"].isin(["Random Forest", "Gradient Boosting"])].style.format(
        {c: "{:.3f}" for c in cls.columns if c != "Model"}), hide_index=True)
    st.markdown("**All classifiers ranked by macro-F1**")
    st.dataframe(cls.style.format({c: "{:.3f}" for c in cls.columns if c != "Model"}), hide_index=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    cls.set_index("Model")[["Accuracy", "Macro F1", "ROC-AUC (OvR)"]].plot.bar(ax=ax, rot=30)
    ax.set_ylim(0, 1.05); ax.legend(loc="lower right")
    st.pyplot(fig)

    st.markdown("**Random Forest: top features**")
    st.bar_chart(res["feature_importance"].sort_values())

# ------------------------------------------------------------------ Predictor
with tabs[5]:
    st.subheader("🔮 Predict a student's semester SGPA mid-semester")
    st.write("Enter what is known before end-term exams. The model predicts the final SGPA and band, "
             "so faculty can intervene while there's still time.")
    with st.form("predict"):
        c1, c2 = st.columns(2)
        with c1:
            attendance = st.slider("Average attendance so far (%)", 0.0, 100.0, 82.0, 0.5)
            ia = st.number_input(f"Average IA marks (out of {IA_MAX})", 0.0, float(IA_MAX), 13.0, 0.5)
            mid = st.number_input(f"Average mid-term marks (out of {MID_MAX})", 0.0, float(MID_MAX), 12.0, 0.5)
            study = st.number_input("Self-reported study hours per week", 0.0, 60.0, 14.0, 0.5)
        with c2:
            below = st.number_input(f"Subjects currently below {ATTENDANCE_MIN}% attendance", 0, 15, 0)
            has_prev = st.toggle("Has a previous semester?", value=True)
            prev_sgpa = st.number_input("Previous semester SGPA", 0.0, 10.0, 6.2, 0.01, disabled=not has_prev)
            prev_bl = st.number_input("Backlogs in previous semester", 0, 20, 0, disabled=not has_prev)
        go = st.form_submit_button("Predict", type="primary")

    if go:
        inputs = {
            "attendance_pct": attendance,
            "ia_pct": ia / IA_MAX * 100,
            "mid_pct": mid / MID_MAX * 100,
            "study_hours_week": study,
            "subjects_below_attendance": below,
            "prev_sgpa": prev_sgpa if has_prev else float(semesters["sgpa"].median()),
            "has_prev": int(has_prev),
            "prev_backlogs": prev_bl if has_prev else 0,
        }
        out = predict_sgpa(inputs, semesters, use_prev=use_prev)
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted SGPA", f"{out['sgpa']:.2f} / 10")
        m2.metric("Predicted band", out["band"])
        m3.metric("Attendance eligibility", "Eligible" if attendance >= ATTENDANCE_MIN else f"Below {ATTENDANCE_MIN}%")

        st.bar_chart(pd.Series(out["band_probabilities"]).reindex(BANDS))

        if out["band"] == "At Risk" or out["sgpa"] < BAND_EDGES[0]:
            st.warning("⚠️ At risk. Recommend early intervention: attendance follow-up, tutoring, and review of the weakest subjects.")
        elif out["band"] == "Satisfactory":
            st.info("On track. Monitor attendance and subjects with the lowest IA/mid-term marks.")
        else:
            st.success("Strong performance predicted.")
        st.caption("Decision-support only. Use alongside faculty judgement.")

# ------------------------------------------------------------------ Calculator
with tabs[6]:
    st.subheader("🧮 Calculator: subject marks → SGPA → CGPA")
    st.write(
        "Enter one semester's subjects. **Leave End-term blank** while the semester is still running: "
        "the table then shows the end-term marks needed to pass each subject."
    )

    default = pd.DataFrame([
        {"subject": "Theory 1", "credits": 4, "attendance_pct": 92.0, "ia_marks": 16.0, "mid_marks": 15.0, "end_marks": 38.0},
        {"subject": "Theory 2", "credits": 4, "attendance_pct": 85.0, "ia_marks": 14.0, "mid_marks": 12.0, "end_marks": None},
        {"subject": "Theory 3", "credits": 3, "attendance_pct": 74.0, "ia_marks": 13.0, "mid_marks": 11.0, "end_marks": 30.0},
        {"subject": "Lab 1", "credits": 1, "attendance_pct": 96.0, "ia_marks": 18.0, "mid_marks": 17.0, "end_marks": None},
    ])
    subj_df = st.data_editor(
        default, num_rows="dynamic", key="calc_subjects",
        column_config={
            "credits": st.column_config.NumberColumn("Credits (hrs/wk)", min_value=1, max_value=4, step=1),
            "attendance_pct": st.column_config.NumberColumn("Attendance %", min_value=0, max_value=100, step=0.5),
            "ia_marks": st.column_config.NumberColumn(f"IA (/{IA_MAX})", min_value=0, max_value=IA_MAX, step=0.5),
            "mid_marks": st.column_config.NumberColumn(f"Mid (/{MID_MAX})", min_value=0, max_value=MID_MAX, step=0.5),
            "end_marks": st.column_config.NumberColumn(f"End (/{END_MAX}) blank = pending", min_value=0, max_value=END_MAX, step=0.5),
        },
    )

    result = calculate_semester(subj_df)
    load = result["credits"]
    if load and not (SEMESTER_CREDITS[0] <= load <= SEMESTER_CREDITS[1]):
        st.warning(f"Total credits = {load:g}. The usual load is {SEMESTER_CREDITS[0]}–{SEMESTER_CREDITS[1]}.")
    st.caption(f"Total credits this semester: {load:g}")

    if result["table"] is not None and not result["table"].empty:
        t = result["table"].copy()
        show = t[["subject", "credits", "attendance_pct", "att_marks", "marks_so_far",
                  "needed_end_to_pass", "eligible", "grade"]].rename(columns={
            "att_marks": "Attendance marks", "marks_so_far": "Marks so far (of 50)",
            "needed_end_to_pass": f"End-term needed to pass", "eligible": "Eligible"})
        st.dataframe(show, hide_index=True)

        pending = t[t["grade"] == "pending"]
        if not pending.empty:
            st.info("Pending end-term: " + ", ".join(
                f"{r.subject} needs {r.needed_end_to_pass:g}/{END_MAX}" for r in pending.itertuples()))
        if (~t["eligible"].astype(bool)).any():
            st.warning(f"Below {ATTENDANCE_MIN}% attendance: not eligible for end-term in "
                       + ", ".join(t.loc[~t["eligible"].astype(bool), "subject"]))

    if result["sgpa"] is not None:
        label = "SGPA (completed subjects only)" if result.get("partial") else "SGPA this semester"
        st.metric(label, f"{result['sgpa']:.2f}")
        failed = result["table"][result["table"]["grade"] == "F"]
        if not failed.empty:
            st.warning(f"{len(failed)} subject(s) not cleared (backlog, 0 grade points).")

    st.markdown("---")
    st.markdown("**CGPA: earlier semesters (SGPA and total credits)**")
    prev_df = st.data_editor(
        pd.DataFrame([
            {"semester": "Year 1 Sem 1", "sgpa": 6.9, "credits": 25},
            {"semester": "Year 1 Sem 2", "sgpa": 7.4, "credits": 26},
        ]),
        num_rows="dynamic", key="calc_prev",
        column_config={
            "sgpa": st.column_config.NumberColumn("SGPA", min_value=0, max_value=10, step=0.01),
            "credits": st.column_config.NumberColumn("Credits", min_value=1, step=1),
        },
    )
    if result["sgpa"] is not None and not result.get("partial"):
        this = pd.DataFrame([{"sgpa": result["sgpa"], "credits": result["credits"]}])
        cg = calculate_cgpa(pd.concat([prev_df, this], ignore_index=True))
        st.metric("CGPA including this semester", f"{cg:.2f}" if cg is not None else "—")
    else:
        cg = calculate_cgpa(prev_df)
        if cg is not None:
            st.metric("CGPA so far (completed semesters)", f"{cg:.2f}")
    st.caption("CGPA = Σ(credits × SGPA) ÷ Σ credits across all completed semesters.")

    with st.expander("Grade table in use"):
        st.table(pd.DataFrame(GRADE_TABLE, columns=["Min total", "Grade", "Grade point"]))
