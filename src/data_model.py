"""
Data model for the 100-mark, credit-based SGPA / CGPA system.

Input  : one row per student x subject x semester (long format CSV)
Output : semester table with SGPA, CGPA, band and early-warning features
"""
import numpy as np
import pandas as pd

from config import (
    ATT_MARKS_MAX, ATT_MARKS_TABLE, ATTENDANCE_MIN, BAND_EDGES, BANDS, CREDIT_CHOICES,
    END_MAX, GRADE_TABLE, IA_MAX, MID_MAX, MIN_END_TERM, PASS_TOTAL, REQUIRED_COLUMNS,
    SEMESTERS_PER_YEAR, SEMESTER_CREDITS,
)

FEATURES_BASE = ["attendance_pct", "ia_pct", "mid_pct", "study_hours_week", "subjects_below_attendance"]
FEATURES_PREV = ["prev_sgpa", "has_prev", "prev_backlogs"]


# ------------------------------------------------------------------ validation
def validate_records(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")

    df = df.copy()
    notes = []
    df["component"] = df["component"].astype(str).str.strip().str.title()
    numeric = ["credits", "attendance_pct", "ia_marks", "mid_marks", "end_marks",
               "study_hours_week", "year", "semester"]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    n_missing = int(df[["credits", "attendance_pct", "ia_marks", "mid_marks", "end_marks"]].isna().sum().sum())
    if n_missing:
        notes.append(f"{n_missing} missing marks/credit values were filled with column medians.")
        for col in ["attendance_pct", "ia_marks", "mid_marks", "end_marks", "study_hours_week", "credits"]:
            df[col] = df[col].fillna(df[col].median())

    bad_credit = ~df["credits"].isin(CREDIT_CHOICES)
    if bad_credit.any():
        notes.append(f"{int(bad_credit.sum())} rows have credits outside {list(CREDIT_CHOICES)} (kept as given).")

    df["ia_marks"] = df["ia_marks"].clip(0, IA_MAX)
    df["mid_marks"] = df["mid_marks"].clip(0, MID_MAX)
    df["end_marks"] = df["end_marks"].clip(0, END_MAX)
    df["attendance_pct"] = df["attendance_pct"].clip(0, 100)
    df["year"] = df["year"].astype(int)
    df["semester"] = df["semester"].astype(int)

    if not df["semester"].isin(range(1, SEMESTERS_PER_YEAR + 1)).all():
        raise ValueError(f"'semester' must be 1 or {SEMESTERS_PER_YEAR} (semester within the academic year).")

    key = ["student_id", "year", "semester", "subject_code"]
    dup = int(df.duplicated(subset=key).sum())
    if dup:
        notes.append(f"{dup} duplicate subject rows were removed.")
        df = df.drop_duplicates(subset=key)

    # Warn if a semester's total credits is outside the usual 25-26
    load = df.groupby(["student_id", "year", "semester"])["credits"].sum()
    off = int((~load.between(*SEMESTER_CREDITS)).sum())
    if off:
        notes.append(f"{off} student-semesters have total credits outside {SEMESTER_CREDITS[0]}–{SEMESTER_CREDITS[1]}.")

    return df.reset_index(drop=True), notes


# ------------------------------------------------------------------ marks & grades
def attendance_marks(attendance: pd.Series) -> pd.Series:
    """Attendance -> attendance marks using ATT_MARKS_TABLE (highest threshold met). Below minimum = 0."""
    table = sorted(ATT_MARKS_TABLE, key=lambda t: -t[0])
    conds = [attendance >= thr for thr, _ in table]
    vals = [mark for _, mark in table]
    return pd.Series(np.select(conds, vals, default=0), index=attendance.index).astype(float)


def grade_letters(total: pd.Series) -> pd.Series:
    conds = [total >= cut for cut, _, _ in GRADE_TABLE]
    vals = [letter for _, letter, _ in GRADE_TABLE]
    return pd.Series(np.select(conds, vals, default="F"), index=total.index)


def grade_points(total: pd.Series) -> pd.Series:
    conds = [total >= cut for cut, _, _ in GRADE_TABLE]
    vals = [gp for _, _, gp in GRADE_TABLE]
    return pd.Series(np.select(conds, vals, default=0), index=total.index)


def band_for(sgpa: pd.Series) -> pd.Series:
    low, high = BAND_EDGES
    return pd.Series(np.select([sgpa < low, sgpa < high], [BANDS[0], BANDS[1]], default=BANDS[2]),
                     index=sgpa.index)


def score_subjects(df: pd.DataFrame) -> pd.DataFrame:
    """Compute attendance marks, total out of 100, grade, grade point, and eligibility per subject."""
    d = df.copy()
    d["att_marks"] = attendance_marks(d["attendance_pct"])
    d["eligible"] = (d["attendance_pct"] >= ATTENDANCE_MIN).astype(int)
    d["total"] = d["att_marks"] + d["ia_marks"] + d["mid_marks"] + d["end_marks"]

    passed = (d["total"] >= PASS_TOTAL) & (d["eligible"] == 1) & (d["end_marks"] >= MIN_END_TERM)
    d["grade"] = grade_letters(d["total"]).where(passed, "F")
    d["grade_point"] = grade_points(d["total"]).where(passed, 0)
    d["credit_points"] = d["credits"] * d["grade_point"]
    d["backlog"] = (~passed).astype(int)
    d["below_attendance"] = 1 - d["eligible"]
    d["ia_pct"] = d["ia_marks"] / IA_MAX * 100
    d["mid_pct"] = d["mid_marks"] / MID_MAX * 100
    d["att_x_credit"] = d["attendance_pct"] * d["credits"]
    d["ia_x_credit"] = d["ia_pct"] * d["credits"]
    d["mid_x_credit"] = d["mid_pct"] * d["credits"]
    d["semester_index"] = (d["year"] - 1) * SEMESTERS_PER_YEAR + d["semester"]
    return d


# ------------------------------------------------------------------ SGPA / CGPA
def semester_table(records: pd.DataFrame) -> pd.DataFrame:
    d = score_subjects(records)
    g = d.groupby(["student_id", "semester_index", "year", "semester"], as_index=False).agg(
        total_credits=("credits", "sum"),
        total_credit_points=("credit_points", "sum"),
        att_x_credit=("att_x_credit", "sum"),
        ia_x_credit=("ia_x_credit", "sum"),
        mid_x_credit=("mid_x_credit", "sum"),
        study_hours_week=("study_hours_week", "mean"),
        backlogs=("backlog", "sum"),
        subjects_below_attendance=("below_attendance", "sum"),
        n_subjects=("subject_code", "count"),
    )
    g["sgpa"] = (g["total_credit_points"] / g["total_credits"]).round(2)
    g["attendance_pct"] = g["att_x_credit"] / g["total_credits"]
    g["ia_pct"] = g["ia_x_credit"] / g["total_credits"]
    g["mid_pct"] = g["mid_x_credit"] / g["total_credits"]
    g["band"] = band_for(g["sgpa"])
    g = g.sort_values(["student_id", "semester_index"]).reset_index(drop=True)

    grp = g.groupby("student_id")
    g["cgpa"] = (grp["total_credit_points"].cumsum() / grp["total_credits"].cumsum()).round(2)

    g["prev_sgpa"] = grp["sgpa"].shift(1)
    g["prev_backlogs"] = grp["backlogs"].shift(1)
    g["has_prev"] = g["prev_sgpa"].notna().astype(int)
    g["prev_sgpa"] = g["prev_sgpa"].fillna(g["prev_sgpa"].median())
    g["prev_backlogs"] = g["prev_backlogs"].fillna(0)
    return g


def student_profile(semesters: pd.DataFrame) -> pd.DataFrame:
    p = semesters.groupby("student_id").agg(
        attendance_pct=("attendance_pct", "mean"),
        ia_pct=("ia_pct", "mean"),
        mid_pct=("mid_pct", "mean"),
        study_hours_week=("study_hours_week", "mean"),
        backlog_total=("backlogs", "sum"),
        n_subjects=("n_subjects", "sum"),
        avg_sgpa=("sgpa", "mean"),
    )
    p["backlog_rate"] = p["backlog_total"] / p["n_subjects"]
    return p.drop(columns=["backlog_total", "n_subjects"])


def feature_list(use_prev: bool) -> list[str]:
    return FEATURES_BASE + (FEATURES_PREV if use_prev else [])


# ------------------------------------------------------------------ calculator helpers
def calculate_semester(subjects: pd.DataFrame) -> dict:
    """
    Calculator. Columns: subject, credits, attendance_pct, ia_marks, mid_marks, end_marks.
    end_marks may be blank: the semester is still running, so show what end-term marks are needed to pass.
    """
    d = subjects.dropna(subset=["credits"]).copy()
    d = d[d["credits"] > 0]
    if d.empty:
        return {"sgpa": None, "table": d, "credits": 0.0}

    for c in ["attendance_pct", "ia_marks", "mid_marks"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
    d["end_marks"] = pd.to_numeric(d["end_marks"], errors="coerce")
    d["ia_marks"] = d["ia_marks"].clip(0, IA_MAX)
    d["mid_marks"] = d["mid_marks"].clip(0, MID_MAX)
    d["end_marks"] = d["end_marks"].clip(0, END_MAX)
    d["attendance_pct"] = d["attendance_pct"].clip(0, 100)

    d["att_marks"] = attendance_marks(d["attendance_pct"])
    d["marks_so_far"] = d["att_marks"] + d["ia_marks"] + d["mid_marks"]
    d["needed_end_to_pass"] = (PASS_TOTAL - d["marks_so_far"]).clip(lower=0).clip(upper=END_MAX)
    d["eligible"] = d["attendance_pct"] >= ATTENDANCE_MIN

    finished = d["end_marks"].notna()
    d["total"] = np.where(finished, d["marks_so_far"] + d["end_marks"].fillna(0), np.nan)
    passed = finished & (d["total"] >= PASS_TOTAL) & d["eligible"] & (d["end_marks"].fillna(0) >= MIN_END_TERM)
    d["grade"] = np.where(~finished, "pending", np.where(passed, grade_letters(pd.Series(d["total"].fillna(0))).values, "F"))
    d["grade_point"] = np.where(finished, np.where(passed, grade_points(pd.Series(d["total"].fillna(0))).values, 0), np.nan)

    if not finished.all():
        # Calculate SGPA only over subjects that have end-term marks
        done = d[finished]
        if done.empty:
            return {"sgpa": None, "table": d, "credits": float(d["credits"].sum()), "partial": True}
        sgpa = (done["credits"] * done["grade_point"]).sum() / done["credits"].sum()
        return {"sgpa": round(float(sgpa), 2), "table": d, "credits": float(done["credits"].sum()), "partial": True}

    sgpa = (d["credits"] * d["grade_point"]).sum() / d["credits"].sum()
    return {"sgpa": round(float(sgpa), 2), "table": d, "credits": float(d["credits"].sum()), "partial": False}


def calculate_cgpa(semesters: pd.DataFrame) -> float | None:
    """CGPA = sum(credits x SGPA) / sum(credits) over all semesters."""
    s = semesters.dropna(subset=["sgpa", "credits"])
    s = s[s["credits"] > 0]
    if s.empty:
        return None
    return round(float((s["sgpa"] * s["credits"]).sum() / s["credits"].sum()), 2)


def eda_summary(records: pd.DataFrame, semesters: pd.DataFrame) -> dict:
    subj = score_subjects(records)
    feats = feature_list(True)
    return {
        "students": int(records["student_id"].nunique()),
        "semesters": int(len(semesters)),
        "subject_rows": int(len(records)),
        "pass_rate": float(1 - subj["backlog"].mean()),
        "eligible_rate": float(subj["eligible"].mean()),
        "band_counts": semesters["band"].value_counts().reindex(BANDS).fillna(0).astype(int),
        "grade_counts": subj["grade"].value_counts(),
        "sgpa_describe": semesters["sgpa"].describe().round(2),
        "corr_with_sgpa": semesters[feats + ["sgpa"]].corr()["sgpa"].drop("sgpa")
                          .sort_values(key=abs, ascending=False).round(3),
        "corr_matrix": semesters[feats + ["sgpa"]].corr().round(2),
    }
