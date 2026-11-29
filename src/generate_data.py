"""
Generates demo records in the SAME format your real data should use:
one row per student x subject x semester, 25-26 credits per semester,
marks = attendance (computed) + IA (20) + mid-term (20) + end-term (50).

Run from the project folder:  python -m src.generate_data
"""
import os
import numpy as np
import pandas as pd

from config import (
    END_MAX, IA_MAX, MID_MAX, RANDOM_STATE, SEMESTERS_PER_YEAR, YEARS,
)

DEFAULT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "student_records.csv")


def _split_theory_credits(total: int, rng) -> list[int]:
    """Split a credit total into theory subjects of 3 or 4 credits (5 is not expressible, so we avoid it)."""
    parts, r = [], total
    while r > 0:
        options = [c for c in (4, 3) if c <= r and (r - c == 0 or (r - c >= 3 and r - c != 5))]
        c = int(rng.choice(options))
        parts.append(c)
        r -= c
    return parts


def generate(path: str = DEFAULT_PATH, n_students: int = 150, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    max_sem = YEARS * SEMESTERS_PER_YEAR
    rows = []

    for sid in range(1, n_students + 1):
        ability = rng.normal()
        study_base = float(np.clip(14 + 3 * ability + rng.normal(0, 3), 4, 35))
        completed = int(rng.integers(2, max_sem + 1))

        for sem_idx in range(1, completed + 1):
            year = (sem_idx - 1) // SEMESTERS_PER_YEAR + 1
            semester = (sem_idx - 1) % SEMESTERS_PER_YEAR + 1
            study = float(np.clip(study_base + rng.normal(0, 2), 3, 40))

            # Total credits 25 or 26: labs (1 credit each) + theory subjects (3-4 credits each)
            total = int(rng.choice([25, 26]))
            n_labs = int(rng.integers(1, 4))
            theory = _split_theory_credits(total - n_labs, rng)
            subjects = [(c, False) for c in theory] + [(1, True) for _ in range(n_labs)]

            for j, (credits, is_lab) in enumerate(subjects):
                att = float(np.clip(rng.normal(80 + 8 * ability, 9), 40, 100))
                ia = float(np.clip(rng.normal(12.5 + 1.2 * ability + (att - 80) / 25, 2.5), 0, IA_MAX))
                mid = float(np.clip(rng.normal(12 + 2.0 * ability + (att - 80) / 25, 3), 0, MID_MAX))
                end = float(np.clip(rng.normal(28 + 6 * ability + (att - 80) / 10 + (study - 14) / 3, 8), 0, END_MAX))
                rows.append({
                    "student_id": f"S{sid:03d}",
                    "year": year,
                    "semester": semester,
                    "subject_code": f"SEM{sem_idx}-{'LAB' if is_lab else 'TH'}{j + 1}",
                    "subject_name": f"Subject {sem_idx}.{j + 1}",
                    "component": "Lab" if is_lab else "Theory",
                    "credits": credits,
                    "attendance_pct": round(att, 1),
                    "ia_marks": round(ia),
                    "mid_marks": round(mid),
                    "end_marks": round(end),
                    "study_hours_week": round(study, 1),
                })

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    return df


if __name__ == "__main__":
    out = generate()
    load = out.groupby(["student_id", "year", "semester"])["credits"].sum()
    print(f"Wrote {len(out)} subject records for {out['student_id'].nunique()} students to {DEFAULT_PATH}")
    print(f"Credits per semester: min {load.min()}, max {load.max()}")
