# SGPA / CGPA Performance Predictor

Machine learning app for a credit-based university system.
Each subject is out of 100 marks: Attendance (10) + IA (20) + Mid-term (20) + End-term (50).
Credits = weekly teaching hours; a semester carries about 25–26 credits.

## Rules (all editable in `config.py`)
- Attendance marks: 100% → 10, 90% → 8, 80% → 7, 65% → 5. Below 65% = not eligible.
- Pass: total ≥ 40. Grade points: O=10, A+=9, A=8, B+=7, B=6, C=5, P=4, F=0.
- SGPA = Σ(credits × grade point) ÷ Σ credits. CGPA = same over all completed semesters.
- Bands on SGPA: At Risk (<6.0), Satisfactory (6.0–7.99), Distinction (≥8.0).

## Data format
One row per student × subject × semester. Required columns:
student_id, year, semester (1 or 2), subject_code, subject_name, component (Theory/Lab),
credits, attendance_pct, ia_marks (0–20), mid_marks (0–20), end_marks (0–50), study_hours_week.
A template is downloadable from the app sidebar.

## Run
```bash
pip install -r requirements.txt
python run_pipeline.py          # train and save results to outputs/
streamlit run app.py            # open the app
```
Demo data: `python -m src.generate_data` (synthetic, same format).

## Modules
1. Preprocessing & EDA: validation, attendance marks, grades, SGPA/CGPA, correlations.
2. Regression: Linear, Polynomial (Ridge), Random Forest, Gradient Boosting, predicting SGPA.
3. Classification: KNN, SVM, Decision Tree, Naive Bayes, predicting band.
4. Clustering: K-Means and Agglomerative on behaviour profiles.
5. Evaluation & ensembles: accuracy, macro-F1, ROC-AUC, group CV, Random Forest, Gradient Boosting.

## Design notes
- No leakage: predictions use only mid-semester information (attendance, IA, mid-term, study hours, previous semester). End-term marks are never features.
- Splits and cross-validation are grouped by student.
