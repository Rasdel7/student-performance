"""
Grading rules for the university. Edit these values to match your regulations.

Each subject is out of 100 marks:
    Attendance marks (10, computed from attendance %)
  + Internal assessment (20, given by the teacher)
  + Mid-term (20)
  + End-term (50)
"""

RANDOM_STATE = 42

ATT_MARKS_MAX = 10
IA_MAX = 20
MID_MAX = 20
END_MAX = 50
assert ATT_MARKS_MAX + IA_MAX + MID_MAX + END_MAX == 100

ATT_MARKS_TABLE = [(100, 10), (90, 8), (80, 7), (65, 5)]
ATTENDANCE_MIN = 65

PASS_TOTAL = 40         
MIN_END_TERM = 0         

GRADE_TABLE = [
    (90, "O", 10),
    (80, "A+", 9),
    (70, "A", 8),
    (60, "B+", 7),
    (55, "B", 6),
    (50, "C", 5),
    (40, "P", 4),
]              
BANDS = ["At Risk", "Satisfactory", "Distinction"]
BAND_EDGES = [6.0, 8.0]  
YEARS = 4
SEMESTERS_PER_YEAR = 2
CREDIT_CHOICES = (1, 2, 3, 4)  
SEMESTER_CREDITS = (25, 26)     

REQUIRED_COLUMNS = [
    "student_id", "year", "semester", "subject_code", "subject_name",
    "component", "credits", "attendance_pct", "ia_marks", "mid_marks",
    "end_marks", "study_hours_week",
]
