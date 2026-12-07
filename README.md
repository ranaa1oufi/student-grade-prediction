# Student Grade Prediction — Will a student get an A?

![1st Place](https://img.shields.io/badge/🥇_1st_Place-AI_Bootcamp-FFD700?style=for-the-badge)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-7048E8?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![F1](https://img.shields.io/badge/F1-0.68-22D3EE?style=for-the-badge)

🥇 **1st Place**  — AI Bootcamp (صناعة الذكاء), part of the Ctrl + A Bootcamps by the Computer Club × Tuwaiq Club, 2026.

A binary classification project that predicts whether a student will earn an **A** in a course from their study habits and previous GPA, so advisors could spot students who need support **before** the final exam.

## Dataset

1,627 students, 11 columns (provided by the bootcamp, `data/t58_grade_a.csv`).

| Column | Meaning |
|---|---|
| `study_hours` | Study hours per week |
| `sleep_hours` | Sleep hours per night |
| `attendance` | Attendance % |
| `phone_hours` | Phone hours per day |
| `group_study` | Studies with a group (0/1) |
| `prev_gpa` | Previous GPA (out of 5) |
| `tutor` | Has a private tutor (0/1) |
| `exercise_days` | Exercise days per week |
| `final_exam` | Final exam score — **removed (leakage)** |
| `grade_a` | 🎯 Target: 1 = A, 0 = not A (31% / 69%) |

## Data cleaning

- Removed **27 duplicate rows** (compared without `id`, since IDs differ in duplicates).
- Filled missing values with the median: `sleep_hours` (90) and `attendance` (98).
- Removed **9 impossible values** in `phone_hours` (−1 and 137 hours per day).

## Data leakage 🕵️

`final_exam` had the strongest correlation with the target (0.77), but its value is only known at the end of the term, and the A grade is calculated from it. Keeping it is cheating, not prediction:

| Logistic Regression | F1 |
|---|---|
| With `final_exam` (leakage) | 0.917 |
| Without it (real result) | **0.680** |

## Exploration

| | |
|---|---|
| ![Study hours](images/study_hours_boxplot.png) | ![Correlation](images/correlation.png) |
| Students with an A study ~13 h/week vs ~9 h. | Previous GPA and study hours matter most after removing `final_exam`; phone hours have a negative effect. |
| ![Attendance](images/attendance.png) | ![Feature importance](images/feature_importance.png) |
| The A rate rises with attendance, from 18% to ~39%. | Random Forest agrees: previous GPA, then study hours. |

## Models

Both models use a scikit-learn `Pipeline` (median imputation + scaling), a stratified 80/20 split, and `class_weight="balanced"` because the classes are imbalanced. Models are compared on **F1**, not accuracy.

| Model | F1 |
|---|---|
| **Logistic Regression** | **0.680** |
| Random Forest | 0.676 |
| Logistic Regression + new feature (`study_vs_phone`) | 0.680 |
| Random Forest + GridSearchCV (5-fold) | 0.673 |

**Best model: Logistic Regression (F1 = 0.68).** It catches 85% of the students who actually got an A (recall), but when it predicts an A it is right 57% of the time (precision), so it leans optimistic. Random Forest reached a higher accuracy (0.781) but a lower F1.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook student_grade_prediction.ipynb
```

The notebook reads `data/t58_grade_a.csv` (or downloads it if missing). Markdown notes in the notebook are in Arabic.
Random Forest scores can vary slightly between scikit-learn versions.

## Project structure

```
├── student_grade_prediction.ipynb
├── data/t58_grade_a.csv
├── images/
├── requirements.txt
└── README.md
```

## Tools

Python · Pandas · scikit-learn · Matplotlib · Seaborn

---

Built by **Rana Aloufi** · [LinkedIn](https://linkedin.com/in/rana-aloufi)
