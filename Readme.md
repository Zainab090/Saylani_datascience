# 🎓 Student Dropout Early Warning System Dashboard

A **Streamlit-based dashboard** to predict and visualize the risk of students dropping out. This tool helps educators identify high-risk students early and take proactive measures.

---

## 🚀 Features

### 1️⃣ Upload CSV (Multiple Students)
- Upload a CSV file with student data.
- Automatically predicts:
  - **Risk Score** (0–1)
  - **Risk Label**: Low 🟢, Medium 🟡, High 🔴
  - **Predicted Dropout** (Yes/No)
- Displays:
  - **Top 20 high-risk students** in a table
  - **Bar chart** of top 20 risk scores
  - **Risk score distribution** histogram

### 2️⃣ Manual Entry (Single Student)
- Input details for one student via a form:
  - Gender, Nationality, Stage, Grade, Section, Topic, Semester, Activities, Absence Days
- Predicts:
  - Risk Score, Risk Label, Predicted Dropout
- Visualizes **Top 5 reasons for risk** using a feature importance bar chart.

### 3️⃣ Model Comparison
- Compare multiple machine learning models with example metrics:
  - Accuracy, Recall, Precision, F1-score
- Interactive **bar chart** to visualize model performance side-by-side.

---

## 📊 Visualizations
- Dropout distribution
- Gender vs dropout
- StageID vs dropout
- Activity metrics (Raised Hands, Visited Resources, Announcements, Discussion)
- Scatter plots for relationships between key features
- Automatically handles missing `dropout` column by using model predictions.

---

## 🛠️ Installation

1. Clone this repository:
```bash
git clone <repo_url>
cd <repo_folder>
