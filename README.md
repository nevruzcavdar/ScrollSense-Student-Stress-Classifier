# ScrollSense: Student Stress Classifier

- **Student Name:** Nevruz Çavdar
- **Student Number:** 0515230020
- **Deployed App URL:** [https://scrollsense-studentstressclassifier.streamlit.app](https://scrollsense-studentstressclassifier.streamlit.app/)

## Project Overview

This interactive Streamlit web application walks through a complete, leakage-free data science classification workflow on **digital wellbeing and social media use**. Using student lifestyle, screen time, phone unlock frequency, sleep, and mental health indicators, the app predicts a student's **Stress Level** (`Low`, `Medium`, `High`, or `Very High`) with a Random Forest Classifier.

## Dataset

- **Name:** Student Social Media and Mental Health Impact
- **Source:** [Hardik-Rawat / End-to-End-Machine-Learning-Pipeline-for-Behavioral-Health (GitHub)](https://github.com/Hardik-Rawat/End-to-End-Machine-Learning-Pipeline-for-Behavioral-Health)
- **Local File:** `data/social_media_wellbeing.csv` (5,000 rows, 13 columns)
- **Target Variable:** `Stress_Level` (`Low`, `Medium`, `High`, `Very High`)
- **Predictive Variables (12):**
  - **Numeric (7):** `Age`, `Avg_Daily_Usage_Hours`, `Daily_Unlocks`, `Study_Hours`, `Physical_Activity_Hours`, `Sleep_Hours_Per_Night`, `Mental_Health_Score`
  - **Categorical (5):** `Gender`, `Country`, `Academic_Level`, `Most_Used_Platform`, `Purpose_Of_Use`

## How to Run Locally

1. Clone this repository and navigate into the project folder:
   ```bash
   cd "streamlit project"
   ```
2. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```

## References

- Dataset: Hardik-Rawat, *End-to-End Machine Learning Pipeline for Behavioral Health*, GitHub: https://github.com/Hardik-Rawat/End-to-End-Machine-Learning-Pipeline-for-Behavioral-Health
- Streamlit Documentation: https://docs.streamlit.io
- scikit-learn Pipeline & RandomForestClassifier Documentation: https://scikit-learn.org/stable/

## AI Use Statement

In accordance with Section 6 (Academic Integrity):
- **Tool used:** Antigravity (Google Deepmind AI coding assistant)
- **Purpose:** Used to scaffold the Streamlit multi-tab structure, build the leakage-free scikit-learn `Pipeline` (`ColumnTransformer`, `OneHotEncoder`, `RandomForestClassifier`), and format visualizations and documentation.
- **Verification:** All generated code, preprocessing steps, train/test split logic, and model metrics were reviewed and executed locally via `streamlit run app.py` to confirm accuracy and error-free behavior.
