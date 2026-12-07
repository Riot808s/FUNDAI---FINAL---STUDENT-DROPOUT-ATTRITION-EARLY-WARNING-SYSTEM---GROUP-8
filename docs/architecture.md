# System Architecture Overview

## End-to-End Pipeline
1. **Data Ingestion (`src/data_loader.py`):** Validates and loads raw OULAD CSV tables (`studentInfo`, `studentVle`, `studentAssessment`, `assessments`, `studentRegistration`).
2. **Early-Window Feature Engineering (`src/preprocessing.py`):** Filters activity logs to the first 90 days of the term to avoid data leakage, computing clickstream velocity and early assessment performance.
3. **Model Training & Selection (`src/models.py`, `src/train.py`):** Trains Logistic Regression, Random Forest, and Gradient Boosting pipelines with `ColumnTransformer` preprocessing and exports the highest ROC-AUC model (`app/model.joblib`).
4. **Advisor Decision Support Interface (`app/app.py`, `app/interventions.py`):** Serves real-time risk probability predictions and translates risk tiers into human-in-the-loop advising actions.
