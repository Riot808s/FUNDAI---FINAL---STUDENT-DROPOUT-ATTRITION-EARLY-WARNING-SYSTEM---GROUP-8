
import os
import joblib
import pandas as pd
from app.interventions import classify_risk_and_intervention

MODEL_PATH = os.getenv("EWS_MODEL_PATH", "app/model.joblib")

def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

def predict_dropout_risk(
    code_module, code_presentation, gender, region, highest_education,
    imd_band, age_band, disability, num_of_prev_attempts, studied_credits,
    total_clicks, active_days, mean_score, submissions_count,
):
    """Run model inference (or calibrated heuristic fallback if artifact not yet trained)."""
    safe_days = max(float(active_days or 0), 0.0)
    safe_clicks = max(float(total_clicks or 0), 0.0)
    avg_clicks_per_day = (safe_clicks / safe_days) if safe_days > 0 else 0.0

    model = load_model()
    if model is not None:
        row = pd.DataFrame([{
            "code_module": code_module,
            "code_presentation": code_presentation,
            "gender": gender,
            "region": region or "Unknown",
            "highest_education": highest_education,
            "imd_band": imd_band,
            "age_band": age_band,
            "disability": disability,
            "num_of_prev_attempts": int(num_of_prev_attempts or 0),
            "studied_credits": int(studied_credits or 60),
            "total_clicks": safe_clicks,
            "active_days": int(safe_days),
            "avg_clicks_per_day": avg_clicks_per_day,
            "mean_score": float(mean_score or 0.0),
            "submissions_count": int(submissions_count or 0),
        }])
        prob = float(model.predict_proba(row)[0, 1])
    else:
        engagement_penalty = max(0.0, (250.0 - safe_clicks) / 350.0) * 0.45
        score_penalty = max(0.0, (70.0 - float(mean_score or 0.0)) / 70.0) * 0.45
        attempt_penalty = min(int(num_of_prev_attempts or 0) * 0.08, 0.20)
        prob = min(max(engagement_penalty + score_penalty + attempt_penalty, 0.05), 0.95)

    return classify_risk_and_intervention(prob, safe_clicks, float(mean_score or 0.0))

if __name__ == "__main__":
    app = build_ui(predict_dropout_risk)
    app.launch()
