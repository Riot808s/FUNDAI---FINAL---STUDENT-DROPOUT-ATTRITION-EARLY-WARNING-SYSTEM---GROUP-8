import pandas as pd
from src.models import build_gradient_boosting

def test_pipeline_fit_and_predict_proba():
    """Verify pipeline fits on synthetic OULAD schema and outputs valid probabilities."""
    sample_X = pd.DataFrame([
        {
            "code_module": "AAA",
            "code_presentation": "2013J",
            "gender": "M",
            "region": "East Anglian Region",
            "highest_education": "HE Qualification",
            "imd_band": "50-60%",
            "age_band": "0-35",
            "disability": "N",
            "num_of_prev_attempts": 0,
            "studied_credits": 60,
            "total_clicks": 420,
            "active_days": 28,
            "avg_clicks_per_day": 15.0,
            "mean_score": 78.5,
            "submissions_count": 3,
        },
        {
            "code_module": "BBB",
            "code_presentation": "2014B",
            "gender": "F",
            "region": "Scotland",
            "highest_education": "Lower Than A Level",
            "imd_band": "10-20",
            "age_band": "35-55",
            "disability": "Y",
            "num_of_prev_attempts": 2,
            "studied_credits": 120,
            "total_clicks": 18,
            "active_days": 3,
            "avg_clicks_per_day": 6.0,
            "mean_score": 41.0,
            "submissions_count": 1,
        },
    ])
    sample_y = pd.Series([0, 1])

    model = build_gradient_boosting(n_estimators=10)
    model.fit(sample_X, sample_y)
    probs = model.predict_proba(sample_X)[:, 1]

    assert len(probs) == 2
    assert all(0.0 <= p <= 1.0 for p in probs)
