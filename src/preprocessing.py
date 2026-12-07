import pandas as pd

def clean_student_info(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing demographic fields and encode binary dropout target."""
    cleaned = df.copy()
    cleaned["imd_band"] = cleaned["imd_band"].fillna("Unknown")
    cleaned["age_band"] = cleaned["age_band"].fillna("0-35")
    cleaned["is_dropout"] = (cleaned["final_result"] == "Withdrawn").astype(int)
    return cleaned

def aggregate_vle_features(student_vle: pd.DataFrame, max_day: int = 90) -> pd.DataFrame:
    """Aggregate early-term VLE clickstream activity up to max_day."""
    early_vle = student_vle[student_vle["date"] <= max_day]
    agg = (
        early_vle.groupby(["code_module", "code_presentation", "id_student"])
        .agg(
            total_clicks=("sum_click", "sum"),
            active_days=("date", "nunique"),
        )
        .reset_index()
    )
    agg["avg_clicks_per_day"] = (agg["total_clicks"] / agg["active_days"]).fillna(0.0)
    return agg

def aggregate_assessment_features(
    student_assessment: pd.DataFrame, assessments: pd.DataFrame, max_day: int = 90
) -> pd.DataFrame:
    """Compute average assessment scores and submission counts within early window."""
    merged = student_assessment.merge(assessments, on="id_assessment", how="left")
    early_assess = merged[merged["date_submitted"] <= max_day]
    agg = (
        early_assess.groupby(["code_module", "code_presentation", "id_student"])
        .agg(
            mean_score=("score", "mean"),
            submissions_count=("id_assessment", "count"),
        )
        .reset_index()
    )
    agg["mean_score"] = agg["mean_score"].fillna(0.0)
    return agg
