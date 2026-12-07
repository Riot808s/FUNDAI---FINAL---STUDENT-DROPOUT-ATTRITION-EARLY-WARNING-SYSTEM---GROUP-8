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

from sklearn.model_selection import train_test_split

def build_feature_matrix(tables: dict[str, pd.DataFrame], max_day: int = 90):
    """Merge cleaned student tables and return stratified train/test splits."""
    base = clean_student_info(tables["studentInfo"])
    vle = aggregate_vle_features(tables["studentVle"], max_day=max_day)
    assess = aggregate_assessment_features(
        tables["studentAssessment"], tables["assessments"], max_day=max_day
    )
    df = base.merge(vle, on=["code_module", "code_presentation", "id_student"], how="left")
    df = df.merge(assess, on=["code_module", "code_presentation", "id_student"], how="left")
    df[["total_clicks", "active_days", "avg_clicks_per_day", "mean_score", "submissions_count"]] = (
        df[["total_clicks", "active_days", "avg_clicks_per_day", "mean_score", "submissions_count"]].fillna(0)
    )
    X = df.drop(columns=["final_result", "is_dropout", "id_student"])
    y = df["is_dropout"]
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
