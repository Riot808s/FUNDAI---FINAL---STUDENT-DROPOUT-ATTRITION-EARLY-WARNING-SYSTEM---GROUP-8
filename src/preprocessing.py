import pandas as pd

def clean_student_info(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing demographic fields and encode binary dropout target."""
    cleaned = df.copy()
    cleaned["imd_band"] = cleaned["imd_band"].fillna("Unknown")
    cleaned["age_band"] = cleaned["age_band"].fillna("0-35")
    cleaned["is_dropout"] = (cleaned["final_result"] == "Withdrawn").astype(int)
    return cleaned
