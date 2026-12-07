import os
import pandas as pd

REQUIRED_FILES = [
    "studentInfo.csv",
    "studentVle.csv",
    "studentAssessment.csv",
    "assessments.csv",
    "studentRegistration.csv",
]

def load_oulad_tables(data_dir: str) -> dict[str, pd.DataFrame]:
    """Load and validate core OULAD CSV tables."""
    tables = {}
    for fname in REQUIRED_FILES:
        path = os.path.join(data_dir, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing required OULAD table: {path}")
        tables[fname.replace(".csv", "")] = pd.read_csv(path)
    return tables
