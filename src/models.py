from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL_COLS = [
    "code_module",
    "code_presentation",
    "gender",
    "region",
    "highest_education",
    "imd_band",
    "age_band",
    "disability",
]

NUMERIC_COLS = [
    "num_of_prev_attempts",
    "studied_credits",
    "total_clicks",
    "active_days",
    "avg_clicks_per_day",
    "mean_score",
    "submissions_count",
]

def build_preprocessor() -> ColumnTransformer:
    """Build preprocessing pipeline for numeric and categorical OULAD features."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUMERIC_COLS),
        ("cat", cat_pipe, CATEGORICAL_COLS),
    ])

def build_logistic_baseline() -> Pipeline:
    """Create baseline Logistic Regression pipeline with balanced class weights."""
    return Pipeline([
        ("prep", build_preprocessor()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])

from sklearn.ensemble import RandomForestClassifier

def build_random_forest(n_estimators: int = 200, max_depth: int = 12) -> Pipeline:
    """Create Random Forest classifier pipeline for tabular attrition prediction."""
    return Pipeline([
        ("prep", build_preprocessor()),
        (
            "clf",
            RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ])

from sklearn.ensemble import GradientBoostingClassifier

def build_gradient_boosting(
    n_estimators: int = 150, learning_rate: float = 0.08, max_depth: int = 4
) -> Pipeline:
    """Create Gradient Boosting classifier pipeline."""
    return Pipeline([
        ("prep", build_preprocessor()),
        (
            "clf",
            GradientBoostingClassifier(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                random_state=42,
            ),
        ),
    ])
