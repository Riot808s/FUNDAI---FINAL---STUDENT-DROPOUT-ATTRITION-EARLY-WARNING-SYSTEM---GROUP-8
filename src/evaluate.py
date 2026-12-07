import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

def cross_validate_model(model, X: pd.DataFrame, y: pd.Series, folds: int = 5) -> dict:
    """Run stratified k-fold cross-validation using ROC-AUC."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    return {
        "mean_roc_auc": float(np.mean(scores)),
        "std_roc_auc": float(np.std(scores)),
    }

def evaluate_test_set(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Evaluate fitted classifier on holdout test split."""
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    return {
        "roc_auc": float(roc_auc_score(y_test, probs)),
        "f1": float(f1_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds)),
        "recall": float(recall_score(y_test, preds)),
        "report": classification_report(y_test, preds),
    }
