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

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

def save_confusion_matrix(y_true: pd.Series, y_pred: np.ndarray, output_path: str) -> None:
    """Plot and save normalized confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Retained", "Withdrawn"], yticklabels=["Retained", "Withdrawn"])
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.title("Student Dropout Early Warning - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

def extract_top_features(fitted_pipeline, top_n: int = 10) -> pd.DataFrame:
    """Extract top feature importances from a fitted tree-based pipeline."""
    feature_names = fitted_pipeline.named_steps["prep"].get_feature_names_out()
    importances = fitted_pipeline.named_steps["clf"].feature_importances_
    df = pd.DataFrame({"feature": feature_names, "importance": importances})
    return df.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)
