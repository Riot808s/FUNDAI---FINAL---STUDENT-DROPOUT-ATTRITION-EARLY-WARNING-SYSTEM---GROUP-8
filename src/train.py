import argparse
import joblib
from src.data_loader import load_oulad_tables
from src.evaluate import evaluate_test_set
from src.models import build_gradient_boosting, build_logistic_baseline, build_random_forest
from src.preprocessing import build_feature_matrix

def train_and_export(data_dir: str, output_model_path: str = "app/model.joblib") -> None:
    """Train candidate models, select highest ROC-AUC model, and serialize artifact."""
    tables = load_oulad_tables(data_dir)
    X_train, X_test, y_train, y_test = build_feature_matrix(tables, max_day=90)

    candidates = {
        "logistic_regression": build_logistic_baseline(),
        "random_forest": build_random_forest(),
        "gradient_boosting": build_gradient_boosting(),
    }

    best_name, best_model, best_auc = None, None, -1.0
    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        metrics = evaluate_test_set(pipeline, X_test, y_test)
        print(f"[{name}] ROC-AUC: {metrics['roc_auc']:.4f} | F1: {metrics['f1']:.4f}")
        if metrics["roc_auc"] > best_auc:
            best_name, best_model, best_auc = name, pipeline, metrics["roc_auc"]

    joblib.dump(best_model, output_model_path)
    print(f"Saved best model ({best_name}, ROC-AUC={best_auc:.4f}) to {output_model_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train OULAD Dropout Early Warning models.")
    parser.add_argument("--data-dir", required=True, help="Path to directory containing OULAD CSVs")
    parser.add_argument("--out", default="app/model.joblib", help="Output path for serialized model")
    args = parser.parse_args()
    train_and_export(args.data_dir, args.out)
