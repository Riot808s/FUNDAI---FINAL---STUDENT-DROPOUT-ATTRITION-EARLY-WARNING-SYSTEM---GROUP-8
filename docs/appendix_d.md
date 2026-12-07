# Appendix D: Technical & Reproducibility Documentation

## Dataset Attribution
- **Source:** Open University Learning Analytics Dataset (OULAD), Kuzilek et al. (2017).
- **License:** CC-BY 4.0.

## Reproducibility Parameters
- **Random Seed:** `42` across train/test splits, cross-validation folds, and model estimators.
- **Observation Cutoff:** `date <= 90` days from module start.
- **Target Definition:** Binary classification where `1 = Withdrawn` and `0 = Retained (Pass, Distinction, or Fail)`.

## Local Execution Commands
1. Install dependencies: `pip install -r requirements.txt`
2. Train and export best model: `python -m src.train --data-dir path/to/oulad --out app/model.joblib`
3. Launch Gradio demo: `python -m app.app`
