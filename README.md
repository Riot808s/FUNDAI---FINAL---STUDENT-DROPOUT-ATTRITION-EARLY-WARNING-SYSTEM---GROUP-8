# Student Dropout & Attrition Early Warning System (Group 8)

An early-warning machine learning pipeline and Gradio decision-support tool built on the **Open University Learning Analytics Dataset (OULAD)** to identify at-risk students within the first 90 days of a course module.

## Repository Structure
- **app/** — Gradio interactive advisor interface (`app.py`), risk tier rules (`interventions.py`), and sample profiles (`presets.py`)
- **docs/** — Architecture (`architecture.md`), data pipeline (`data_pipeline.md`), model evaluation (`model_evaluation.md`), ethics policy (`ethics.md`), and Appendix D (`appendix_d.md`)
- **notebook/** — Master Google Colab notebook (`Project8_Student_Dropout_EWS.ipynb`)
- **src/** — Data loader, early-window feature engineering, model pipelines, evaluation utilities, and training CLI
- **tests/** — Inference schema and prediction sanity checks (`test_inference.py`)
- **requirements.txt** — Python package dependencies

## Quickstart
Run `pip install -r requirements.txt` followed by `python -m app.app` to launch the Gradio interface.
