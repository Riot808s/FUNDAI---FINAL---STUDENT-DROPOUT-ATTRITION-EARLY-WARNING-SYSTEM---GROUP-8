import os
import gradio as gr
import joblib
import pandas as pd
from app.interventions import classify_risk_and_intervention

MODEL_PATH = os.getenv("EWS_MODEL_PATH", "app/model.joblib")


def load_model():
    return joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


def predict_dropout_risk(
    code_module, code_presentation, gender, region, highest_education,
    imd_band, age_band, disability, num_of_prev_attempts, studied_credits,
    total_clicks, active_days, mean_score, submissions_count,
):
    safe_days = max(float(active_days or 0), 0.0)
    safe_clicks = max(float(total_clicks or 0), 0.0)
    avg_clicks_per_day = (safe_clicks / safe_days) if safe_days > 0 else 0.0

    model = load_model()
    if model is not None:
        row = pd.DataFrame([{
            "code_module": code_module,
            "code_presentation": code_presentation,
            "gender": gender,
            "region": region or "Unknown",
            "highest_education": highest_education,
            "imd_band": imd_band,
            "age_band": age_band,
            "disability": disability,
            "num_of_prev_attempts": int(num_of_prev_attempts or 0),
            "studied_credits": int(studied_credits or 60),
            "total_clicks": safe_clicks,
            "active_days": int(safe_days),
            "avg_clicks_per_day": avg_clicks_per_day,
            "mean_score": float(mean_score or 0.0),
            "submissions_count": int(submissions_count or 0),
        }])
        prob = float(model.predict_proba(row)[0, 1])
    else:
        engagement_penalty = max(0.0, (250.0 - safe_clicks) / 350.0) * 0.45
        score_penalty = max(0.0, (70.0 - float(mean_score or 0.0)) / 70.0) * 0.45
        attempt_penalty = min(int(num_of_prev_attempts or 0) * 0.08, 0.20)
        prob = min(max(engagement_penalty + score_penalty + attempt_penalty, 0.05), 0.95)

    return classify_risk_and_intervention(prob, safe_clicks, float(mean_score or 0.0))


def build_ui(predict_fn):
    with gr.Blocks(title="Student Dropout & Attrition Early Warning System") as demo:
        gr.Markdown("# Student Dropout & Attrition Early Warning System")
        gr.Markdown("Enter early-term student metrics to estimate withdrawal probability and generate advisor guidance.")
        with gr.Row():
            with gr.Column():
                code_module = gr.Dropdown(["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG"], value="BBB", label="Course Module")
                code_presentation = gr.Dropdown(["2013B", "2013J", "2014B", "2014J"], value="2014J", label="Presentation Term")
                gender = gr.Radio(["M", "F"], value="F", label="Gender")
                age_band = gr.Dropdown(["0-35", "35-55", "55<="], value="0-35", label="Age Band")
                highest_education = gr.Dropdown(
                    ["No Formal quals", "Lower Than A Level", "A Level or Equivalent", "HE Qualification", "Post Graduate Qualification"],
                    value="A Level or Equivalent",
                    label="Highest Education",
                )
                imd_band = gr.Dropdown(
                    ["0-10%", "10-20", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%", "Unknown"],
                    value="50-60%",
                    label="IMD Deprivation Band",
                )
                region = gr.Textbox(value="East Anglian Region", label="Region")
                disability = gr.Radio(["N", "Y"], value="N", label="Declared Disability")
            with gr.Column():
                num_of_prev_attempts = gr.Number(value=0, precision=0, label="Previous Module Attempts")
                studied_credits = gr.Number(value=60, precision=0, label="Studied Credits")
                total_clicks = gr.Number(value=350, label="Total VLE Clicks (First 90 Days)")
                active_days = gr.Number(value=24, precision=0, label="Active VLE Days (First 90 Days)")
                mean_score = gr.Slider(0, 100, value=72.0, label="Mean Assessment Score")
                submissions_count = gr.Number(value=3, precision=0, label="Assessments Submitted")
                submit_btn = gr.Button("Assess Attrition Risk", variant="primary")
        with gr.Row():
            risk_output = gr.Textbox(label="Risk Tier & Dropout Probability")
            advice_output = gr.Textbox(label="Recommended Advisor Action", lines=4)

        submit_btn.click(
            fn=predict_fn,
            inputs=[
                code_module, code_presentation, gender, region, highest_education,
                imd_band, age_band, disability, num_of_prev_attempts, studied_credits,
                total_clicks, active_days, mean_score, submissions_count,
            ],
            outputs=[risk_output, advice_output],
        )
    return demo


if __name__ == "__main__":
    app = build_ui(predict_dropout_risk)
    app.launch(share=True)