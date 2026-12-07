import os
import gradio as gr
import joblib
import pandas as pd
from app.interventions import classify_risk_and_intervention

MODEL_PATH = os.getenv("EWS_MODEL_PATH", "app/model.joblib")


def load_model():
    return joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


def predict_dropout_risk(
    gender, highest_education, age_band, disability,
    num_of_prev_attempts, studied_credits, mean_score, total_clicks,
):
    safe_clicks = max(float(total_clicks or 0), 0.0)
    safe_score = float(mean_score or 0.0)
    safe_attempts = int(num_of_prev_attempts or 0)
    safe_credits = int(studied_credits or 60)

    model = load_model()
    if model is not None:
        estimated_days = max(int(round(safe_clicks / 14.0)), 1) if safe_clicks > 0 else 0
        avg_clicks_per_day = (safe_clicks / estimated_days) if estimated_days > 0 else 0.0
        row = pd.DataFrame([{
            "code_module": "BBB",
            "code_presentation": "2014J",
            "gender": gender,
            "region": "East Anglian Region",
            "highest_education": highest_education,
            "imd_band": "50-60%",
            "age_band": age_band,
            "disability": disability,
            "num_of_prev_attempts": safe_attempts,
            "studied_credits": safe_credits,
            "total_clicks": safe_clicks,
            "active_days": estimated_days,
            "avg_clicks_per_day": avg_clicks_per_day,
            "mean_score": safe_score,
            "submissions_count": 3 if safe_score > 0 else 0,
        }])
        prob = float(model.predict_proba(row)[0, 1])
    else:
        engagement_penalty = max(0.0, (250.0 - safe_clicks) / 350.0) * 0.45
        score_penalty = max(0.0, (70.0 - safe_score) / 70.0) * 0.45
        attempt_penalty = min(safe_attempts * 0.08, 0.20)
        credit_penalty = 0.05 if safe_credits > 120 else 0.0
        prob = min(max(engagement_penalty + score_penalty + attempt_penalty + credit_penalty, 0.05), 0.95)

    return classify_risk_and_intervention(prob, safe_clicks, safe_score)


def build_ui(predict_fn):
    with gr.Blocks(title="Student Dropout/Attrition Early Warning System") as demo:
        gr.Markdown("# Student Dropout/Attrition Early Warning System")
        gr.Markdown(
            "Predicting at-risk students and recommending timely interventions using the "
            "**Open University Learning Analytics Dataset (OULAD)**."
        )

        with gr.Row():
            with gr.Column():
                gr.Markdown("### Student Engagement Metrics & Demographics")
                with gr.Group():
                    gr.Markdown("**Demographic Information**")
                    gender = gr.Dropdown(["M", "F"], value="M", label="Gender")
                    highest_education = gr.Dropdown(
                        [
                            "No Formal quals",
                            "Lower Than A Level",
                            "A Level or Equivalent",
                            "HE Qualification",
                            "Post Graduate Qualification",
                        ],
                        value="A Level or Equivalent",
                        label="Highest Education",
                    )
                    age_band = gr.Dropdown(["0-35", "35-55", "55<="], value="0-35", label="Age Band")
                    disability = gr.Dropdown(["N", "Y"], value="N", label="Disability")

                with gr.Group():
                    gr.Markdown("**Engagement & Academic Metrics**")
                    num_of_prev_attempts = gr.Slider(0, 10, value=0, step=1, label="Number of Previous Attempts")
                    studied_credits = gr.Slider(30, 240, value=60, step=30, label="Studied Credits")
                    mean_score = gr.Slider(0, 100, value=75, step=1, label="Assessments Average Score")
                    total_clicks = gr.Slider(0, 5000, value=350, step=10, label="VLE (Virtual Learning Environment) Interactions (Clicks)")

                submit_btn = gr.Button("Analyze Student Status", variant="primary")

            with gr.Column():
                gr.Markdown("### Model Prediction & Interventions")
                with gr.Group():
                    risk_output = gr.Textbox(label="Result", placeholder="Awaiting analysis...")

                with gr.Group():
                    gr.Markdown("**Recommended Interventions**")
                    advice_output = gr.Textbox(
                        label="Suggested Actions",
                        placeholder="Recommended interventions will appear here.",
                        lines=4,
                    )

                gr.Markdown(
                    "**Ethics & Privacy Notice** This system is a decision-support tool. It is not deterministic "
                    "and should be used responsibly to avoid self-fulfilling prophecies. Your data is protected "
                    "under privacy guidelines."
                )

        submit_btn.click(
            fn=predict_fn,
            inputs=[
                gender, highest_education, age_band, disability,
                num_of_prev_attempts, studied_credits, mean_score, total_clicks,
            ],
            outputs=[risk_output, advice_output],
        )
    return demo


if __name__ == "__main__":
    app = build_ui(predict_dropout_risk)
    app.launch(share=True)