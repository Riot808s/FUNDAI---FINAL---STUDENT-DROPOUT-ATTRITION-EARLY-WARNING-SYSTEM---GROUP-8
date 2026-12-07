# Algorithmic Fairness & Ethical Safeguards

## Purpose Limitation (Supportive Intervention Only)
This Early Warning System is designed strictly to allocate supportive academic advising and tutoring resources. Risk scores must never be used for punitive grading, enrollment restrictions, or automated administrative withdrawal.

## Bias & Demographic Considerations
- **Socioeconomic & Disability Attributes:** OULAD includes `imd_band` (Index of Multiple Deprivation), `disability`, `gender`, and `age_band`. While demographic context can capture structural barriers, behavioral indicators (`total_clicks`, `active_days`, `mean_score`) serve as the primary actionable signals.
- **Subgroup Auditing:** Before deployment, recall and false-positive rates should be audited across `imd_band`, `age_band`, and `disability` subgroups to prevent stigmatizing underserved students.

## Human-in-the-Loop Governance
All high-risk flags require review by a qualified academic advisor who contextualizes the prediction with qualitative student feedback before initiating outreach.
