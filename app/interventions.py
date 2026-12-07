def classify_risk_and_intervention(probability: float, total_clicks: float, mean_score: float) -> tuple[str, str]:
    """Map predicted withdrawal probability and engagement signals to actionable guidance."""
    pct = probability * 100
    if probability >= 0.65:
        tier = f"HIGH RISK ({pct:.1f}% withdrawal probability)"
        reasons = []
        if total_clicks < 100:
            reasons.append("critically low VLE clickstream activity")
        if mean_score < 55:
            reasons.append("below-threshold early assessment scores")
        detail = f" Primary drivers: {', '.join(reasons)}." if reasons else ""
        action = (
            f"Immediate 1-on-1 academic advisor outreach recommended.{detail} "
            "Schedule a check-in call, review study workload, and connect student with peer tutoring."
        )
    elif probability >= 0.35:
        tier = f"MODERATE RISK ({pct:.1f}% withdrawal probability)"
        action = (
            "Send automated proactive nudge with upcoming assessment deadlines, "
            "study planner resources, and optional office-hours sign-up."
        )
    else:
        tier = f"LOW RISK ({pct:.1f}% withdrawal probability)"
        action = "Student shows healthy early-term engagement. Continue standard course communications."
    return tier, action
