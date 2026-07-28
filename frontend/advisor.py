def generate_lead_advice(
    lead_score,
    conversion_probability,
    is_hot_lead,
    lead_source=None,
    occupation=None,
    specialization=None
):
    """
    Generate business recommendations based on
    the ML model's prediction.
    """

    probability_percent = conversion_probability * 100

    # -----------------------------
    # HIGH PRIORITY LEAD
    # -----------------------------

    if is_hot_lead:

        priority = "HIGH"

        explanation = (
            f"This lead has a high predicted conversion probability "
            f"of {probability_percent:.1f}%, with a lead score of "
            f"{lead_score}/100."
        )

        recommended_action = (
            "Prioritize this lead for immediate sales follow-up."
        )

        follow_up_strategy = (
            "Contact the lead promptly, understand their requirements, "
            "and provide personalised information about relevant courses."
        )

    # -----------------------------
    # LOW PRIORITY LEAD
    # -----------------------------

    else:

        priority = "LOW"

        explanation = (
            f"This lead has a relatively low predicted conversion "
            f"probability of {probability_percent:.1f}%, with a lead "
            f"score of {lead_score}/100."
        )

        recommended_action = (
            "Do not prioritise this lead over higher-scoring leads."
        )

        follow_up_strategy = (
            "Keep the lead in a nurturing campaign and consider "
            "following up later with relevant educational content."
        )

    # -----------------------------
    # PERSONALISATION
    # -----------------------------

    personalised_tip = ""

    if specialization and specialization != "Not Specified":

        personalised_tip = (
            f"Since the lead is interested in {specialization}, "
            f"consider highlighting courses and career opportunities "
            f"related to this area."
        )

    elif occupation == "Student":

        personalised_tip = (
            "As the lead is a student, focus on explaining course "
            "benefits, career opportunities, and learning outcomes."
        )

    else:

        personalised_tip = (
            "Try to understand the lead's specific educational goals "
            "before recommending a programme."
        )

    # -----------------------------
    # RETURN ADVICE
    # -----------------------------

    return {
        "priority": priority,
        "explanation": explanation,
        "recommended_action": recommended_action,
        "follow_up_strategy": follow_up_strategy,
        "personalised_tip": personalised_tip
    }