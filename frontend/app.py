import pandas as pd
import requests
import streamlit as st

from advisor import generate_lead_advice


st.set_page_config(
    page_title="X Education Lead Scoring",
    page_icon="🎓",
    layout="wide",
)

API_URL = "https://lead-scoring-x-education.onrender.com"

st.markdown(
    """
    <style>
    .main-title { font-size: 42px; font-weight: bold; text-align: center; }
    .subtitle { text-align: center; font-size: 18px; margin-bottom: 30px; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown('<div class="main-title">🎓 X Education Lead Scoring</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Predict lead conversion probability and prioritise high-value leads</div>',
    unsafe_allow_html=True,
)

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["🔮 Predict Lead", "📋 Prediction History", "📊 Analytics"])


if page == "🔮 Predict Lead":
    st.header("Lead Information")
    col1, col2 = st.columns(2)

    with col1:
        total_visits = st.number_input("Total Visits", min_value=0.0, value=5.0)
        time_spent = st.number_input("Total Time Spent on Website", min_value=0.0, value=300.0)
        page_views = st.number_input("Page Views Per Visit", min_value=0.0, value=3.0)
        lead_origin = st.selectbox(
            "Lead Origin", ["Landing Page Submission", "API", "Lead Add Form", "Lead Import"]
        )
        lead_source = st.selectbox(
            "Lead Source",
            ["Google", "Direct Traffic", "Olark Chat", "Organic Search", "Reference", "Welingak Website"],
        )

    with col2:
        do_not_email = st.selectbox("Do Not Email", ["No", "Yes"])
        last_activity = st.selectbox(
            "Last Activity",
            ["Email Opened", "SMS Sent", "Page Visited on Website", "Olark Chat Conversation", "Email Bounced"],
        )
        specialization = st.text_input("Specialization", value="Not Specified")
        occupation = st.selectbox(
            "Current Occupation", ["Student", "Unemployed", "Working Professional", "Other"]
        )

    st.divider()
    if st.button("🔮 Predict Lead Score", use_container_width=True):
        payload = {
            "TotalVisits": total_visits,
            "Total_Time_Spent_on_Website": time_spent,
            "Page_Views_Per_Visit": page_views,
            "Lead_Origin": lead_origin,
            "Lead_Source": lead_source,
            "Do_Not_Email": do_not_email,
            "Last_Activity": last_activity,
            "Specialization": specialization,
            "What_is_your_current_occupation": occupation,
        }
        try:
            with st.spinner("Analysing lead..."):
                response = requests.post(f"{API_URL}/predict", json=payload, timeout=15)

            if response.status_code != 200:
                st.error(f"Prediction failed: {response.text}")
            else:
                result = response.json()
                st.success("Prediction completed successfully!")
                metric_1, metric_2, metric_3 = st.columns(3)
                metric_1.metric("Conversion Probability", f"{result['conversion_probability'] * 100:.1f}%")
                metric_2.metric("Lead Score", f"{result['lead_score']}/100")
                metric_3.metric("Lead Priority", "🔥 HIGH" if result["is_hot_lead"] else "❄️ LOW")
                st.info(result["message"])
                st.divider()

                advice = generate_lead_advice(
                    lead_score=result["lead_score"],
                    conversion_probability=result["conversion_probability"],
                    is_hot_lead=result["is_hot_lead"],
                    lead_source=lead_source,
                    occupation=occupation,
                    specialization=specialization,
                )
                st.subheader("🤖 AI Lead Advisor")
                st.markdown(f"### Priority: {advice['priority']}")
                st.markdown("#### 💡 Why this lead?")
                st.write(advice["explanation"])
                st.markdown("#### 🎯 Recommended Action")
                st.write(advice["recommended_action"])
                st.markdown("#### 📞 Follow-up Strategy")
                st.write(advice["follow_up_strategy"])
                st.markdown("#### ✨ Personalised Recommendation")
                st.write(advice["personalised_tip"] or "No personalised tip available.")
        except requests.exceptions.RequestException:
            st.error("Backend API is not running. Please start FastAPI first.")


elif page == "📋 Prediction History":
    st.header("📋 Prediction History")
    try:
        response = requests.get(f"{API_URL}/history", timeout=15)
        if response.status_code != 200:
            st.error("Could not fetch prediction history.")
        else:
            data = response.json()
            if data:
                st.dataframe(pd.DataFrame(data), use_container_width=True)
            else:
                st.info("No predictions available yet.")
    except requests.exceptions.RequestException:
        st.error("Backend API is not running.")


elif page == "📊 Analytics":
    # ============================================================
    # PAGE 3: LEAD PRIORITISATION DASHBOARD
    # ============================================================

    st.header("📊 Lead Prioritisation Dashboard")

    st.write(
        "Use this dashboard to identify and prioritise leads "
        "based on their predicted likelihood of conversion."
    )

    try:

        # Get prediction history from backend
        response = requests.get(
            f"{API_URL}/history?limit=100"
        )

        if response.status_code == 200:

            data = response.json()

            if data:

                df = pd.DataFrame(data)

                # ------------------------------------------------
                # Calculate priority categories
                # ------------------------------------------------

                def get_priority(score):

                    if score >= 70:
                        return "HIGH"

                    elif score >= 40:
                        return "MEDIUM"

                    else:
                        return "LOW"


                df["priority"] = df["lead_score"].apply(
                    get_priority
                )


                # ------------------------------------------------
                # KPI calculations
                # ------------------------------------------------

                total_leads = len(df)

                high_priority = len(
                    df[df["priority"] == "HIGH"]
                )

                medium_priority = len(
                    df[df["priority"] == "MEDIUM"]
                )

                low_priority = len(
                    df[df["priority"] == "LOW"]
                )

                average_score = df[
                    "lead_score"
                ].mean()

                average_probability = df[
                    "probability"
                ].mean() * 100


                # ------------------------------------------------
                # Display KPI Cards
                # ------------------------------------------------

                st.subheader(
                    "📌 Lead Overview"
                )

                col1, col2, col3, col4 = st.columns(4)


                with col1:

                    st.metric(
                        "Total Leads",
                        total_leads
                    )


                with col2:

                    st.metric(
                        "🔥 High Priority",
                        high_priority
                    )


                with col3:

                    st.metric(
                        "🟡 Medium Priority",
                        medium_priority
                    )


                with col4:

                    st.metric(
                        "🔵 Low Priority",
                        low_priority
                    )


                st.divider()


                # ------------------------------------------------
                # Additional Metrics
                # ------------------------------------------------

                col1, col2 = st.columns(2)


                with col1:

                    st.metric(
                        "Average Lead Score",
                        f"{average_score:.1f}/100"
                    )


                with col2:

                    st.metric(
                        "Average Conversion Probability",
                        f"{average_probability:.1f}%"
                    )


                st.divider()


                # ------------------------------------------------
                # Priority Distribution
                # ------------------------------------------------

                st.subheader(
                    "📈 Lead Priority Distribution"
                )

                priority_counts = (
                    df["priority"]
                    .value_counts()
                    .reindex(
                        ["HIGH", "MEDIUM", "LOW"],
                        fill_value=0
                    )
                )

                st.bar_chart(
                    priority_counts
                )


                st.divider()


                # ------------------------------------------------
                # High Priority Leads
                # ------------------------------------------------

                st.subheader(
                    "🔥 High Priority Leads"
                )

                high_leads = df[
                    df["priority"] == "HIGH"
                ].copy()


                # Sort highest score first

                high_leads = high_leads.sort_values(
                    by="lead_score",
                    ascending=False
                )


                if len(high_leads) > 0:

                    display_df = high_leads[
                        [
                            "id",
                            "lead_score",
                            "probability",
                            "priority",
                            "created_at"
                        ]
                    ].copy()


                    # Convert probability to percentage

                    display_df[
                        "probability"
                    ] = (
                        display_df[
                            "probability"
                        ] * 100
                    ).round(2)


                    display_df = display_df.rename(
                        columns={
                            "id": "Lead ID",
                            "lead_score": "Lead Score",
                            "probability": "Conversion Probability (%)",
                            "priority": "Priority",
                            "created_at": "Created At"
                        }
                    )


                    st.dataframe(
                        display_df,
                        use_container_width=True,
                        hide_index=True
                    )


                else:

                    st.info(
                        "No high-priority leads found."
                    )


                st.divider()


                # ------------------------------------------------
                # All Leads Priority Table
                # ------------------------------------------------

                st.subheader(
                    "📋 All Leads by Priority"
                )


                all_leads = df.sort_values(
                    by="lead_score",
                    ascending=False
                )


                display_all = all_leads[
                    [
                        "id",
                        "lead_score",
                        "probability",
                        "priority",
                        "created_at"
                    ]
                ].copy()


                display_all[
                    "probability"
                ] = (
                    display_all[
                        "probability"
                    ] * 100
                ).round(2)


                display_all = display_all.rename(
                    columns={
                        "id": "Lead ID",
                        "lead_score": "Lead Score",
                        "probability": "Conversion Probability (%)",
                        "priority": "Priority",
                        "created_at": "Created At"
                    }
                )


                st.dataframe(
                    display_all,
                    use_container_width=True,
                    hide_index=True
                )


            else:

                st.info(
                    "No predictions available yet. "
                    "Make some predictions first."
                )


        else:

            st.error(
                "Could not fetch prediction history."
            )


    except requests.exceptions.ConnectionError:

        st.error(
            "Backend API is not running. "
            "Please start FastAPI first."
        )
