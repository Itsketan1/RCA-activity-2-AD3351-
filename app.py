
import os
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px

from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="OpsTriage | IT Incident Intelligence",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "opstriage_logreg_model.pkl"

# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.info(
        "Check that your model is inside the models folder "
        "and that scikit-learn is compatible with the "
        "version used when training it."
    )
    st.stop()


# --------------------------------------------------
# CATEGORY AND SUPPORT TEAM MAPPING
# --------------------------------------------------

ROUTING_MAP = {
    "Active Directory": "Identity & Access Management",
    "Computer-Services": "Desktop / Endpoint Support",
    "EOL": "IT Lifecycle Support",
    "Fileservice": "File & Storage Support",
    "O365": "Microsoft 365 Support",
    "Software": "Software Support",
    "Support general": "General IT Helpdesk"
}

# Low-confidence threshold is a configurable
# application warning, not a statistically calibrated threshold.
LOW_CONFIDENCE_THRESHOLD = 0.40


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def predict_ticket(ticket_text):

    probabilities = model.predict_proba([ticket_text])[0]

    classes = model.classes_

    predicted_index = probabilities.argmax()

    predicted_category = classes[predicted_index]

    confidence = float(probabilities[predicted_index])

    probability_data = pd.DataFrame({
        "Category": classes,
        "Probability": probabilities
    }).sort_values(
        by="Probability",
        ascending=False
    )

    return (
        predicted_category,
        confidence,
        probability_data
    )


def create_probability_chart(probability_data):

    fig = px.bar(
        probability_data,
        x="Probability",
        y="Category",
        orientation="h",
        text=probability_data["Probability"].map(
            lambda value: f"{value:.1%}"
        ),
        title="Category Probability Distribution",
        color="Probability",
        color_continuous_scale="Blues"
    )

    fig.update_layout(
        yaxis={"categoryorder": "total ascending"},
        xaxis={
            "tickformat": ".0%",
            "title": "Estimated probability"
        },
        height=400,
        showlegend=False
    )

    return fig


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("🎯 OpsTriage")

    st.caption("Intelligent IT Incident Classification")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Ticket Classifier",
            "Bulk Classification",
            "About Project"
        ]
    )

    st.divider()

    st.caption("Machine Learning Model")

    st.success("Logistic Regression | Loaded")

    st.caption("TF-IDF Text Features")

    st.caption("7 IT Support Categories")


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.title("OpsTriage Dashboard")

    st.write(
        "An intelligent IT support ticket classification "
        "and routing system powered by Machine Learning."
    )

    st.divider()

    # Final held-out test results
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Test Accuracy",
        "75.95%"
    )

    col2.metric(
        "Macro F1 Score",
        "0.7328"
    )

    col3.metric(
        "Weighted F1 Score",
        "0.7678"
    )

    col4.metric(
        "Support Categories",
        "7"
    )

    st.divider()

    st.subheader("Model Performance")

    performance_data = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Macro F1",
            "Weighted F1"
        ],
        "Score": [
            0.7595,
            0.7328,
            0.7678
        ]
    })

    fig = px.bar(
        performance_data,
        x="Metric",
        y="Score",
        text=performance_data["Score"].map(
            lambda value: f"{value:.2%}"
        ),
        title="Final Test Performance",
        color="Score",
        color_continuous_scale="Blues"
    )

    fig.update_layout(
        yaxis_range=[0, 1],
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Supported IT Categories")

    categories = [
        "Active Directory",
        "Computer-Services",
        "EOL",
        "Fileservice",
        "O365",
        "Software",
        "Support general"
    ]

    cols = st.columns(4)

    for index, category in enumerate(categories):

        with cols[index % 4]:

            st.info(
                f"**{category}**\n\n"
                f"{ROUTING_MAP[category]}"
            )

    st.caption(
        "Performance values are from the held-out test "
        "dataset of 657 tickets."
    )


# --------------------------------------------------
# SINGLE TICKET CLASSIFICATION
# --------------------------------------------------

elif page == "Ticket Classifier":

    st.title("IT Ticket Classifier")

    st.write(
        "Enter an IT support ticket to predict its "
        "category and receive a suggested support team."
    )

    st.divider()

    ticket_text = st.text_area(
        "Enter ticket description",
        placeholder=(
            "Example: Unable to access shared company files. "
            "The network folder is showing access denied."
        ),
        height=180
    )

    if st.button(
        "Analyze Ticket",
        type="primary",
        use_container_width=True
    ):

        if not ticket_text.strip():

            st.warning(
                "Please enter a ticket description first."
            )

        else:

            predicted_category, confidence, probability_data = (
                predict_ticket(ticket_text.strip())
            )

            st.divider()

            st.subheader("Classification Result")

            col1, col2 = st.columns(2)

            with col1:

                st.success(
                    f"Predicted Category: {predicted_category}"
                )

                st.metric(
                    "Highest Class Probability",
                    f"{confidence:.2%}"
                )

            with col2:

                st.info(
                    f"Suggested Support Team: "
                    f"{ROUTING_MAP[predicted_category]}"
                )

                st.metric(
                    "Categories Evaluated",
                    len(model.classes_)
                )

            if confidence < LOW_CONFIDENCE_THRESHOLD:

                st.warning(
                    "Low prediction confidence. "
                    "Please review this ticket manually "
                    "before assigning it."
                )

            else:

                st.success(
                    "The top category probability exceeds "
                    "the configured warning threshold."
                )

            st.divider()

            st.subheader("Category Probability Analysis")

            fig = create_probability_chart(
                probability_data
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            with st.expander("View detailed probability scores"):

                probability_display = probability_data.copy()

                probability_display["Probability"] = (
                    probability_display["Probability"].map(
                        lambda value: f"{value:.2%}"
                    )
                )

                st.dataframe(
                    probability_display,
                    use_container_width=True,
                    hide_index=True
                )

            st.caption(
                "Probabilities are model estimates and "
                "are not guaranteed to be calibrated."
            )


# --------------------------------------------------
# BULK CSV CLASSIFICATION
# --------------------------------------------------

elif page == "Bulk Classification":

    st.title("Bulk Ticket Classification")

    st.write(
        "Upload a CSV containing IT support ticket "
        "descriptions to classify multiple tickets."
    )

    st.info(
        "Your CSV must contain a column with ticket text. "
        "You can select the appropriate column after uploading."
    )

    uploaded_file = st.file_uploader(
        "Upload ticket CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            input_df = pd.read_csv(uploaded_file)

            if input_df.empty:

                st.warning("The uploaded CSV is empty.")

            else:

                st.subheader("Uploaded Dataset")

                st.write(
                    f"Rows: {len(input_df)} | "
                    f"Columns: {len(input_df.columns)}"
                )

                st.dataframe(
                    input_df.head(),
                    use_container_width=True
                )

                text_column = st.selectbox(
                    "Select the ticket description column",
                    options=input_df.columns
                )

                if st.button(
                    "Classify All Tickets",
                    type="primary"
                ):

                    with st.spinner(
                        "Classifying tickets..."
                    ):

                        result_df = input_df.copy()

                        valid_mask = (
                            result_df[text_column]
                            .notna()
                            &
                            result_df[text_column]
                            .astype(str)
                            .str.strip()
                            .ne("")
                        )

                        result_df["Predicted Category"] = (
                            "Not classified"
                        )

                        result_df["Suggested Support Team"] = (
                            "Not assigned"
                        )

                        result_df["Top Probability"] = None

                        valid_tickets = (
                            result_df.loc[
                                valid_mask,
                                text_column
                            ].astype(str).tolist()
                        )

                        if valid_tickets:

                            predictions = model.predict(
                                valid_tickets
                            )

                            probabilities = model.predict_proba(
                                valid_tickets
                            )

                            top_probabilities = (
                                probabilities.max(axis=1)
                            )

                            result_df.loc[
                                valid_mask,
                                "Predicted Category"
                            ] = predictions

                            result_df.loc[
                                valid_mask,
                                "Suggested Support Team"
                            ] = [
                                ROUTING_MAP.get(
                                    category,
                                    "Manual Review"
                                )
                                for category in predictions
                            ]

                            result_df.loc[
                                valid_mask,
                                "Top Probability"
                            ] = top_probabilities

                        st.session_state[
                            "bulk_results"
                        ] = result_df

                    st.success(
                        "Bulk classification completed!"
                    )

        except Exception as error:

            st.error(
                f"Unable to process CSV: {error}"
            )

    if "bulk_results" in st.session_state:

        result_df = st.session_state["bulk_results"]

        st.divider()

        st.subheader("Classification Results")

        st.dataframe(
            result_df,
            use_container_width=True,
            hide_index=True
        )

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Total Tickets",
                len(result_df)
            )

        with col2:

            classified_count = (
                result_df["Predicted Category"]
                .ne("Not classified")
                .sum()
            )

            st.metric(
                "Successfully Classified",
                int(classified_count)
            )

        csv_data = result_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Classification Results",
            data=csv_data,
            file_name="opstriage_predictions.csv",
            mime="text/csv",
            use_container_width=True
        )


# --------------------------------------------------
# ABOUT PROJECT
# --------------------------------------------------

elif page == "About Project":

    st.title("About OpsTriage")

    st.write(
        "OpsTriage is a machine learning-based IT support "
        "ticket classification and routing application."
    )

    st.divider()

    st.subheader("Project Objective")

    st.write(
        "To automatically classify IT support tickets "
        "into relevant categories using Natural Language "
        "Processing and Logistic Regression."
    )

    st.subheader("Technology Stack")

    technologies = pd.DataFrame({
        "Technology": [
            "Python",
            "Pandas",
            "Scikit-learn",
            "TF-IDF",
            "Logistic Regression",
            "Streamlit",
            "Plotly",
            "Joblib"
        ],
        "Purpose": [
            "Programming language",
            "Data processing",
            "Machine learning",
            "Text feature extraction",
            "Ticket classification",
            "Web application",
            "Data visualization",
            "Model serialization"
        ]
    })

    st.dataframe(
        technologies,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Model Information")

    st.write("Classification type: Multiclass")

    st.write("Input: IT support ticket text")

    st.write("Output: One of seven ticket categories")

    st.write("Algorithm: Logistic Regression")

    st.write("Feature extraction: TF-IDF")

    st.subheader("Important Limitations")

    st.write(
        "- Predictions are suggestions and should be reviewed "
        "by support personnel."
    )

    st.write(
        "- The model predicts ticket categories, not actual "
        "ticket priority or urgency."
    )

    st.write(
        "- Support-team routing is based on a manually "
        "defined category mapping."
    )

    st.caption(
        "OpsTriage | Academic Machine Learning Project"
    )
