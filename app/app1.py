import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="Pain Detection Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------
# LOAD MODEL + FEATURES
# ---------------------------------------------------

@st.cache_resource
def load_files():

    model = joblib.load("pain_model.pkl")

    top_features = joblib.load("top_features.pkl")

    return model, top_features

model, top_features = load_files()

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------

with st.sidebar:

    st.header("⚙️ Dashboard Controls")

    uploaded_file = st.file_uploader(
        "Upload Excel File",
        type=["xlsx"]
    )

    st.markdown("---")

    st.write(
        "💡 Multi-Class XGBoost Pain Intensity Model Active"
    )

# ---------------------------------------------------
# MAIN TITLE
# ---------------------------------------------------

st.title("🏥 Pain Prediction & Clinical Analytics Dashboard")

st.write("""
AI-based system for detecting physiological pain intensity
using machine learning models trained on BioVid signals.
""")

st.markdown("---")

# ---------------------------------------------------
# WELCOME SCREEN
# ---------------------------------------------------

if uploaded_file is None:

    col1, col2 = st.columns([2, 1])

    with col1:

        st.info("""
        ### 👋 Welcome

        Upload your Excel dataset from the sidebar.

        The dashboard will:
        - Extract trained physiological features
        - Predict pain intensity
        - Generate analytics
        - Provide downloadable reports
        """)

    with col2:

        st.warning("""
        ### 📋 Requirements

        - Excel (.xlsx)
        - Must contain required features
        - Numeric physiological columns
        """)

# ---------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------

else:

    try:

        # ---------------------------------------------------
        # LOAD DATA
        # ---------------------------------------------------

        data = pd.read_excel(uploaded_file)

        st.subheader("📋 Uploaded Dataset")

        st.dataframe(
            data.head(),
            use_container_width=True
        )

        # ---------------------------------------------------
        # KEEP NUMERIC COLUMNS
        # ---------------------------------------------------

        numeric_data = data.select_dtypes(
            include=['number']
        )

        # ---------------------------------------------------
        # CHECK REQUIRED FEATURES
        # ---------------------------------------------------

        missing_features = [

            col for col in top_features

            if col not in numeric_data.columns
        ]

        if len(missing_features) > 0:

            st.error(
                f"❌ Missing required features:\n{missing_features}"
            )

            st.stop()

        # ---------------------------------------------------
        # SELECT SAME FEATURES USED IN TRAINING
        # ---------------------------------------------------

        features = numeric_data[top_features]

        # ---------------------------------------------------
        # HANDLE MISSING VALUES
        # ---------------------------------------------------

        imputer = SimpleImputer(strategy='mean')

        features = imputer.fit_transform(features)

        # ---------------------------------------------------
        # MODEL PREDICTION
        # ---------------------------------------------------

        prediction = model.predict(features)

        data["Predicted_Pain_Level"] = prediction

        # ---------------------------------------------------
        # LABEL MAPPING
        # ---------------------------------------------------

        pain_map = {

            0: "No Pain",

            1: "Mild Pain",

            2: "Moderate Pain",

            3: "Severe Pain"
        }

        data["Pain_Label"] = data[
            "Predicted_Pain_Level"
        ].map(pain_map)

        # ---------------------------------------------------
        # KPI METRICS
        # ---------------------------------------------------

        total_patients = len(data)

        no_pain = len(
            data[data["Predicted_Pain_Level"] == 0]
        )

        mild = len(
            data[data["Predicted_Pain_Level"] == 1]
        )

        moderate = len(
            data[data["Predicted_Pain_Level"] == 2]
        )

        severe = len(
            data[data["Predicted_Pain_Level"] == 3]
        )

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            st.metric(
                "📊 Total Records",
                total_patients
            )

        with col2:

            st.metric(
                "🟢 No Pain",
                no_pain
            )

        with col3:

            st.metric(
                "🟠 Moderate Pain",
                moderate
            )

        with col4:

            st.metric(
                "🔴 Severe Pain",
                severe
            )

        st.markdown("---")

        # ---------------------------------------------------
        # TABS
        # ---------------------------------------------------

        tab1, tab2, tab3 = st.tabs([

            "🎯 Prediction Results",

            "📊 Analytics",

            "📋 Full Dataset"
        ])

        # ===================================================
        # TAB 1 — PREDICTIONS
        # ===================================================

        with tab1:

            st.subheader(
                "Filter Patient Predictions"
            )

            selected_category = st.selectbox(

                "Select Pain Category",

                options=[

                    "All Records",

                    "No Pain",

                    "Mild Pain",

                    "Moderate Pain",

                    "Severe Pain"
                ]
            )

            # FILTERING

            if selected_category == "All Records":

                filtered_data = data

            else:

                filtered_data = data[
                    data["Pain_Label"]
                    == selected_category
                ]

            st.write(
                f"Showing {len(filtered_data)} records"
            )

            st.dataframe(
                filtered_data,
                use_container_width=True
            )

            # DOWNLOAD BUTTON

            csv = filtered_data.to_csv(index=False)

            st.download_button(

                label="📥 Download Results",

                data=csv,

                file_name="pain_predictions.csv",

                mime="text/csv"
            )

        # ===================================================
        # TAB 2 — ANALYTICS
        # ===================================================

        with tab2:

            st.subheader(
                "Pain Intensity Distribution"
            )

            counts = data[
                "Pain_Label"
            ].value_counts()

            # BAR CHART

            fig, ax = plt.subplots(
                figsize=(8, 4)
            )

            counts.plot(
                kind='bar',
                ax=ax
            )

            ax.set_xlabel("Pain Level")

            ax.set_ylabel("Count")

            ax.set_title(
                "Pain Distribution"
            )

            st.pyplot(fig)

            # PIE CHART

            st.subheader(
                "Pain Percentage"
            )

            fig2, ax2 = plt.subplots(
                figsize=(5, 5)
            )

            ax2.pie(

                counts,

                labels=counts.index,

                autopct='%1.1f%%'
            )

            st.pyplot(fig2)

        # ===================================================
        # TAB 3 — FULL DATASET
        # ===================================================

        with tab3:

            st.subheader(
                "Complete Dataset"
            )

            st.dataframe(
                data,
                use_container_width=True
            )

    except Exception as e:

        st.error(
            f"❌ Error occurred:\n{e}"
        )