
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Load saved objects
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        os.path.join(MODEL_DIR, "improved_ann.keras")
    )
    preprocessor = joblib.load(
        os.path.join(MODEL_DIR, "improved_preprocessor.pkl")
    )
    threshold = joblib.load(
        os.path.join(MODEL_DIR, "improved_threshold.pkl")
    )
    return model, preprocessor, threshold

model, preprocessor, threshold = load_model()

# Page configuration
st.set_page_config(
    page_title="Loan Default Prediction",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 Loan Default Prediction")
st.write("Predict the possibility of loan default using an ANN model.")

st.divider()

# Applicant details
st.subheader("Applicant Financial Details")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", 18, 100, 35)
    income = st.number_input("Annual Income", 0, 10000000, 50000)
    loan_amount = st.number_input("Loan Amount", 0, 10000000, 100000)
    credit_score = st.number_input("Credit Score", 300, 850, 650)

with col2:
    months_employed = st.number_input("Months Employed", 0, 1000, 24)
    num_credit_lines = st.number_input("Number of Credit Lines", 0, 20, 3)
    interest_rate = st.number_input("Interest Rate (%)", 0.0, 100.0, 10.0)
    loan_term = st.number_input("Loan Term (Months)", 1, 360, 36)

with col3:
    dti_ratio = st.number_input("DTI Ratio", 0.0, 1.0, 0.4)

st.divider()

st.subheader("Personal and Loan Details")

col1, col2 = st.columns(2)

with col1:
    education = st.selectbox(
        "Education",
        ["High School", "Bachelor's", "Master's", "PhD"]
    )

    employment_type = st.selectbox(
        "Employment Type",
        ["Full-time", "Part-time", "Self-employed", "Unemployed"]
    )

    marital_status = st.selectbox(
        "Marital Status",
        ["Single", "Married", "Divorced"]
    )

    has_mortgage = st.selectbox("Has Mortgage", ["Yes", "No"])

with col2:
    has_dependents = st.selectbox("Has Dependents", ["Yes", "No"])

    loan_purpose = st.selectbox(
        "Loan Purpose",
        ["Auto", "Business", "Education", "Home", "Other"]
    )

    has_cosigner = st.selectbox("Has Co-Signer", ["Yes", "No"])

# Prediction
if st.button("Predict Loan Default", type="primary"):

    # Create input dataframe
    input_data = pd.DataFrame([{
        "Age": age,
        "Income": income,
        "LoanAmount": loan_amount,
        "CreditScore": credit_score,
        "MonthsEmployed": months_employed,
        "NumCreditLines": num_credit_lines,
        "InterestRate": interest_rate,
        "LoanTerm": loan_term,
        "DTIRatio": dti_ratio,
        "Education": education,
        "EmploymentType": employment_type,
        "MaritalStatus": marital_status,
        "HasMortgage": has_mortgage,
        "HasDependents": has_dependents,
        "LoanPurpose": loan_purpose,
        "HasCoSigner": has_cosigner
    }])

    # Apply the same feature engineering
    input_data["LoanToIncome"] = (
        input_data["LoanAmount"] / (input_data["Income"] + 1)
    )

    input_data["InterestBurden"] = (
        input_data["LoanAmount"] * input_data["InterestRate"]
        / (100 * (input_data["Income"] + 1))
    )

    input_data["EmploymentRatio"] = (
        input_data["MonthsEmployed"] / (input_data["Age"] * 12)
    )

    # Preprocess input
    processed_data = preprocessor.transform(input_data)

    # Predict probability
    probability = model.predict(processed_data, verbose=0)[0][0]

    # Apply optimized threshold
    prediction = int(probability >= threshold)

    st.divider()
    st.subheader("Prediction Result")

    st.metric(
        "Predicted Default Probability",
        f"{probability * 100:.2f}%"
    )

    st.progress(float(probability))

    if prediction == 1:
        st.error("⚠️ Higher Default Risk")
    else:
        st.success("✅ Lower Default Risk")

    st.caption(
        f"Classification threshold: {threshold:.4f}"
    )

    st.warning(
        "This is an experimental machine learning prediction, "
        "not a credit approval or rejection decision."
    )
