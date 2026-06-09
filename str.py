import streamlit as st
import pandas as pd
import joblib

# Load pre-trained model and preprocessor
model = joblib.load("lightgbm_model.pkl")  # Replace with your model file path
preprocessor = joblib.load("preprocessor.pkl")  # Replace with your preprocessor file path

# Set page config
st.set_page_config(page_title="Loan Default Prediction", layout="wide")

# App Header
st.markdown(
    """
    <div style="background-color:#003366;padding:20px;border-radius:5px;">
        <h2 style="color:white;text-align:center;">Loan Default Prediction</h2>
    </div>
    """,
    unsafe_allow_html=True,
)

# Section: Predict Loan Default
st.subheader("Predict Loan Default")
st.write("Enter the loan details below to predict whether it will default.")

# User input fields
loan_amnt = st.number_input("Loan Amount ($):", min_value=1000, max_value=40000, value=10000)
interest_rate = st.number_input("Interest Rate (%):", min_value=5.0, max_value=30.0, value=10.0)
annual_income = st.number_input("Annual Income ($):", min_value=10000, max_value=500000, value=50000)
dti = st.number_input("Debt-to-Income Ratio (DTI):", min_value=0.0, max_value=50.0, value=15.0)
revol_util = st.number_input("Revolving Utilization (%):", min_value=0.0, max_value=100.0, value=30.0)

# Prediction logic
if st.button("Predict"):
    # Create input DataFrame with dummy columns
    input_data = pd.DataFrame(
        {
            "loan_amnt": [loan_amnt],
            "int_rate": [interest_rate],
            "annual_inc": [annual_income],
            "dti": [dti],
            "revol_util": [revol_util],
            "grade": ["A"],  # Dummy value
            "verification_status": ["Verified"],  # Dummy value
            "purpose": ["debt_consolidation"],  # Dummy value
            "home_ownership": ["RENT"],  # Dummy value
        }
    )

    # Preprocess input
    processed_data = preprocessor.transform(input_data)

    # Predict using the model
    prediction = model.predict(processed_data)[0]
    result = "Defaulter" if prediction == 1 else "Non-Defaulter"

    # Display result
    st.markdown(
        f"<div style='text-align:center;padding:10px;border-radius:5px;background-color:#{'ffcccc' if prediction == 1 else 'ccffcc'};'>"
        f"<h3>Prediction: {result}</h3>"
        f"</div>",
        unsafe_allow_html=True,
    )