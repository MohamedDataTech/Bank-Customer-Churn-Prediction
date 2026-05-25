import streamlit as st
import joblib
import pandas as pd
import os

# --- Page Setup ---
st.set_page_config(page_title="Bank Churn Predictor", page_icon="🏦")
st.title("🏦 Bank Customer Churn Predictor")

# --- Load Model ---
# Ensure this filename matches exactly what you saved in your notebook
MODEL_PATH = 'final_balanced_bank_model.pkl' 

if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    st.error("Model file not found. Please check the file path.")
    st.stop()

# --- User Inputs ---
st.header("Enter Customer Details")
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 18, 100, 35)
    balance = st.number_input("Account Balance", 0.0, 500000.0, 50000.0)
    num_products = st.slider("Number of Products", 1, 4, 1)
    tenure = st.slider("Tenure (Years)", 0, 10, 5)
    has_cr_card = st.selectbox("Has Credit Card?", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")

with col2:
    is_active = st.selectbox("Is Active Member?", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
    salary = st.number_input("Estimated Salary", 0.0, 200000.0, 50000.0)
    credit_score = st.number_input("Credit Score", 300, 850, 650)
    gender = st.selectbox("Gender", ["Male", "Female"])

geo = st.selectbox("Geography", ["France", "Germany", "Spain"])

# --- Prediction Engine ---
if st.button("Analyze Risk"):
    # Mapping categorical inputs to match your model's training patterns
    gender_val = 1 if gender == "Male" else 0
    geo_germany = 1 if geo == "Germany" else 0
    geo_spain = 1 if geo == "Spain" else 0
    
    # Create the DataFrame with exactly 11 features in the correct order
    input_data = pd.DataFrame([[
        credit_score,    # 1
        age,             # 2
        tenure,          # 3
        balance,         # 4
        num_products,    # 5
        has_cr_card,     # 6 (The missing 11th feature)
        is_active,       # 7
        salary,          # 8
        gender_val,      # 9
        geo_germany,     # 10
        geo_spain        # 11
    ]], columns=[
        'CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 
        'HasCrCard', 'IsActiveMember', 'EstimatedSalary', 'Gender', 
        'Geography_Germany', 'Geography_Spain'
    ])

    # Predict using your SMOTE-optimized model patterns
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.markdown("---")
    if prediction == 1:
        st.error(f"### ⚠️ High Risk: Likely to Churn ({probability:.1%})")
    else:
        st.success(f"### ✅ Low Risk: Likely to Stay ({1-probability:.1%})")