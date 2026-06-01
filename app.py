import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# --- STEP 1: PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Telco Customer Churn Predictor",
    page_icon="🔮",
    layout="wide"
)
# --- HIDE STREAMLIT HEADER, FOOTER AND GITHUB ICON ---
hide_streamlit_style = """
            <style>
            #MainMenu {visibility: hidden;}
            footer {visibility: hidden;}
            header {visibility: hidden;}
            </style>
            """
st.markdown(hide_streamlit_style, unsafe_allow_html=True)

# --- STEP 2: LOAD DATA AND TRAIN MODEL (Caching keeps it ultra-fast) ---
@st.cache_resource
def load_and_train_model():
    # Load your cleaned dataset
    df = pd.read_csv("TC-Churn-cleaned.csv")
    
    X = df.drop(columns=["Churn_Yes"])
    y = df["Churn_Yes"]
    
    # Split exactly as you did in your notebook
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Setup the Scaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Initialize and train your winning Logistic Regression model
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    return model, scaler, X.columns

try:
    model, scaler, feature_columns = load_and_train_model()
except Exception as e:
    st.error("Could not find 'TC-Churn/TC-Churn-cleaned.csv'. Please check your path.")
    st.stop()

# --- STEP 3: USER INTERFACE ---
st.title("🔮 Customer Churn Prediction Dashboard")
st.write("Fill in the customer details below to predict their probability of leaving the service.")
st.markdown("---")

# Use columns to organize the inputs neatly
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("👤 Demographics")
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior_citizen = st.selectbox("Senior Citizen?", ["No", "Yes"])
    partner = st.selectbox("Has a Partner?", ["No", "Yes"])
    dependents = st.selectbox("Has Dependents?", ["No", "Yes"])
    
    st.subheader("💳 Financials")
    tenure = st.slider("Tenure (Months with company)", min_value=0, max_value=72, value=12)
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=65.0, step=0.5)
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=tenure * monthly_charges, step=10.0)

with col2:
    st.subheader("📱 Core Services")
    phone_service = st.selectbox("Phone Service?", ["No", "Yes"])
    multiple_lines = st.selectbox("Multiple Phone Lines?", ["No", "Yes"]) if phone_service == "Yes" else "No"
    
    internet_service = st.selectbox("Internet Service Provider Type", ["DSL", "Fiber optic", "No"])
    
    # Logical cascading: Hide sub-services if user selects 'No' to internet
    if internet_service != "No":
        online_security = st.selectbox("Online Security?", ["No", "Yes"])
        online_backup = st.selectbox("Online Backup?", ["No", "Yes"])
        device_protection = st.selectbox("Device Protection Upgrade?", ["No", "Yes"])
        tech_support = st.selectbox("Premium Tech Support?", ["No", "Yes"])
    else:
        online_security, online_backup, device_protection, tech_support = "No", "No", "No", "No"

with col3:
    st.subheader("📺 Entertainment Services")
    if internet_service != "No":
        streaming_tv = st.selectbox("Streaming TV Service?", ["No", "Yes"])
        streaming_movies = st.selectbox("Streaming Movies Service?", ["No", "Yes"])
    else:
        streaming_tv, streaming_movies = "No", "No"

    st.subheader("📜 Account & Billing")
    contract_label = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing?", ["No", "Yes"])
    payment_method = st.selectbox("Payment Method", [
        "Electronic check", 
        "Mailed check", 
        "Bank transfer (automatic)", 
        "Credit card (automatic)"
    ])


# --- STEP 4: ENCODE INPUTS BACK TO MODEL FORMAT ---
# Mapping inputs cleanly into the 23 exact original columns
input_data = {
    'SeniorCitizen': 1 if senior_citizen == "Yes" else 0,
    'tenure': tenure,
    'Contract': 0 if contract_label == "Month-to-month" else (1 if contract_label == "One year" else 2),
    'MonthlyCharges': monthly_charges,
    'TotalCharges': total_charges,
    
    # Internet Service One-Hot Encoding (Fixed to match your columns perfectly!)
    'InternetService_DSL': True if internet_service == "DSL" else False,
    'InternetService_Fiber optic': True if internet_service == "Fiber optic" else False,
    'InternetService_No': True if internet_service == "No" else False,
    
    # Demographics & Core Services
    'gender_Male': True if gender == "Male" else False,
    'Partner_Yes': True if partner == "Yes" else False,
    'Dependents_Yes': True if dependents == "Yes" else False,
    'PhoneService_Yes': True if phone_service == "Yes" else False,
    'MultipleLines_Yes': True if multiple_lines == "Yes" else False,
    'PaperlessBilling_Yes': True if paperless_billing == "Yes" else False,
    
    # Payment Methods
    'PaymentMethod_Credit card (automatic)': True if payment_method == "Credit card (automatic)" else False,
    'PaymentMethod_Electronic check': True if payment_method == "Electronic check" else False,
    'PaymentMethod_Mailed check': True if payment_method == "Mailed check" else False,
    
    # Additional Sub-Services
    'OnlineSecurity_Yes': True if online_security == "Yes" else False,
    'OnlineBackup_Yes': True if online_backup == "Yes" else False,
    'DeviceProtection_Yes': True if device_protection == "Yes" else False,
    'TechSupport_Yes': True if tech_support == "Yes" else False,
    'StreamingTV_Yes': True if streaming_tv == "Yes" else False,
    'StreamingMovies_Yes': True if streaming_movies == "Yes" else False
}

# Convert dictionary into structural DataFrame matches feature order
input_df = pd.DataFrame([input_data])[feature_columns]

# --- STEP 5: MODEL PREDICTION & DISPLAY ---
st.markdown("---")
if st.button("🔮 Calculate Churn Risk Profile", type="primary", use_container_width=True):
    
    # Match structural transformation (Scaling)
    input_scaled = scaler.transform(input_df)
    
    # Calculate probability percentages
    probabilities = model.predict_proba(input_scaled)[0]
    churn_percentage = probabilities[1] * 100
    
    # Visual Output Cards
    st.subheader("🎯 Risk Assessment Result")
    
    if churn_percentage >= 50.0:
        st.error(f"⚠️ **High Churn Risk!** This customer has a **{churn_percentage:.1f}%** probability of leaving.")
        st.progress(int(churn_percentage))
        st.markdown("""
        **Recommended Retention Actions:**
        * Offer transition from *Month-to-Month* to a discounted *One-Year Contract*.
        * Set up automated tech outreach if they have Fiber optic without premium Tech Support.
        """)
    else:
        st.success(f"✅ **Low Churn Risk.** This customer has a **{100 - churn_percentage:.1f}%** probability of staying loyal.")
        st.progress(int(churn_percentage))


# To run the app: streamlit run TC-Churn/app.py
