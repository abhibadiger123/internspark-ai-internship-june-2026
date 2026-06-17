import pickle
import pandas as pd

print("🔄 Running Step 14: Launching Customer Churn Prediction Terminal...")

model_filename = 'churn_model_pipeline.pkl'
with open(model_filename, 'rb') as file:
    loaded_pipeline = pickle.load(file)

print("✅ Saved Model Pipeline Loaded Successfully!")
print("==================================================")
print("     CUSTOMER RISK ANALYSIS TERMINAL (LIVE)       ")
print("==================================================")

def get_user_input():
    print("\nPlease enter the customer details below:")

    gender = input("Gender (Male/Female): ").strip()
    partner = input("Has Partner? (Yes/No): ").strip()
    dependents = input("Has Dependents? (Yes/No): ").strip()
    phone_service = input("Has Phone Service? (Yes/No): ").strip()
    multiple_lines = input("Multiple Lines? (Yes/No/No phone service): ").strip()
    internet_service = input("Internet Service Type (DSL/Fiber optic/No): ").strip()
    online_security = input("Online Security? (Yes/No/No internet service): ").strip()
    online_backup = input("Online Backup? (Yes/No/No internet service): ").strip()
    device_protection = input("Device Protection? (Yes/No/No internet service): ").strip()
    tech_support = input("Tech Support? (Yes/No/No internet service): ").strip()
    streaming_tv = input("Streaming TV? (Yes/No/No internet service): ").strip()
    streaming_movies = input("Streaming Movies? (Yes/No/No internet service): ").strip()
    contract = input("Contract Type (Month-to-month/One year/Two year): ").strip()
    paperless_billing = input("Paperless Billing? (Yes/No): ").strip()
    payment_method = input("Payment Method (Electronic check/Mailed check/Bank transfer/Credit card): ").strip()

    senior_citizen = int(input("Is Senior Citizen? (1 for Yes, 0 for No): "))
    tenure = float(input("Tenure (Months with company): "))
    monthly_charges = float(input("Monthly Charges (e.g., 70.05): "))
    total_charges = float(input("Total Charges (e.g., 1400.10): "))

    raw_customer_data = pd.DataFrame([{
        'gender': gender,
        'SeniorCitizen': senior_citizen,
        'Partner': partner,
        'Dependents': dependents,
        'tenure': tenure,
        'PhoneService': phone_service,
        'MultipleLines': multiple_lines,
        'InternetService': internet_service,
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'DeviceProtection': device_protection,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies,
        'Contract': contract,
        'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_method,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges
    }])

    return raw_customer_data

try:
    single_customer = get_user_input()

    prediction = loaded_pipeline.predict(single_customer)[0]
    probability = loaded_pipeline.predict_proba(single_customer)[0][1]

    print("\n" + "=" * 40)
    print("🔮 AI RISK ANALYSIS RESULTS:")
    print("=" * 40)

    if prediction == 1:
        print(f"🚨 ALERT: This customer is highly likely to CHURN! (Risk Score: {probability:.2%})")
        print("💡 Action Recommendation: Dispatch a proactive retention discount offer immediately.")
    else:
        print(f"🍏 SAFE: This customer is likely to STAY. (Risk Score: {probability:.2%})")
        print("💡 Action Recommendation: Standard account maintenance.")

    print("=" * 40)

except Exception as e:
    print(f"\n❌ Input Formatting Error: {e}")