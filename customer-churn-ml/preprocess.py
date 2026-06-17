import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def clean_my_data(filepath):
    df = pd.read_csv(filepath)

    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])

    if df['Churn'].dtype == 'object':
        df['Churn'] = df['Churn'].str.strip()

    df['Churn'] = df['Churn'].replace({'Yes': 1, 'No': 0}).astype(int)

    for col in ['tenure', 'MonthlyCharges', 'TotalCharges']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)

    return df

def get_preprocessor_pipeline():
    cat_features = [
        'gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
        'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
        'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
        'PaperlessBilling', 'PaymentMethod'
    ]

    num_features = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges']

    preprocessor = ColumnTransformer(
        transformers=[
            ('text_converter', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_features),
            ('number_scaler', StandardScaler(), num_features)
        ]
    )

    return preprocessor