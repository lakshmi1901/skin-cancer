import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from imblearn.over_sampling import SMOTE

# Set page config
st.set_page_config(page_title="Skin Cancer Predictor", layout="centered")

st.title(" Skin Cancer Prediction App")
st.markdown("Fill in the details to estimate your risk of skin cancer.")

@st.cache_data
def load_model_data():
    df = pd.read_csv("skin_cancer_dataset.csv")

    yes_no_cols = ['Family_History', 'Itchiness', 'Bleeding', 'Asymmetry',
                   'Border_Irregularity', 'Color_Variation', 'Evolution']
    df[yes_no_cols] = df[yes_no_cols].replace({'Yes': 1, 'No': 0})

    df.dropna(inplace=True)

    cat_cols = ['Gender', 'Skin_Type', 'Sun_Exposure']
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    le = LabelEncoder()
    df['target'] = le.fit_transform(df['Skin_Cancer'])

    X = df.drop(['Skin_Cancer', 'target'], axis=1)
    y = df['target']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

    scaler = StandardScaler()
    X_train_bal = scaler.fit_transform(X_train_bal)
    X_test = scaler.transform(X_test)

    model = LogisticRegression(max_iter=500)
    model.fit(X_train_bal, y_train_bal)

    acc = accuracy_score(y_test, model.predict(X_test))

    return model, scaler, X.columns, acc

# Load model and other components
model, scaler, feature_cols, accuracy = load_model_data()

# Sidebar inputs
st.sidebar.header("Patient Information")

age = st.sidebar.slider("Age", 0, 100, 50)
moles = st.sidebar.slider("Mole Count", 0, 50, 3)
diameter = st.sidebar.slider("Diameter (mm)", 1, 20, 5)

gender = st.sidebar.radio("Gender", ['Male', 'Female'])
skin_type = st.sidebar.selectbox("Skin Type", ['Combination', 'Dry', 'Normal', 'Oily', 'Sensitive'])
sun_exposure = st.sidebar.radio("Sun Exposure", ['Low', 'Moderate', 'High'])

binary_questions = {
    "Family History": st.sidebar.radio("Family History of Cancer?", ['No', 'Yes']),
    "Itchiness": st.sidebar.radio("Itchiness Present?", ['No', 'Yes']),
    "Bleeding": st.sidebar.radio("Bleeding Present?", ['No', 'Yes']),
    "Asymmetry": st.sidebar.radio("Mole Asymmetry?", ['No', 'Yes']),
    "Border Irregularity": st.sidebar.radio("Border Irregular?", ['No', 'Yes']),
    "Color Variation": st.sidebar.radio("Color Variation in Mole?", ['No', 'Yes']),
    "Evolution": st.sidebar.radio("Evolution in Size/Shape?", ['No', 'Yes'])
}

# Create input dict
input_data = {
    'Age': age,
    'Mole_Count': moles,
    'Diameter_mm': diameter,
    'Family_History': 1 if binary_questions["Family History"] == 'Yes' else 0,
    'Itchiness': 1 if binary_questions["Itchiness"] == 'Yes' else 0,
    'Bleeding': 1 if binary_questions["Bleeding"] == 'Yes' else 0,
    'Asymmetry': 1 if binary_questions["Asymmetry"] == 'Yes' else 0,
    'Border_Irregularity': 1 if binary_questions["Border Irregularity"] == 'Yes' else 0,
    'Color_Variation': 1 if binary_questions["Color Variation"] == 'Yes' else 0,
    'Evolution': 1 if binary_questions["Evolution"] == 'Yes' else 0
}

# Handle encoded fields
input_data['Gender_Male'] = 1 if gender == 'Male' else 0

# Skin type encoding
for t in ['Combination', 'Dry', 'Normal', 'Oily', 'Sensitive']:
    input_data[f'Skin_Type_{t}'] = 1 if skin_type == t else 0

# Sun exposure encoding
for s in ['High', 'Low', 'Moderate']:
    input_data[f'Sun_Exposure_{s}'] = 1 if sun_exposure == s else 0

# Convert to DataFrame
input_df = pd.DataFrame([input_data])
input_df = input_df.reindex(columns=feature_cols, fill_value=0)
scaled_input = scaler.transform(input_df)

# Prediction
if st.button("Predict"):
    result = model.predict(scaled_input)[0]

    st.markdown("### Prediction Result:")
    if result == 1:
        st.error("Based on certain risk factors, you may have an increased risk of skin cancer. Please consult a dermatologist for screening and preventive measures.")
    else:
        st.success("Your risk of skin cancer appears low, but continue regular self-checks and sun protection.")
    st.markdown(f" Model Accuracy: **{accuracy * 100:.2f}%**")
