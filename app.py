from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
import joblib

app = Flask(__name__)

# Load model and scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")  # saved list of feature columns

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict_api():
    data = request.get_json(force=True)
    df = pd.DataFrame([data]).reindex(columns=columns, fill_value=0)
    df_scaled = scaler.transform(df)
    prediction = model.predict(df_scaled)[0]
    return jsonify({"diagnosis": "Skin Cancer Detected" if prediction == 1 else "No Skin Cancer"})

@app.route('/predict_form', methods=['POST'])
def predict_form():
    # Extract form data
    form_data = request.form.to_dict()

    # Convert Yes/No and categorical inputs to numeric columns
    user_data = {
        'Age': float(form_data['Age']),
        'Mole_Count': float(form_data['Mole_Count']),
        'Diameter_mm': float(form_data['Diameter_mm']),
        'Family_History': int(form_data['Family_History']),
        'Itchiness': int(form_data['Itchiness']),
        'Bleeding': int(form_data['Bleeding']),
        'Asymmetry': int(form_data['Asymmetry']),
        'Border_Irregularity': int(form_data['Border_Irregularity']),
        'Color_Variation': int(form_data['Color_Variation']),
        'Evolution': int(form_data['Evolution']),
        'Gender_Male': 1 if form_data['Gender'] == 'Male' else 0,
        'Skin_Type_Combination': 1 if form_data['Skin_Type'] == 'Combination' else 0,
        'Skin_Type_Dry': 1 if form_data['Skin_Type'] == 'Dry' else 0,
        'Skin_Type_Normal': 1 if form_data['Skin_Type'] == 'Normal' else 0,
        'Skin_Type_Oily': 1 if form_data['Skin_Type'] == 'Oily' else 0,
        'Skin_Type_Sensitive': 1 if form_data['Skin_Type'] == 'Sensitive' else 0,
        'Sun_Exposure_High': 1 if form_data['Sun_Exposure'] == 'High' else 0,
        'Sun_Exposure_Low': 1 if form_data['Sun_Exposure'] == 'Low' else 0,
        'Sun_Exposure_Moderate': 1 if form_data['Sun_Exposure'] == 'Moderate' else 0
    }

    df = pd.DataFrame([user_data]).reindex(columns=columns, fill_value=0)
    df_scaled = scaler.transform(df)
    prediction = model.predict(df_scaled)[0]

    result = "Skin Cancer Detected" if prediction == 1 else "No Skin Cancer"
    return f"<h2>Prediction Result: {result}</h2>"

if __name__ == "__main__":
    app.run(debug=True)
