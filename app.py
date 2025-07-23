from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

app = Flask(__name__)

# Load pre-trained model and scaler (save these after training)
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
X_columns = joblib.load("X_columns.pkl")

@app.route('/')
def home():
    return {"message": "Skin Cancer Detection API Running!"}

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json  # Expecting JSON input
        user_df = pd.DataFrame([data])
        user_df = user_df.reindex(columns=X_columns, fill_value=0)

        user_scaled = scaler.transform(user_df)
        prediction = model.predict(user_scaled)[0]

        result = "Skin Cancer Detected" if prediction == 1 else "No Skin Cancer"
        return jsonify({"diagnosis": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)

