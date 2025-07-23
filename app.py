from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from imblearn.over_sampling import SMOTE

# Load and clean dataset
df = pd.read_csv("data/skin_cancer_dataset.csv")

# Convert Yes/No to 1/0
yes_no_cols = ['Family_History', 'Itchiness', 'Bleeding', 'Asymmetry',
               'Border_Irregularity', 'Color_Variation', 'Evolution']
df[yes_no_cols] = df[yes_no_cols].replace({'Yes': 1, 'No': 0})

# Drop missing rows
df.dropna(inplace=True)

# Encode categorical features
cat_cols = ['Gender', 'Skin_Type', 'Sun_Exposure']
df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# Label encode target
le = LabelEncoder()
df['target'] = le.fit_transform(df['Skin_Cancer'])

# Prepare features and target
X = df.drop(['Skin_Cancer', 'target'], axis=1)
y = df['target']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Handle imbalance
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

# Standardize
scaler = StandardScaler()
X_train_bal = scaler.fit_transform(X_train_bal)
X_test = scaler.transform(X_test)

# Train model
model = LogisticRegression(max_iter=500)
model.fit(X_train_bal, y_train_bal)

# Flask app
app = Flask(__name__)

@app.route('/')
def home():
    return jsonify({"message": "Skin Cancer Detection API Running!"})

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json  # JSON input
    user_df = pd.DataFrame([data])
    user_df = user_df.reindex(columns=X.columns, fill_value=0)
    user_scaled = scaler.transform(user_df)
    prediction = model.predict(user_scaled)[0]
    return jsonify({
        "diagnosis": "Skin Cancer Detected." if prediction == 1 else "No Skin Cancer."
    })

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000)
