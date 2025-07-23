import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from imblearn.over_sampling import SMOTE

# Load and clean dataset
df = pd.read_csv("skin_cancer_dataset.csv")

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

# Evaluate
y_pred = model.predict(X_test)
print(f"\n✅ Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")

# Get input from user
def get_user_input():
    user_data = {}
    for col in ['Age', 'Mole_Count', 'Diameter_mm']:
        user_data[col] = float(input(f"{col}: "))

    for col in yes_no_cols:
        val = input(f"{col} (yes=1 / no=0): ").strip()
        user_data[col] = int(val)

    gender = input("Gender (Male/Female): ").strip().capitalize()
    user_data['Gender_Male'] = 1 if gender == 'Male' else 0

    skin = input("Skin_Type (Dry/Oily/Normal/Combination/Sensitive): ").strip().capitalize()
    for t in ['Combination', 'Dry', 'Normal', 'Oily', 'Sensitive']:
        user_data[f'Skin_Type_{t}'] = 1 if skin == t else 0

    sun = input("Sun_Exposure (High/Low/Moderate): ").strip().capitalize()
    for s in ['High', 'Low', 'Moderate']:
        user_data[f'Sun_Exposure_{s}'] = 1 if sun == s else 0

    return pd.DataFrame([user_data])

# Predict
user_df = get_user_input()
user_df = user_df.reindex(columns=X.columns, fill_value=0)
user_scaled = scaler.transform(user_df)
prediction = model.predict(user_scaled)[0]

# Output
print("\n🩺 Diagnosis:", "Skin Cancer Detected." if prediction == 1 else "No Skin Cancer.")
