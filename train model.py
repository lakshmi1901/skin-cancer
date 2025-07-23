import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE
import joblib

# 1. Load dataset
df = pd.read_csv("skin_cancer_dataset.csv")

# 2. Convert Yes/No columns
yes_no_cols = ['Family_History', 'Itchiness', 'Bleeding', 'Asymmetry',
               'Border_Irregularity', 'Color_Variation', 'Evolution']
df[yes_no_cols] = df[yes_no_cols].replace({'Yes': 1, 'No': 0})

# 3. Drop missing rows
df.dropna(inplace=True)

# 4. One-hot encode categorical columns
cat_cols = ['Gender', 'Skin_Type', 'Sun_Exposure']
df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# 5. Encode target
le = LabelEncoder()
df['target'] = le.fit_transform(df['Skin_Cancer'])

# 6. Prepare features and target
X = df.drop(['Skin_Cancer', 'target'], axis=1)
y = df['target']

# 7. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 8. Handle imbalance
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

# 9. Standardize
scaler = StandardScaler()
X_train_bal = scaler.fit_transform(X_train_bal)

# 10. Train model
model = LogisticRegression(max_iter=500)
model.fit(X_train_bal, y_train_bal)

# 11. Save model, scaler, and columns
joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(X.columns.tolist(), "columns.pkl")

print("✅ Model, scaler, and columns saved successfully!")
