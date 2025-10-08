import pandas as pd
import numpy as np
import json
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sqlalchemy import create_engine
from dotenv import load_dotenv

# ==============================
# Load dataset
# ==============================
df = pd.read_csv("data/Placement_data_full_class.csv")

# Encode target column
TARGET = "status"
label_map = {"Not Placed": 0, "Placed": 1}
df[TARGET] = df[TARGET].map(label_map)

# Drop unnecessary columns
drop_cols = [c for c in ["sl_no", "salary"] if c in df.columns]
X = df.drop(columns=drop_cols + [TARGET])
y = df[TARGET]

# ==============================
# Train/Test Split
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ==============================
# Preprocessing Pipeline
# ==============================
num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", num_pipe, num_cols),
    ("cat", cat_pipe, cat_cols)
])

# ==============================
# Models to Train
# ==============================
models = {
    "logistic_regression": LogisticRegression(max_iter=1000),
    "decision_tree": DecisionTreeClassifier(random_state=42),
    "random_forest": RandomForestClassifier(random_state=42),
    "svm": SVC(probability=True, random_state=42),
    "gradient_boosting": GradientBoostingClassifier(random_state=42),
}

results = {}

# ==============================
# Train & Evaluate
# ==============================
for name, model in models.items():
    print(f"\n=== Training {name} ===")
    clf = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    print("Accuracy:", round(acc, 3))
    print("ROC-AUC:", round(roc_auc, 3))
    print("Classification Report:\n", classification_report(y_test, y_pred))

    # Save model
    joblib.dump(clf, f"models/{name}.joblib")
    with open(f"models/{name}_metrics.json", "w") as f:
        json.dump({"accuracy": acc, "roc_auc": roc_auc}, f)

    results[name] = {"accuracy": acc, "roc_auc": roc_auc}

print("\n✅ All models trained. Metrics saved in 'models/' folder.")
print("Summary of results:", results)

# ==============================
# Placement Probabilities (Logistic Regression)
# ==============================
best_model = joblib.load("models/logistic_regression.joblib")
df["placement_probability"] = best_model.predict_proba(X)[:, 1]
df["predicted_status"] = (df["placement_probability"] >= 0.5).astype(int)

output_path = "data/placement_with_probabilities.csv"
df.to_csv(output_path, index=False)

print(f"\n✅ Placement probabilities saved to {output_path}")

print("\nSample predictions with probabilities:")
print(df[["gender", "ssc_p", "degree_p", "mba_p", "workex", 
          "placement_probability", "predicted_status"]].head(10))

print("\nCounts of Predicted Placement Status:")
print(df["predicted_status"].value_counts())







