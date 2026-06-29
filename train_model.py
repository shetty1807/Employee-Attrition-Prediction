import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score

# -------------------------------
# LOAD DATA
# -------------------------------
df = pd.read_csv("data/HR_Employee_Attrition.csv")

# Target encoding
df["Attrition"] = df["Attrition"].map({"Yes": 1, "No": 0})

# Drop useless columns
df.drop(columns=["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"], inplace=True)

# Feature Engineering
df["IncomePerYear"] = df["MonthlyIncome"] * 12
df["YearsRatio"] = df["YearsAtCompany"] / (df["TotalWorkingYears"] + 1)
df["PromotionGap"] = df["YearsSinceLastPromotion"]

# One-hot encoding
df = pd.get_dummies(df, drop_first=True)

X = df.drop("Attrition", axis=1)
y = df["Attrition"]

# Save columns
joblib.dump(X.columns.tolist(), "saved_models/model_columns.pkl")

# -------------------------------
# SPLIT
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# -------------------------------
# CLASS WEIGHT BEFORE SMOTE
# -------------------------------

negative = (y_train == 0).sum()
positive = (y_train == 1).sum()

scale_pos_weight = negative / positive

print("Scale Pos Weight:", scale_pos_weight)

# -------------------------------
# SMOTE
# -------------------------------

smote = SMOTE(random_state=42)

X_train, y_train = smote.fit_resample(X_train, y_train)
# -------------------------------
# SCALING
# -------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

joblib.dump(scaler, "saved_models/scaler.pkl")

# -------------------------------
# MODEL
# -------------------------------
model = XGBClassifier(
    n_estimators=700,
    max_depth=6,
    learning_rate=0.02,
    subsample=0.85,
    colsample_bytree=0.85,
    gamma=0.2,
    min_child_weight=2,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    eval_metric="logloss"
)

model.fit(X_train, y_train)

# -------------------------------
# THRESHOLD TUNING
# -------------------------------
y_prob = model.predict_proba(X_test)[:, 1]

best_f1 = 0
best_threshold = 0.3

for t in np.arange(0.2, 0.5, 0.01):
    y_pred_temp = (y_prob > t).astype(int)
    f1 = f1_score(y_test, y_pred_temp)
    if f1 > best_f1:
        best_f1 = f1
        best_threshold = t

print("Best Threshold:", best_threshold)
joblib.dump(best_threshold, "saved_models/best_threshold.pkl")

y_pred = (y_prob > best_threshold).astype(int)

# -------------------------------
# METRICS
# -------------------------------
# -------------------------------
# METRICS
# -------------------------------

report = classification_report(y_test, y_pred, output_dict=True)

print(classification_report(y_test, y_pred))

conf_matrix = confusion_matrix(y_test, y_pred)

auc = roc_auc_score(y_test, y_prob)

print("ROC-AUC Score:", auc)

metrics = {
    "accuracy": report["accuracy"],
    "precision": report["1"]["precision"],
    "recall": report["1"]["recall"],
    "f1_score": report["1"]["f1-score"],
    "roc_auc": auc
}

joblib.dump(metrics, "saved_models/model_metrics.pkl")
np.save("saved_models/conf_matrix.npy", conf_matrix)

# Save model
joblib.dump(model, "saved_models/xgb_attrition_model.pkl")

print("\n✅ Training Completed")
