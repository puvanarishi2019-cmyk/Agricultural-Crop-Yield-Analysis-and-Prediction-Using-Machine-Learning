
# ==========================================
# SECTION 1: IMPORT LIBRARIES AND LOAD DATA
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Load cleaned dataset
df = pd.read_csv("dataset/crop_yield_cleaned.csv")

print("Dataset Shape:", df.shape)

# Convert year into starting year
df["year"] = df["year"].astype(str).str[:4].astype(int)

# Calculate classification thresholds using training data only
train_data = df[df["year"] <= 2008]

low_threshold = train_data["yield"].quantile(0.25)
high_threshold = train_data["yield"].quantile(0.75)

print("\nClassification Thresholds:")
print("Low:", low_threshold)
print("High:", high_threshold)

# Create yield categories
df["yield_category"] = pd.cut(
    df["yield"],
    bins=[-np.inf, low_threshold, high_threshold, np.inf],
    labels=["Low", "Medium", "High"],
    include_lowest=True
)

print("\nYield Category Distribution:")
print(df["yield_category"].value_counts())

# ==========================================
# SECTION 2: FEATURE SELECTION AND SPLITTING
# ==========================================

# Select input features
features = ["state", "district", "crop", "year", "season", "area"]

X = df[features].copy()
y = df["yield_category"].astype(str)

# Time-based train-test split
X_train = X[X["year"] <= 2008]
X_test = X[X["year"] > 2008]

y_train = y.loc[X_train.index]
y_test = y.loc[X_test.index]

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

print("\nTraining Category Distribution:")
print(y_train.value_counts())

print("\nTesting Category Distribution:")
print(y_test.value_counts())

# ==========================================
# SECTION 3: FEATURE PREPROCESSING
# ==========================================

categorical_features = ["state", "district", "crop", "season"]
numerical_features = ["year", "area"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", StandardScaler(), numerical_features)
    ]
)

# Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform testing data
X_test_processed = preprocessor.transform(X_test)

print("\nPreprocessing Completed!")
print("Processed Training Shape:", X_train_processed.shape)
print("Processed Testing Shape:", X_test_processed.shape)

# ==========================================
# SECTION 4: TRAIN CLASSIFICATION MODELS
# ==========================================

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

models = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=20,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=5,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42
    )
}

trained_models = {}

for name, model in models.items():
    print(f"\nTraining {name}...")

    model.fit(X_train_processed, y_train)

    trained_models[name] = model

    print(f"{name} training completed!")

print("\nAll classification models trained successfully!")

# ==========================================
# SECTION 5: MODEL EVALUATION
# ==========================================

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

results = []

for name, model in trained_models.items():

    predictions = model.predict(X_test_processed)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, average="weighted", zero_division=0
    )
    recall = recall_score(
        y_test, predictions, average="weighted", zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, average="weighted", zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print(f"\n{name} Classification Report:")
    print(classification_report(y_test, predictions, zero_division=0))

results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON:")
print(results_df.to_string(index=False))

# ==========================================
# SECTION 6: CONFUSION MATRIX
# ==========================================

from sklearn.metrics import ConfusionMatrixDisplay

# Select the best model based on weighted F1-score
best_model_name = results_df.loc[
    results_df["F1 Score"].idxmax(), "Model"
]

best_model = trained_models[best_model_name]

print("\nBest Classification Model:", best_model_name)

# Generate predictions
best_predictions = best_model.predict(X_test_processed)

# Plot confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_test,
    best_predictions,
    labels=["Low", "Medium", "High"],
    cmap="Greens"
)

plt.title(f"Confusion Matrix - {best_model_name}")
plt.tight_layout()
plt.savefig("models/confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.show()

# ==========================================
# SECTION 7: MULTICLASS ROC CURVE
# ==========================================

from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc

# Get predicted probabilities
y_prob = best_model.predict_proba(X_test_processed)

# Convert categories into binary format
class_labels = best_model.classes_
y_test_binary = label_binarize(
    y_test,
    classes=class_labels
)

plt.figure(figsize=(8, 6))

for i, class_name in enumerate(class_labels):

    fpr, tpr, thresholds = roc_curve(
        y_test_binary[:, i],
        y_prob[:, i]
    )

    roc_auc = auc(fpr, tpr)

    plt.plot(
        fpr,
        tpr,
        label=f"{class_name} (AUC = {roc_auc:.3f})"
    )

plt.plot([0, 1], [0, 1], "k--", label="Random Guess")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title(f"Multiclass ROC Curve - {best_model_name}")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("models/roc_curve.png", dpi=300, bbox_inches="tight")
plt.show()

# ==========================================
# SECTION 8: THRESHOLD ANALYSIS
# ==========================================

from sklearn.metrics import confusion_matrix

# Identify the High category probability
high_index = list(best_model.classes_).index("High")
high_probabilities = y_prob[:, high_index]

# Actual High vs Not High
actual_high = (y_test == "High").astype(int)

thresholds_to_test = [0.30, 0.40, 0.50, 0.60, 0.70]

print("\nHIGH CATEGORY THRESHOLD ANALYSIS")

for threshold in thresholds_to_test:

    predicted_high = (high_probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        actual_high,
        predicted_high,
        labels=[0, 1]
    ).ravel()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0

    print(f"\nThreshold: {threshold}")
    print("True Positives:", tp)
    print("False Positives:", fp)
    print("False Negatives:", fn)
    print("True Negatives:", tn)
    print("Precision:", round(precision, 3))
    print("Recall:", round(recall, 3))

# ==========================================
# SECTION 9: SAVE CLASSIFICATION MODEL
# ==========================================

import joblib
import os

os.makedirs("models", exist_ok=True)

classification_pipeline = {
    "preprocessor": preprocessor,
    "model": best_model,
    "low_threshold": low_threshold,
    "high_threshold": high_threshold
}

joblib.dump(
    classification_pipeline,
    "models/crop_yield_classifier.pkl"
)

print("\nClassification model saved successfully!")
print("File: models/crop_yield_classifier.pkl")
