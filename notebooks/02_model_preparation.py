
import pandas as pd
import numpy as np
import joblib
import os

# ==========================================
# SECTION 1: LOAD CLEANED DATASET
# ==========================================

data = pd.read_csv("dataset/crop_yield_cleaned.csv")

print("DATASET SHAPE:", data.shape)

print("\nFIRST 5 RECORDS:")
print(data.head())

print("\nDATASET INFORMATION:")
data.info()
# ==========================================
# SECTION 2: SEPARATE FEATURES AND TARGET
# ==========================================

X = data[["state", "district", "crop", "year", "season", "area"]]
y = data["yield"]

print("\nFEATURES SHAPE:", X.shape)
print("TARGET SHAPE:", y.shape)
# ==========================================
# SECTION 3: YEAR FEATURE ENGINEERING
# ==========================================

X = X.copy()
X["year"] = X["year"].str[:4].astype(int)

print("\nUPDATED YEAR VALUES:")
print(X["year"].head())
print("\nYEAR DATA TYPE:", X["year"].dtype)
# ==========================================
# SECTION 4: TIME-BASED TRAIN-TEST SPLIT
# ==========================================

split_year = X["year"].quantile(0.8)

X_train = X[X["year"] <= split_year]
X_test = X[X["year"] > split_year]

y_train = y.loc[X_train.index]
y_test = y.loc[X_test.index]

print("SPLIT YEAR:", split_year)
print("TRAINING DATA:", X_train.shape)
print("TESTING DATA:", X_test.shape)
print("TRAINING YEARS:", X_train["year"].min(), "-", X_train["year"].max())
print("TESTING YEARS:", X_test["year"].min(), "-", X_test["year"].max())
# ==========================================
# SECTION 5: FEATURE ENCODING
# ==========================================

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

categorical_features = ["state", "district", "crop", "season"]
numerical_features = ["year", "area"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", StandardScaler(), numerical_features)
    ]
)

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("\nPROCESSED TRAINING SHAPE:", X_train_processed.shape)
print("PROCESSED TESTING SHAPE:", X_test_processed.shape)

# ==========================================
# SECTION 6: MODEL TRAINING
# ==========================================

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(
        max_depth=20, min_samples_leaf=5, random_state=42
    ),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, max_depth=20,
        min_samples_leaf=5, n_jobs=-1, random_state=42
    )
}

for name, model in models.items():
    model.fit(X_train_processed, y_train)
    print(f"{name} training completed.")
# ==========================================
# SECTION 7: MODEL EVALUATION
# ==========================================

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

results = []

for name, model in models.items():
    predictions = model.predict(X_test_processed)

    results.append({
        "Model": name,
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "R2 Score": r2_score(y_test, predictions)
    })

results_df = pd.DataFrame(results).sort_values("RMSE")

print("\nMODEL PERFORMANCE COMPARISON:")
print(results_df.to_string(index=False))
# ==========================================
# SECTION 8: FINAL ERROR ANALYSIS
# ==========================================

best_model = models["Random Forest"]
final_predictions = best_model.predict(X_test_processed)

errors = np.abs(y_test - final_predictions)

print("\nFINAL MODEL ERROR ANALYSIS:")
print(errors.describe(percentiles=[0.50, 0.90, 0.95, 0.99]).round(3))

print("\nACTUAL VS PREDICTED SAMPLE:")
print(pd.DataFrame({
    "Actual": y_test.head(10).values,
    "Predicted": final_predictions[:10]
}).round(3))
# ==========================================
# SECTION 9: SAVE FINAL MODEL
# ==========================================

import joblib
import os

os.makedirs("models", exist_ok=True)

final_pipeline = {
    "preprocessor": preprocessor,
    "model": best_model
}

joblib.dump(final_pipeline, "models/crop_yield_model.pkl")

print("\nMODEL SAVED SUCCESSFULLY!")

    # ==========================================
# SECTION 11: LOG TRANSFORMATION EXPERIMENT
# ==========================================

from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

log_model = DecisionTreeRegressor(
    max_depth=20,
    min_samples_leaf=5,
    random_state=42
)

log_model.fit(X_train_processed, np.log1p(y_train))

log_predictions = np.expm1(log_model.predict(X_test_processed))

print("\nLOG TRANSFORMED MODEL PERFORMANCE:")
print("MAE:", round(mean_absolute_error(y_test, log_predictions), 3))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, log_predictions)), 3))
print("R2 Score:", round(r2_score(y_test, log_predictions), 4))