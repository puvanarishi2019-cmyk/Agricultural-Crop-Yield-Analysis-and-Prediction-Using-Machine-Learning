
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load cleaned dataset
df = pd.read_csv("dataset/crop_yield_cleaned.csv")

# Create output folder
os.makedirs("outputs", exist_ok=True)

# 1. Dataset dimensions
print("\n--- DATASET OVERVIEW ---")
print("Total Rows:", df.shape[0])
print("Total Columns:", df.shape[1])

# 2. Column information
print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

print("\n--- DATA TYPES ---")
print(df.dtypes)

# 3. Missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# 4. Duplicate records
print("\n--- DUPLICATE RECORDS ---")
print(df.duplicated().sum())

# 5. Statistical summary
print("\n--- STATISTICAL SUMMARY ---")
print(df.describe())

# Save statistical summary
df.describe().to_csv("outputs/statistical_summary.csv")

print("\nStatistical analysis completed!")

# STEP 3: CATEGORICAL DATA ANALYSIS

print("\n--- CATEGORICAL DATA ANALYSIS ---")

categorical_columns = [
    "state",
    "district",
    "crop",
    "year",
    "season"
]

for column in categorical_columns:

    print(f"\nUnique values in {column}:")
    print("Total:", df[column].nunique())

# State-wise record count
print("\n--- TOP 10 STATES ---")
print(df["state"].value_counts().head(10))

# Crop-wise record count
print("\n--- TOP 10 CROPS ---")
print(df["crop"].value_counts().head(10))

# Season-wise record count
print("\n--- SEASON DISTRIBUTION ---")
print(df["season"].value_counts())

# Year-wise record count
print("\n--- YEAR DISTRIBUTION ---")
print(df["year"].value_counts().sort_index())

# Save categorical analysis
with open("outputs/categorical_analysis.txt", "w") as file:

    for column in categorical_columns:
        file.write(f"\nUnique values in {column}:\n")
        file.write(str(df[column].nunique()))
        file.write("\n")

    file.write("\n\nSeason Distribution:\n")
    file.write(str(df["season"].value_counts()))

print("\nCategorical analysis completed!")

# STEP 4: DATA VISUALIZATION


os.makedirs("outputs/charts", exist_ok=True)

sns.set_theme(style="whitegrid")

# 1. Crop-wise median yield
crop_yield = (
    df.groupby("crop")["yield"]
    .median()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(12, 6))
crop_yield.plot(kind="bar")
plt.title("Top 10 Crops by Median Yield")
plt.xlabel("Crop")
plt.ylabel("Median Yield")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/charts/crop_yield.png")
plt.close()


# 2. Season-wise median yield
season_yield = df.groupby("season")["yield"].median()

plt.figure(figsize=(10, 6))
season_yield.plot(kind="bar")
plt.title("Season-wise Median Crop Yield")
plt.xlabel("Season")
plt.ylabel("Median Yield")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("outputs/charts/season_yield.png")
plt.close()


# 3. Year-wise median yield trend
year_yield = df.groupby("year")["yield"].median()

plt.figure(figsize=(12, 6))
year_yield.plot(kind="line", marker="o")
plt.title("Year-wise Median Crop Yield Trend")
plt.xlabel("Year")
plt.ylabel("Median Yield")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/charts/year_trend.png")
plt.close()


# 4. Yield distribution
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x="yield", bins=50, kde=True)
plt.title("Distribution of Crop Yield")
plt.xlabel("Yield")
plt.tight_layout()
plt.savefig("outputs/charts/yield_distribution.png")
plt.close()


# 5. Correlation heatmap
numeric_df = df.select_dtypes(include="number")
correlation = numeric_df.corr()

plt.figure(figsize=(8, 6))
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Between Numerical Variables")
plt.tight_layout()
plt.savefig("outputs/charts/correlation_heatmap.png")
plt.close()


# 6. State-wise median yield
state_yield = (
    df.groupby("state")["yield"]
    .median()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(12, 6))
state_yield.plot(kind="bar")
plt.title("Top 10 States by Median Crop Yield")
plt.xlabel("State")
plt.ylabel("Median Yield")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/charts/state_yield.png")
plt.close()


print("\nAll six visualizations generated successfully!")

# Additional visualization: Log-transformed yield distribution

plt.figure(figsize=(10, 6))

sns.histplot(
    np.log1p(df["yield"]),
    bins=40,
    kde=True
)

plt.title("Log-Transformed Crop Yield Distribution")
plt.xlabel("Log(1 + Yield)")
plt.ylabel("Count")

plt.tight_layout()

plt.savefig(
    "outputs/charts/log_yield_distribution.png"
)

plt.close()

print("Log-transformed distribution generated!")
