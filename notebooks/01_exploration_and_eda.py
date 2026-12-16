
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# SECTION 1: DATASET LOADING
# ==========================================

data = pd.read_csv("dataset/crop_yield.csv")

print("\nFIRST 5 RECORDS:")
print(data.head())

print("\nDATASET INFORMATION:")
data.info()

print("\nDATASET SHAPE:", data.shape)

# ==========================================
# SECTION 2: DATA QUALITY ANALYSIS
# ==========================================

print("\nDUPLICATE RECORDS:", data.duplicated().sum())

print("\nUNIQUE VALUES:")
print(data.nunique())

print("\nMISSING VALUE SUMMARY:")
missing_summary = pd.DataFrame({
    "Missing Count": data.isnull().sum(),
    "Missing Percentage": (data.isnull().mean() * 100).round(2)
})
print(missing_summary)

print("\nYIELD STATISTICS:")
print(data["yield"].describe())

# ==========================================
# SECTION 3: OVERALL OUTLIER ANALYSIS
# ==========================================

yield_data = data["yield"].dropna()

Q1, Q3 = yield_data.quantile([0.25, 0.75])
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

overall_outliers = data[
    (data["yield"] < lower_bound) |
    (data["yield"] > upper_bound)
]

print("\nZERO YIELD RECORDS:", (yield_data == 0).sum())
print("NEGATIVE YIELD RECORDS:", (yield_data < 0).sum())
print("LOWER BOUND:", lower_bound)
print("UPPER BOUND:", upper_bound)
print("POTENTIAL OUTLIERS:", len(overall_outliers))

print("\nTOP 10 HIGHEST YIELD RECORDS:")
print(data.nlargest(10, "yield"))

plt.figure(figsize=(10, 5))
sns.histplot(yield_data, bins=50, kde=True)
plt.title("Overall Crop Yield Distribution")
plt.xlabel("Yield")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# ==========================================
# SECTION 4: CROP-WISE OUTLIER ANALYSIS
# ==========================================

crop_q1 = data.groupby("crop")["yield"].transform("quantile", q=0.25)
crop_q3 = data.groupby("crop")["yield"].transform("quantile", q=0.75)

crop_iqr = crop_q3 - crop_q1

crop_lower = crop_q1 - 1.5 * crop_iqr
crop_upper = crop_q3 + 1.5 * crop_iqr

crop_outlier_mask = (
    (data["yield"] < crop_lower) |
    (data["yield"] > crop_upper)
)

outlier_summary = data.groupby("crop").agg(
    total_records=("yield", "count")
)

outlier_summary["outlier_count"] = crop_outlier_mask.groupby(data["crop"]).sum()

outlier_summary["outlier_percentage"] = (
    outlier_summary["outlier_count"] /
    outlier_summary["total_records"] * 100
).round(2)

outlier_summary = outlier_summary.sort_values(
    "outlier_percentage", ascending=False
)

print("\nCROP-WISE OUTLIER ANALYSIS:")
print(outlier_summary.to_string())

print("\nTOTAL CROP-WISE OUTLIERS:", crop_outlier_mask.sum())

# ==========================================
# SECTION 5: OUTLIER INVESTIGATION
# ==========================================

outliers = data.loc[crop_outlier_mask].copy()

columns = [
    "state", "district", "crop", "year",
    "season", "area", "production", "yield"
]

print("\nTOP 15 CROP-WISE OUTLIERS:")
print(outliers.nlargest(15, "yield")[columns].to_string(index=False))

print("\nBOTTOM 15 CROP-WISE OUTLIERS:")
print(outliers.nsmallest(15, "yield")[columns].to_string(index=False))

# ==========================================
# SECTION 6: SEASON AND COCONUT ANALYSIS
# ==========================================

print("\nSEASON DISTRIBUTION:")
print(data["season"].value_counts())

print("\nYIELD STATISTICS BY SEASON:")
print(data.groupby("season")["yield"].describe().round(3))

coconut = data[data["crop"] == "Coconut"].copy()

print("\nCOCONUT YIELD STATISTICS:")
print(coconut["yield"].describe())
# ==========================================
# SECTION 7: COCONUT YEAR-WISE ANALYSIS
# ==========================================

print("\nCOCONUT YEAR-WISE YIELD:")
print(coconut.groupby("year")["yield"].agg(
    ["count", "mean", "median", "max"]
).round(3))

print("\nCOCONUT RECORDS ABOVE 10,000:")
print(coconut.loc[coconut["yield"] > 10000,
    ["state", "district", "year", "season", "area", "production", "yield"]
].to_string(index=False))
print("\nCOCONUT SEASON-WISE YIELD:")
print(coconut.groupby("season")["yield"].agg(
    ["count", "mean", "median", "max"]
).round(3))

# ==========================================
# SECTION 8: CROP COMPARISON AND COCONUT DATA CHECK
# ==========================================

crop_comparison = data.groupby("crop")["yield"].agg(
    ["count", "mean", "median", "max"]
)

print("\nTOP 15 CROPS BY MEDIAN YIELD:")
print(crop_comparison.sort_values("median", ascending=False).head(15))

coconut_2011 = coconut[coconut["year"] == "2011-12"]

print("\nCOCONUT RECORDS - 2011-12:")
print(coconut_2011[
    ["state", "district", "area", "production", "yield"]
].to_string(index=False))

# ==========================================
# SECTION 9: NUMERICAL DATA VALIDATION
# ==========================================

for col in ["area", "production", "yield"]:
    print(
        f"\n{col.upper()} - Negative: {(data[col] < 0).sum()}, "
        f"Zero: {(data[col] == 0).sum()}"
    )

invalid_area = data[data["area"] <= 0]

print("\nINVALID AREA RECORDS:")
print(invalid_area[
    ["state", "district", "crop", "area", "production", "yield"]
].to_string(index=False))

valid = data[
    data["area"].gt(0) &
    data["production"].notna() &
    data["yield"].notna()
]

mismatch = (
    valid["production"] / valid["area"] - valid["yield"]
).abs().gt(0.01)

print("\nYIELD MISMATCH COUNT:", mismatch.sum())

# ==========================================
# SECTION 10: MISSING VALUE ANALYSIS
# ==========================================

missing_records = data[data.isnull().any(axis=1)]

print("\nTOTAL RECORDS WITH MISSING VALUES:", len(missing_records))

print("\nMISSING RECORDS BY COLUMN:")
print(data.isnull().sum())

print("\nMISSING RECORDS BY CROP:")
print(
    missing_records.groupby("crop").size()
    .sort_values(ascending=False)
)

# ==========================================
# SECTION 11: MISSING RECORD INSPECTION
# ==========================================

print("\nRECORDS WITH MISSING YEAR:")
print(data.loc[data["year"].isna()].to_string(index=False))

print("\nRECORDS WITH MISSING AREA:")
print(data.loc[data["area"].isna()].to_string(index=False))

print("\nSAMPLE RECORDS WITH MISSING VALUES:")
print(missing_records.head(10).to_string(index=False))

# ==========================================
# SECTION 12: DATA CLEANING
# ==========================================

clean_df = data.dropna(subset=["yield", "year"]).copy()

# Remove invalid year labels
clean_df = clean_df[clean_df["year"] != "Year"].copy()

print("\nORIGINAL DATASET SHAPE:", data.shape)
print("CLEANED DATASET SHAPE:", clean_df.shape)

print("\nREMAINING MISSING VALUES:")
print(clean_df.isnull().sum())

clean_df.to_csv("dataset/crop_yield_cleaned.csv", index=False)
print("\nCLEANED DATASET SAVED SUCCESSFULLY!")

# ==========================================
# SECTION 13: CLEANED DATA VALIDATION
# ==========================================

print("\nCLEANED DATASET INFORMATION:")
clean_df.info()

print("\nDUPLICATE RECORDS:", clean_df.duplicated().sum())

print("\nSTATISTICAL SUMMARY:")
print(clean_df.describe())

# ==========================================
# SECTION 14: YIELD DISTRIBUTION
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

sns.histplot(clean_df["yield"], bins=50, kde=True, ax=axes[0])
axes[0].set(title="Crop Yield Distribution", xlabel="Yield")

sns.boxplot(x=clean_df["yield"], ax=axes[1])
axes[1].set(title="Crop Yield Boxplot", xlabel="Yield")

plt.tight_layout()
plt.show()

# ==========================================
# SECTION 15: LOG-TRANSFORMED YIELD
# ==========================================

log_yield = np.log1p(clean_df["yield"])

sns.histplot(log_yield, bins=50, kde=True)
plt.title("Log-Transformed Crop Yield Distribution")
plt.xlabel("Log(1 + Yield)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# ==========================================
# SECTION 16: CROP-WISE YIELD ANALYSIS
# ==========================================

crop_stats = clean_df.groupby("crop")["yield"].agg(
    ["count", "mean", "median", "min", "max"]
).sort_values("median", ascending=False)

print("\nTOP 15 CROPS BY MEDIAN YIELD:")
print(crop_stats.head(15))

sns.barplot(
    data=crop_stats.head(15).reset_index(),
    x="median", y="crop"
)
plt.title("Top 15 Crops by Median Yield")
plt.tight_layout()
plt.show()

# ==========================================
# SECTION 17: SEASON-WISE YIELD ANALYSIS
# ==========================================

season_stats = clean_df.groupby("season")["yield"].agg(
    ["count", "mean", "median", "min", "max"]
).sort_values("median", ascending=False)

print("\nSEASON-WISE YIELD STATISTICS:")
print(season_stats)

sns.barplot(
    x=season_stats.index,
    y=season_stats["median"]
)
plt.title("Season-wise Median Crop Yield")
plt.xlabel("Season")
plt.ylabel("Median Yield")
plt.tight_layout()
plt.show()

# ==========================================
# SECTION 18: YEAR-WISE YIELD ANALYSIS
# ==========================================

year_stats = clean_df.groupby("year")["yield"].agg(
    ["count", "mean", "median", "min", "max"]
).sort_index()

print("\nYEAR-WISE YIELD STATISTICS:")
print(year_stats)

sns.lineplot(
    x=year_stats.index,
    y=year_stats["median"],
    marker="o"
)
plt.title("Year-wise Median Crop Yield Trend")
plt.xlabel("Year")
plt.ylabel("Median Yield")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ==========================================
# SECTION 19: STATE-WISE YIELD ANALYSIS
# ==========================================

state_stats = clean_df.groupby("state")["yield"].agg(
    ["count", "mean", "median", "min", "max"]
).sort_values("median", ascending=False)

print("\nTOP 15 STATES BY MEDIAN YIELD:")
print(state_stats.head(15))

sns.barplot(
    data=state_stats.head(15).reset_index(),
    x="median", y="state"
)
plt.title("Top 15 States by Median Crop Yield")
plt.tight_layout()
plt.show()

# ==========================================
# SECTION 20: DISTRICT-WISE YIELD ANALYSIS
# ==========================================

district_stats = clean_df.groupby(
    ["state", "district"]
)["yield"].agg(
    ["count", "mean", "median", "min", "max"]
)

district_stats = district_stats[
    district_stats["count"] >= 30
].sort_values("median", ascending=False)

print("\nTOP 15 DISTRICTS BY MEDIAN YIELD:")
print(district_stats.head(15))

top_districts = district_stats.head(15).reset_index()
top_districts["District"] = (
    top_districts["district"] + ", " + top_districts["state"]
)

sns.barplot(
    data=top_districts,
    x="median", y="District"
)
plt.title("Top 15 Districts by Median Crop Yield")
plt.xlabel("Median Yield")
plt.ylabel("District")
plt.tight_layout()
plt.show()

# ==========================================
# SECTION 21: CROP-STATE YIELD ANALYSIS
# ==========================================

top_crops = clean_df["crop"].value_counts().head(10).index

crop_state_stats = (
    clean_df[clean_df["crop"].isin(top_crops)]
    .groupby(["crop", "state"])["yield"]
    .agg(["count", "median", "mean"])
)

crop_state_stats = crop_state_stats[
    crop_state_stats["count"] >= 20
]

print("\nTOP 5 STATES BY MEDIAN YIELD FOR EACH CROP:")

for crop in top_crops:
    if crop in crop_state_stats.index.get_level_values("crop"):
        print(f"\nCrop: {crop}")
        print(crop_state_stats.loc[crop].nlargest(5, "median"))

heatmap_data = crop_state_stats["median"].unstack()

sns.heatmap(
    heatmap_data,
    cmap="YlGnBu",
    linewidths=0.5
)
plt.title("Crop-wise Median Yield Across States")
plt.xlabel("State")
plt.ylabel("Crop")
plt.tight_layout()
plt.show() 
