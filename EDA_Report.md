# Exploratory Data Analysis (EDA) – Agricultural Crop Yield Dataset

## 1. Introduction

Exploratory Data Analysis (EDA) is the process of examining datasets to understand their structure, identify patterns, discover relationships and extract meaningful insights.

This project focuses on analyzing an agricultural crop yield dataset using Python. The analysis explores crop production, agricultural area, yield variations, seasonal patterns and yearly trends.

## 2. Project Objective

- Understand the structure and characteristics of agricultural data.
- Perform statistical analysis using Python.
- Identify patterns and trends across crops, states and seasons.
- Examine correlations between numerical variables.
- Generate meaningful visualizations.
- Present important findings through a structured report.

## 3. Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Visual Studio Code

## 4. Dataset Description

The dataset contains agricultural information collected across different states, districts, crops, years and seasons.

**Dataset Information:**
- Total Records: 173,066
- Total Columns: 8
- States: 33
- Districts: 646
- Crops: 50
- Years: 15
- Seasons: 6

### Dataset Columns

| Column | Description |
|---|---|
| state | Name of the state |
| district | Name of the district |
| crop | Crop name |
| year | Agricultural year |
| season | Crop-growing season |
| area | Cultivated area |
| production | Total crop production |
| yield | Crop yield |

## 5. Data Quality Assessment

The dataset was examined for missing values and duplicate records.

| Check | Result |
|---|---|
| Missing values | 0 |
| Duplicate records | 0 |
| Total records | 173,066 |
| Total columns | 8 |

No missing values or duplicate records were identified in the cleaned dataset.

## 6. Statistical Analysis

Descriptive statistics were calculated using Pandas.

Important observations:

- Mean crop yield: 18.51
- Median crop yield: 1.00
- Maximum crop yield: 24,414.68
- Mean cultivated area: 12,403.47
- Mean production: 223,027.9

The large difference between mean and median yield indicates a highly skewed distribution with extreme values.

## 7. Categorical Data Analysis

### State-wise Analysis

Uttar Pradesh has the highest number of records (23,303), followed by Madhya Pradesh (16,523).

### Crop-wise Analysis

Rice has the highest number of records (11,018), followed by Maize (9,851).

### Season-wise Analysis

- Kharif: 70,030 records
- Rabi: 47,821 records
- Whole year: 39,649 records
- Summer: 9,049 records
- Winter: 3,670 records
- Autumn: 2,847 records

Kharif has the highest number of records.

## 8. Data Visualization and Interpretation

### 8.1 Crop-wise Median Yield

![Crop-wise yield](outputs/charts/crop_yield.png)

Sugarcane has the highest median yield among the ten displayed crops, followed by Banana and Tapioca.

### 8.2 Season-wise Median Yield

![Season-wise yield](outputs/charts/season_yield.png)

Whole year has the highest median yield, while Kharif has the lowest median yield among the six seasons.

### 8.3 Year-wise Median Yield Trend

![Year-wise trend](outputs/charts/year_trend.png)

Median crop yield remains relatively stable across most years, with some fluctuations. The highest point appears in 2011–12.

### 8.4 Original Yield Distribution

![Yield distribution](outputs/charts/yield_distribution.png)

The yield distribution is highly positively skewed, with most observations concentrated at lower values and a small number of extreme high values.

### 8.5 Correlation Heatmap

![Correlation heatmap](outputs/charts/correlation_heatmap.png)

The correlation analysis revealed:

- Area and production: 0.03
- Production and yield: 0.52
- Area and yield: Approximately 0.00

Production and yield show a moderate positive correlation.

### 8.6 State-wise Median Yield

![State-wise yield](outputs/charts/state_yield.png)

Chandigarh has the highest median crop yield among the ten displayed states, followed by Andaman and Nicobar Islands and Kerala.

### 8.7 Log-Transformed Yield Distribution

![Log yield distribution](outputs/charts/log_yield_distribution.png)

The log-transformed distribution provides a clearer view of the concentration of lower yield values while compressing extreme values.

## 9. Key Findings

1. Sugarcane has the highest median yield among the top ten crops.
2. Chandigarh has the highest median yield among the top ten states.
3. Whole year crops have the highest median yield among the seasons.
4. Kharif has the highest number of agricultural records.
5. Production and yield have a moderate positive correlation.
6. Crop yield distribution is highly positively skewed.
7. Median crop yield remains relatively stable across most years.

These findings describe observed patterns and statistical associations, not proven causal relationships.

## 10. Conclusion

This Exploratory Data Analysis project provided insights into agricultural crop yield patterns using Python.

Statistical summaries, categorical analysis, visualizations and correlation analysis helped identify variations across crops, states, seasons and years.

The analysis demonstrated the importance of data exploration and visualization in understanding agricultural datasets.

Through this project, practical knowledge of Python libraries, statistical analysis, data interpretation and analytical thinking was developed.

## 11. Skills Gained

- Data exploration and preprocessing
- Statistical analysis
- Data visualization
- Correlation analysis
- Pattern and trend identification
- Data interpretation
- Report preparation