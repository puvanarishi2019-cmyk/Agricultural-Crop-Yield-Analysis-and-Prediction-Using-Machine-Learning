# 🌾 # Agricultural Crop Yield Analysis and Prediction Using Machine Learning

## 📌 Project Overview

Crop Yield Prediction is a machine learning-based project that analyzes historical agricultural data to estimate crop yield and classify yield levels.

The project uses supervised machine learning techniques to develop two predictive models:

1. **Regression Model:** Predicts numerical crop yield based on agricultural input features.
2. **Classification Model:** Classifies crop yield into three categories: Low, Medium, and High.

A Flask-based web application allows users to enter agricultural details and obtain both predictions.

## 🎯 Project Objectives

- Analyze historical agricultural data.
- Perform data cleaning and exploratory data analysis.
- Identify patterns and trends in crop yield.
- Develop regression models for numerical yield prediction.
- Develop classification models for yield categorization.
- Evaluate model performance using appropriate metrics.
- Integrate the trained models into a Flask web application.

## 📊 Dataset Description

The dataset contains historical agricultural information from India.

**Dataset source:** [India Agricultural Data – GitHub](https://github.com/k0rn/India_Agri_Data)

### Dataset Information

| Description | Details |
|---|---|
| Original records | 175,628 |
| Cleaned records | 173,066 |
| Features | 8 |
| States | 33 |
| Districts | 646 |
| Crops | 50 |
| Seasons | 6 |
| Time period | 1998–2012 |

### Dataset Features

| Feature | Description |
|---|---|
| state | Name of the state |
| district | Name of the district |
| crop | Type of crop |
| year | Agricultural year |
| season | Crop cultivation season |
| area | Cultivated area |
| production | Crop production |
| yield | Crop yield (target variable) |

**Note:** The original dataset contains production and yield. Production is excluded from the model input features to avoid target leakage because yield is calculated from production and area. Yield is reported in the dataset's units.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Model Saving:** Joblib
- **Web Framework:** Flask
- **Development Environment:** Visual Studio Code

## 🔍 Data Cleaning and Exploratory Data Analysis

The dataset was analyzed and cleaned before model development.

### Data Cleaning

- Checked missing values.
- Identified duplicate records.
- Examined zero and negative values.
- Inspected unusual yield values and potential outliers.
- Removed records with missing target values or invalid years.
- Prepared the cleaned dataset for model training.

The final cleaned dataset contains **173,066 records and 8 columns**, with no missing values or duplicate records.

### Exploratory Data Analysis (EDA)

The following analyses were performed:

- Crop distribution analysis.
- State and district distribution.
- Seasonal crop distribution.
- Yield distribution analysis.
- Crop-wise median yield comparison.
- Identification of unusual yield values.

EDA helped understand the distribution and characteristics of agricultural data before applying machine learning algorithms.

## ⚙️ Methodology

The project follows a supervised machine learning workflow.

### 1. Data Preparation

The input features selected for both models are:

- State
- District
- Crop
- Year
- Season
- Area

The target variable for regression is `yield`.

For classification, yield is converted into three categories:

- Low
- Medium
- High

The classification thresholds are calculated using the 25th and 75th percentiles of the training-period yield values.

### 2. Train-Test Split

A time-based split was used instead of random splitting to evaluate how well the models perform on later years.

| Dataset | Year Range | Records |
|---|---|---:|
| Training | 1998–2008 | 145,572 |
| Testing | 2009–2012 | 27,494 |

### 3. Feature Preprocessing

- One-Hot Encoding was applied to categorical features.
- Standard Scaling was applied to numerical features.
- The preprocessor was fitted only on training data and then applied to testing data.

### 4. Regression Model Development

Three regression algorithms were trained and compared:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

**Evaluation Metrics:**

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

### 5. Classification Model Development

Two classification algorithms were trained and compared:

- Decision Tree Classifier
- Random Forest Classifier

**Evaluation Metrics:**

- Accuracy
- Precision
- Recall
- F1-score

Additional evaluation techniques:

- Confusion Matrix
- Multiclass ROC Curve (One-vs-Rest)
- AUC
- Probability Threshold Analysis

## 📈 Model Evaluation and Results

### Regression Results

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 63.504 | 612.269 | 0.166 |
| Decision Tree | 27.160 | 534.230 | 0.365 |
| Random Forest | 26.357 | 529.501 | 0.376 |

**Selected Model: Random Forest Regressor**

Random Forest achieved the lowest MAE and RMSE and the highest R² score among the three regression models.

### Classification Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Decision Tree | 66.76% | 74.30% | 66.76% | 66.83% |
| Random Forest | 75.85% | 76.72% | 75.85% | 75.84% |

**Selected Model: Random Forest Classifier**

Random Forest achieved better overall classification performance compared with the Decision Tree classifier.

### Classification Visualizations

The project includes the following evaluation visualizations:

**Confusion Matrix**

![Confusion Matrix](models/confusion_matrix.png)

**Multiclass ROC Curve**

![ROC Curve](models/roc_curve.png)

### Threshold Analysis

Threshold analysis was performed for the High yield category using different probability thresholds.

| Threshold | Precision | Recall |
|---|---:|---:|
| 0.30 | 65.4% | 89.6% |
| 0.40 | 80.3% | 75.7% |
| 0.50 | 89.6% | 65.1% |
| 0.60 | 94.6% | 42.0% |
| 0.70 | 98.4% | 22.4% |

The analysis demonstrates the trade-off between precision and recall when changing the classification probability threshold.

## 🌐 Flask Web Application

The trained regression and classification models are integrated into a Flask-based web application.

### Application Features

- Accepts agricultural input details.
- Predicts numerical crop yield.
- Classifies yield into Low, Medium, or High.
- Displays both prediction results on a single webpage.

### Input Parameters

- State
- District
- Crop
- Year
- Season
- Area

### Sample Prediction

| Input | Value |
|---|---|
| State | TAMIL NADU |
| District | MADURAI |
| Crop | Rice |
| Year | 2009 |
| Season | Whole Year |
| Area | 50,986 |

**Sample Output:**

- Predicted Crop Yield: 4.128
- Predicted Yield Category: High

This is an example prediction from the trained models, not a guarantee of actual future yield.

## 📁 Project Structure

```text
Crop-Yield-Prediction/
│
├── dataset/
│   ├── crop_yield.csv
│   └── crop_yield_cleaned.csv
│
├── notebooks/
│   ├── 01_exploration_and_eda.py
│   ├── 02_model_preparation.py
│   └── 03_classification.py
│
├── models/
│   ├── crop_yield_model.pkl
│   ├── crop_yield_classifier.pkl
│   ├── confusion_matrix.png
│   └── roc_curve.png
│
├── templates/
│   └── index.html
│
├── app.py
├── requirements.txt
└── README.md
```

## 🚀 How to Run the Project

### 1. Clone the Repository

```bash
git clone <your-github-repository-url>
```

### 2. Navigate to the Project Folder

```bash
cd Crop-Yield-Prediction
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows Git Bash:

```bash
source venv/Scripts/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Flask Application

```bash
python app.py
```

### 7. Open in Browser

```text
http://127.0.0.1:5000
```

Enter the agricultural details to obtain crop yield predictions.

## ⚠️ Limitations

- Predictions are based on historical data from 1998–2012.
- Model performance may vary for newer agricultural conditions.
- Yield categories are based on dataset-derived thresholds and are not universal agricultural standards.
- The regression model has limited explanatory performance, so its predictions should be interpreted with caution.
- The dataset does not include all possible factors affecting crop yield, such as weather, soil properties, and irrigation conditions.

## 🔮 Future Enhancements

- Include weather and rainfall information.
- Incorporate soil characteristics and irrigation data.
- Explore additional machine learning algorithms.
- Improve prediction performance through feature engineering and hyperparameter tuning.
- Develop a more interactive and user-friendly dashboard.
- Evaluate the models on more recent agricultural datasets.
## 📊 Extended Exploratory Data Analysis (EDA)

An additional detailed EDA was performed to explore agricultural patterns and relationships in the cleaned dataset.

### Statistical Analysis
- Descriptive statistical summaries.
- Missing value and duplicate checks.
- Categorical data analysis.
- Crop, state, season and year distributions.

### Data Visualizations

Seven visualizations were generated:

1. Crop-wise Median Yield
2. Season-wise Median Yield
3. Year-wise Median Yield Trend
4. Yield Distribution
5. Correlation Heatmap
6. State-wise Median Yield
7. Log-Transformed Yield Distribution

### Key Findings

- Sugarcane recorded the highest median yield among the top ten crops.
- Whole year crops showed the highest median yield among seasons.
- Production and yield showed a moderate positive correlation (0.52).
- Yield distribution was highly positively skewed.
- Median yield remained relatively stable across most years.

### Detailed EDA Report

For the complete analysis, visualizations and interpretations, see [EDA_Report.md](EDA_Report.md).

## 👩‍💻 Author

**Developed as a Machine Learning Internship Project.**

---

*This project demonstrates data analysis, supervised machine learning, model evaluation, and Flask application development using Python.*