# Employee Attrition Prediction (HR Analytics + Machine Learning)

This project builds a machine learning pipeline to analyze employee attrition patterns and predict which employees are likely to leave an organization.

## Problem Statement
Employee attrition is a major challenge for organizations. HR teams want to identify employees at risk of leaving so that proactive retention strategies can be applied.

This project analyzes HR data and builds predictive models to estimate attrition risk.

## Dataset
IBM HR Analytics Employee Attrition Dataset.

Key attributes include:
- Age
- JobRole
- MonthlyIncome
- DistanceFromHome
- YearsAtCompany
- OverTime
- TotalWorkingYears

Target variable: **Attrition (Yes/No)**

## Project Workflow
1. Data Loading
2. Exploratory Data Analysis (EDA)
3. Data Visualization
4. Feature Engineering
5. Machine Learning Model Training
6. Model Evaluation
7. Feature Importance Analysis
8. Model Saving and Prediction Script

## Models Used
- Logistic Regression
- Random Forest
- XGBoost

## Key Insights
- Employees working overtime have significantly higher attrition.
- Sales roles show higher attrition compared to other departments.
- Lower monthly income and shorter tenure correlate with higher attrition risk.

## Project Structure
employee_attrition_ml
│
├── data
├── src
│ ├── data_loader.py
│ ├── eda.py
│ ├── visualize.py
│ └── train_model.py
│
├── models
│ ├── attrition_model.pkl
│ └── model_features.pkl
│
├── main.py
├── predict.py
├── requirements.txt
└── README.md


## How to Run

i)Install dependencies:

pip install -r requirements.txt


ii)Run the training pipeline:

python main.py


iii)Run prediction for a sample employee:

python predict.py


## Technologies Used
- Python
- Pandas
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn