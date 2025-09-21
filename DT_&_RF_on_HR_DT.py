# -*- coding: utf-8 -*-
"""
Created on Fri Aug  8 21:39:03 2025

@author: vishal
"""

# =============================================================================
# Business Problem
# =============================================================================
'''
In the recruitment domain, HR faces the challenge of predicting if the
candidate is faking their salary or not. For example, a candidate claims to have
5 years of experience and earns 70,000 per month working as a regional manager.
The candidate expects more money than his previous CTC. We need a way to verify
their claims (is 70,000 a month working as a regional manager with an experience
of 5 years a genuine claim or does he/she make less than that?) Build a Decision
Tree and Random Forest model with monthly income as the target variable. 
'''
# =============================================================================
# Busniess Objective
# =============================================================================
'''
Verify the Monthly Income of the Employee based on this experiance and post in
the company, and verify he/ she deserved it or less/ more.
'''
# =============================================================================
# Business Constraints
# =============================================================================
'''
employee must have rquired salary
employee are fit in port criteria
'''

# =============================================================================
# Data Injection
# =============================================================================
import pandas as pd
hr = pd.read_csv('HR_DT.csv')
hr.head()

# =============================================================================
# Data Dictionary
# =============================================================================

# | Feature Name               | Type                     | Discription                                      | Relevance |
# |----------------------------|--------------------------|--------------------------------------------------|-----------|
# | Position of the employee   | Qualitative, Ordinal     | it represents the postion of employee in company | Relevant  |
# | Experirnce                 | Quantitative, Continuous | represents the experience of the employee        | Relevant  |
# | monthly income of employee | Quantitative, Descrete   | it is monthly income of employee                 | Relevant  |

# =============================================================================
# Data Cleaning
# =============================================================================

# Rename Columns names of dataframe
hr.columns=['pos', 'exp', 'inc']

# Null Values
hr.isna().sum()
# pos    0
# exp    0
# inc    0
'''There is no Null Values in the dataset'''

# Duplicate Values
hr.duplicated().sum()
# 38
'''There are 38 Duplicate Values in dataset'''

# remove Duplicates
hr = hr.drop_duplicates()
'''Now there is no Duplicate Values in the dataset'''

# wrong value in Postion Column
# there should be no number rather than position
hr.pos.value_counts()
'''There is no value rather than position in company'''

# negative value in expeirence and monthly income
(hr[hr.exp<=0]).sum()
(hr[hr.inc<=0]).sum()
'''There are no wrong value in Experience and Monthly Income'''

# =============================================================================
# EDA (Exploratory Data Analysis)
# =============================================================================

import seaborn as sns
import matplotlib.pyplot as plt

hr.describe()
#               exp            inc
# count  158.000000     158.000000
# mean     5.012025   73376.063291
# std      2.790438   26800.254391
# min      1.000000   37731.000000
# 25%      3.000000   55794.000000
# 50%      4.050000   63218.000000
# 75%      7.100000   98273.000000
# max     10.500000  122391.000000

sns.distplot(hr.exp)
'''experience data is slightly right skewed'''
plt.boxplot(hr.exp)
'''No Outliers are present in Experiance'''

sns.distplot(hr.inc)
'''Income is right skewed'''
plt.boxplot(hr.inc)
'''No outliers are present'''

# =============================================================================
# Data Preprocessing
# =============================================================================
# Remove Outliers
'''No Outliers present to clean out'''
# Label Encoding
from sklearn.preprocessing import LabelEncoder

lb = LabelEncoder()

hr.pos = lb.fit_transform(hr['pos'])

# normalization
def normalization(x):
    return (x-x.min())/(x.max()-x.min())

norm_hr = hr.apply(normalization)

# splitting into train and test data
X = norm_hr.drop('inc', axis=1)
y = norm_hr['inc']

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    random_state=42,
    test_size=0.2
    )

# =============================================================================
# Model Training
# =============================================================================
from sklearn.tree import DecisionTreeRegressor

dt_reg = DecisionTreeRegressor()

dt_reg.fit(X_train, y_train)

# Prediction

train_pred_dt = dt_reg.predict(X_train)
test_pred_dt = dt_reg.predict(X_test)

# Evaluation
from sklearn.metrics import root_mean_squared_error

train_rmse_dt =  root_mean_squared_error(train_pred_dt, y_train)
test_rmse_dt = root_mean_squared_error(test_pred_dt, y_test)

print("----- Decision Tree Regression -----")
print(f"Train RMSE DT : {train_rmse_dt:.4f}")
print(f"Test RMSE DT : {test_rmse_dt:.4f}")

# ----- Decision Tree Regression -----
# Train RMSE DT : 0.0108
# Test RMSE DT : 0.0334