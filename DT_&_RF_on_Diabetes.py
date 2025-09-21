# -*- coding: utf-8 -*-
"""
Created on Wed Aug  6 22:47:01 2025

@author: vishal
"""

import pandas as pd

df = pd.read_csv("Diabetes.csv")
df.head()

# =============================================================================
# Business Problem
# =============================================================================
"""
Divide the diabetes data into train and test datasets
and build a Random Forest and Decision Tree model with
Outcome as the output variable. 
"""
# Business Objective
"""
Find A Diabetic Person from the feature of the person
reduce the diabetic persons from early detection of diabetics from the values
"""
# Business Constraint
"""
Minimum errors should occur while detectin diabetics
if a healthy person detected as diabetic it fine but diabetics person should 
not be detected as healthy
"""
df.columns

# Changing the column's names
df.columns=['preg', 'glucose', 'diab_bp', 'skin_thick', 'serum_ins', 'bmi', 'diab_pedg', 'age', 'diabetics']

# =============================================================================
# Data Dictionary
# =============================================================================
# | Feature Name |  Discription                             | Type                     | Relevance |
# | preg         | how many times the female be pregnant    | Quantitative, Descrete   | Relevant  |
# | glucose      | it is plasma glusoce concentration       | Quantitative, Descrete   | Relevant  |
# | diab_bp      | it is diabetics blood pressure           | Quantitative, Descrete   | Relevant  |
# | skin_thick   | it is triceps skin fold thickness        | Quantitative, Descrete   | Relevant  |
# | serum_ins    | it is 2-Hour Serum insulin               | Quantitative, Descrete   | Relevant  |
# | bmi          | it is Body Mass Index                    | Quantitative, Continuous | Relevant  |
# | diab_pedg    | it is Diabetes pedigree function         | Quantitative, Continuous | Relevant  |
# | age          | it is age of the person                  | Quantitative, Descrete   | Relevant  |
# |diabetics     | class shows person have diabetics or not | Qualitative, Binary      | Relevant  |

# =============================================================================
# Data Cleaning
# =============================================================================
# Null Values
df.isna().sum()
# preg          0
# glucose       0
# diab_bp       0
# skin_thick    0
# serum_ins     0
# bmi           0
# diab_pedg     0
# age           0
# diabetics     0
'''
There are 0 Null Values in the dataset
'''

# Duplicates Values
df.duplicated().sum()
'''
There are 0 Duplicate Values in the dataset
'''

# Wrong values age
(df['age']<=20).sum()
'''
there are no ages less than 20
'''

# Wrong values in diab_bp
(df['diab_bp']<=0).sum()
'''
there are some values which are less than equal to 0,
so let replace this with mean of the ages
'''
import numpy as np
df['diab_bp'] = df['diab_bp'].apply(lambda x : np.mean(df['diab_bp'] if x<=0 else x))
'''
Now there are no wrong values
'''

# =============================================================================
# EDA (Exploratory Data Analysis)
# =============================================================================
import seaborn as sns
import matplotlib.pyplot as plt

sns.displot(df.preg, kde=True)
# right skewed
plt.boxplot(df.preg)
# some outliers at right side
from statistics import mode
(np.mean(df.preg)-mode(df.preg))/np.std(df.preg)

sns.displot(df.glucose, kde=True)
# slightly right skewed
plt.boxplot(df.glucose)
# outliers at left side

sns.displot(df.diab_bp, kde=True)
# Normally distributed
plt.boxplot(df.diab_bp)
# outliers exist on both side

sns.displot(df.skin_thick, kde=True)
# right skewed
plt.boxplot(df.skin_thick)
# less outliers

sns.displot(df.serum_ins, kde=True)
# right skewed
plt.boxplot(df.serum_ins)
# lots of outliers at right side

sns.displot(df.bmi, kde=True)
# normally distributed
plt.boxplot(df.bmi)
# outliers are exist

sns.displot(df.diab_pedg, kde=True)
# right skewed
plt.boxplot(df.diab_pedg)
# outliers exists

sns.displot(df.age, kde=True)
# right skewed
plt.boxplot(df.age)
# outliers exist

sns.countplot(df.diabetics)
# 500 : No
# ~270 : Yes

# =============================================================================
# Data Preprocessing
# =============================================================================
# Reduce Skewness
import numpy as np

df.preg = np.log1p(df.preg)
df.skin_thick = np.log1p(df.skin_thick)
df.glucose = np.log1p(df.glucose)
df.serum_ins = np.log1p(df.serum_ins)
df.diab_pedg = np.log1p(df.diab_pedg)
df.age = np.log1p(df.age)

# Reduce Outliers
from feature_engine.outliers import Winsorizer

winsor = Winsorizer(capping_method='iqr',
                    fold=1.5,
                    tail='both'
                    )

df = winsor.fit_transform(df)

X = df.drop('diabetics', axis=1)
y = df['diabetics']

# Normalization
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

norm_X = scaler.fit_transform(X)

# split into train and test data
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    norm_X, y,
    test_size=0.2
    )

# Resample the train data
from collections import Counter
Counter(y_train) # {'NO': 399, 'YES': 215}

from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)

X_train, y_train = smote.fit_resample(X_train, y_train)

Counter(y_train) # {'NO': 399, 'YES': 399}

# =============================================================================
# Decision Tree Classifier & Evaluation
# =============================================================================
from sklearn.tree import DecisionTreeClassifier as DT

dt_cl = DT()
dt_cl.fit(X_train, y_train)

test_pred_dt = dt_cl.predict(X_test)
train_pred_dt = dt_cl.predict(X_train)

from sklearn.metrics import accuracy_score

test_accuracy_dt = accuracy_score(test_pred_dt, y_test)
train_accuracy_dt = accuracy_score(train_pred_dt, y_train)
print(f"DT Test Accuracy : {test_accuracy_dt}")
print(f"DT Train Accuracy : {train_accuracy_dt}")
# DT Test Accuracy : 0.66
# DT Train Accuracy : 1.0


# =============================================================================
# Random Forest Classifier & Evaluation
# =============================================================================

from sklearn.ensemble import RandomForestClassifier

rf_cl = RandomForestClassifier()
rf_cl.fit(X_train, y_train)

test_pred_rf = dt_cl.predict(X_test)
train_pred_rf = dt_cl.predict(X_train)

from sklearn.metrics import accuracy_score

test_accuracy_rf = accuracy_score(test_pred_rf, y_test)
train_accuracy_rf = accuracy_score(train_pred_rf, y_train)
print(f"DT Test Accuracy : {test_accuracy_rf}")
print(f"DT Train Accuracy : {train_accuracy_rf}")
# DT Test Accuracy : 0.66
# DT Train Accuracy : 1.0

# =============================================================================
# Decision Tree with Hyper Parameter
# =============================================================================
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV

grid_para = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [None, 5, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2', None],
    'class_weight': [None, 'balanced']
}

model = DecisionTreeClassifier()
grid_model = GridSearchCV(estimator = model, param_grid = grid_para)

grid_model.fit(X_train, y_train)

grid_model.best_score_
# 0.80

grid_model.best_params_
# {'class_weight': None,
#  'criterion': 'gini',
#  'max_depth': 20,
#  'max_features': None,
#  'min_samples_leaf': 1,
#  'min_samples_split': 2}

best_dt = DecisionTreeClassifier(
    criterion='gini',
    max_depth=3,
    max_features='sqrt',
    min_samples_leaf=10,
    )

best_dt.fit(X_train, y_train)

from sklearn.metrics import accuracy_score

accuracy_score(best_dt.predict(X_test), y_test)
# Test Accuracy : 0.70
accuracy_score(best_dt.predict(X_train), y_train)
# Train Accuracy : 0.73
