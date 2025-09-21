# -*- coding: utf-8 -*-
"""
Created on Sat Aug  2 22:38:49 2025

@author: vishal
"""

# =============================================================================
# Problem Statement
# =============================================================================
'''
A cloth manufacturing company is interested to know about the different
attributes contributing to high sales. Build a decision tree & random forest 
model with Sales as target variable (first convert it into categorical 
variable).
'''
# Business Objective
'''
1. To find the attributes which are responcible for sale
2. Incerse the attribute to increase the sales
3. Minimize the un-needed attributes
'''

# Business Constraints
'''
1. Reduce the unwanted cost
2. Reduce the unwanted attributes
'''

# =============================================================================
# Data Injection
# =============================================================================

from pandas import read_csv

data = read_csv('Company_Data.csv')

data.head()

# =============================================================================
# Data Dictionary
# =============================================================================

'''
| Feature Name | Discription                        | Type                     | Relevance                                            |
|--------------|------------------------------------|--------------------------|------------------------------------------------------|
| Sales        | It represents the sales            | Quantitative, Continuous | It is relevant , as it is target columns             |
| CompPrice    | It presents CompPrice              | Quantitative, Descrete   | It is Relevant                                       |
| Income       | It presents income of person       | Quantitative, Descrete   | It is Relevant, as income is important about sale    |
| Advertising  | It presents advertising amount     | Quantitative, Descrete   | It is Relevant, so people can see advertising to buy |
| Population   | It presents Population of the area | Quantitative, Descrete   | It is Relevant, population affects the sale          |
| Price        | It presents the price of product   | Quantitative, Descrete   | It is Relevant, Price are important for better sale  |
| ShelveLoc    |             -                      | Qualitative, Nominal     | It is Relevant                                       |
| Age          | It presents avg age of customer    | Quantitative, Descrete   | It is Relevant, as age is key feature for sale       |
| Education    |             -                      | Quantitative, Descrete   | It is Relevant                                       |
| Urban        | It presents city is Urban ?        | Qualitative, Binomial    | It is Relevant, Urban city can differ in the sales   |
| US           |             -                      | Quantitative, Binomial   | It is Relevant        |

'''

# =============================================================================
# Data Cleaning
# =============================================================================

# Data Info
data.info()
'''
#   Column       Non-Null Count  Dtype  
---  ------       --------------  -----  
 0   Sales        400 non-null    float64
 1   CompPrice    400 non-null    int64  
 2   Income       400 non-null    int64  
 3   Advertising  400 non-null    int64  
 4   Population   400 non-null    int64  
 5   Price        400 non-null    int64  
 6   ShelveLoc    400 non-null    object 
 7   Age          400 non-null    int64  
 8   Education    400 non-null    int64  
 9   Urban        400 non-null    object 
 10  US           400 non-null    object 

It shows null values in the dataset,
Data types of the feature,
name of feature in the dataset
'''

# Null values
data.isna().sum()
'''There are no Null Values in the dataset'''

# Duplicate Values
data.duplicated().sum()
'''There are 0 duplicate values in the dataset'''

# Finding wrong values in dataset

(data['Age']<=0).sum()
'''There are 0 count with Zero or Negative value in Age'''

(data['Population']<=0).sum()
'''There are 0 count with Zero or Negative value in Population'''

# =============================================================================
# EDA (Exploratory Data Analysis)
# =============================================================================
import seaborn as sns
import matplotlib.pyplot as plt

# Sales
sns.displot(data.Sales, kde=True)
plt.boxplot(data.Sales)
'''Sales are Normallly Distributed and there are only TWO OUTLIERS'''

# CompPrice
sns.displot(data.CompPrice, kde=True)
plt.boxplot(data.CompPrice)
'''CompPrice are Perfectly Normally Distributed and there are only two outliers
in the feature at left and right side'''

# Income
sns.displot(data.Income, kde=True)
plt.boxplot(data.Income)
'''There are NO OUTLIER and slightly left skewed and High Variance,
like a platuekurtic'''

# Advertising
sns.displot(data.Advertising, kde=True)
plt.boxplot(data.Advertising)
'''It is FULLY RIGHT SKEWED without any outliers'''

# Population
sns.displot(data.Population, kde=True)
plt.boxplot(data.Population)
'''Slightly Left Skewed with no outliers and have High Variance'''

# Price
sns.displot(data.Price, kde=True)
plt.boxplot(data.Price)
'''Prices are Normally Distributed with some outliers'''

# ShelveLoc
sns.countplot(data.ShelveLoc)
'''There are high count of  'Medium',
and nearlly equal number of 'Bad' and 'Good' '''

# Age
sns.displot(data.Age, kde=True)
plt.boxplot(data.Age)
''' Age are slightly Left Skewed with No Outliers'''

# Education
sns.displot(data.Education, kde=True)
plt.boxplot(data.Education)
'''Eduacation are Normally Distributed and Bimodal, with Zero Outliers'''

# Urban
sns.countplot(data.Urban)
'''There are 2 times more Yes than No in Urban'''

# US
sns.countplot(data.US)
'''As Urban there 2 times Yes than No in US too'''

# Sales & CompPrice
plt.scatter(data.Sales, data.CompPrice)

# =============================================================================
# Data Preprocessing
# =============================================================================
# remove outlies
from feature_engine.outliers import Winsorizer

winsor = Winsorizer(capping_method='iqr',
                    tail='both',
                    fold=1.5,
                    variables=['Sales', 'CompPrice', 'Price']
                    )

data = winsor.fit_transform(data)
plt.boxplot(data.Sales)
'''Now we can see that there is No Outliers in the data'''

# Encoding Labels
from sklearn.preprocessing import LabelEncoder

lb = LabelEncoder()

data['ShelveLoc'] = lb.fit_transform(data['ShelveLoc'])
data['Urban'] = lb.fit_transform(data['Urban'])
data['US'] = lb.fit_transform(data['US'])

# Normalizing the Data
def normalization(x):
    return (x-x.min())/(x.max()-x.min())

norm_X = data.drop('Sales', axis=1).apply(normalization)
y = data[['Sales']].apply(normalization) 

# y.dtypes() # Float
# y = y.astype('int')
# y = y.apply(normalization)

# Splitting Data into Training Data and Testing Dats
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    norm_X, y,
    random_state=42,
    test_size=0.2
    )

# =============================================================================
# Model Selcetion Decision Tree
# =============================================================================
from sklearn.tree import DecisionTreeRegressor

dt_reg = DecisionTreeRegressor()

dt_reg.fit(X_train, y_train)

# =============================================================================
# Model Evaluation
# =============================================================================
from sklearn.metrics import root_mean_squared_error
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

y_pred_dt_reg = dt_reg.predict(pd.DataFrame(X_test))
y_pred_dt_reg

# testing_accuracy = np.mean(y_pred == y_test)
test_rmse_dt_reg = root_mean_squared_error(y_pred_dt_reg, y_test)
print("Test Root Mean Squared Error : ", round(test_rmse_dt_reg, 3))
# Test Root Mean Squared Error :  0.135

train_rmse_dt_reg = root_mean_squared_error(dt_reg.predict(pd.DataFrame(X_train)), y_train)
print("Train Root Mean Squared Error : ", train_rmse_dt_reg)
# Train Root Mean Squared Error :  0.0

# e = y_pred - pd.DataFrame(y_test)
# se = e*e
# mse = np.mean(se)
# rmse = np.sqrt(mse)
# rmse

plt.scatter(y_test, y_pred)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted")
plt.show()

# =============================================================================
# Model Selection Random Forest
# =============================================================================
from sklearn.ensemble import RandomForestRegressor

rf_reg = RandomForestRegressor()

rf_reg.fit(X_train, y_train)

# =============================================================================
# Model Evaluation
# =============================================================================
import numpy as np
from sklearn.metrics import root_mean_squared_error

y_pred_rf_reg = rf_reg.predict(X_test)

test_rmse_rf_reg = root_mean_squared_error(y_pred_rf_reg, y_test)
print("Test Root Mean Squared Error : ", test_rmse_rf_reg)

train_rmse_rf_reg = root_mean_squared_error(rf_reg.predict(X_train), y_train)
print("Train Root Mean Squared Error : ", train_rmse_rf_reg)

import matplotlib.pyplot as plt

plt.scatter(y_pred_rf_reg, y_test)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted")
plt.show()


# =============================================================================
# DecisionTreeRegressor with different parameter
# =============================================================================
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeRegressor

model = DecisionTreeRegressor()

grid_para = {
    'max_depth' : [3, 4, 5],
    'max_features' : [6, 7, 8, 9, 10],
    'max_leaf_nodes' : [100, 150, 200],
    'ccp_alpha' : [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    }

grid_search = GridSearchCV(estimator = model, param_grid = grid_para)

grid_search.fit(X_train, y_train)

grid_search.best_score_

grid_search.best_params_

new_dt_reg = DecisionTreeRegressor(ccp_alpha=0.1, max_depth=3, max_features=6, max_leaf_nodes=100)

new_dt_reg.fit(X_train, y_train)

test_pred_new_dt = new_dt_reg.predict(X_test)

from sklearn.metrics import root_mean_squared_error

test_rmse_new_dt = root_mean_squared_error(test_pred_new_dt, y_test)
print("New DT_REG Test RMSE : ", test_rmse_new_dt)

train_rmse_new_dt = root_mean_squared_error(new_dt_reg.predict(X_train), y_train)
print("Train RMSE of new_dt model : ", train_rmse_new_dt)

# New DT_REG Test RMSE :  0.207
# Not better than Previous

# Create a dataframe od errors
error_dict = {'Test RMSE' : [test_rmse_dt_reg, test_rmse_rf_reg, test_rmse_new_dt],
              'Train RMSE' : [train_rmse_dt_reg, train_rmse_rf_reg, train_rmse_new_dt]}

error_df = pd.DataFrame(error_dict, index=['DT_REG', 'RF_REG', 'UPDATED_DT_REG'])
error_df

error_df['difference'] = abs(error_df['Train RMSE'] - error_df['Test RMSE'])
print(error_df)
#                 Test RMSE  Train RMSE  difference
# DT_REG           0.135522    0.000000    0.135522
# RF_REG           0.115263    0.038439    0.076824
# UPDATED_DT_REG   0.207523    0.178685    0.028838

'''
So, there are clear classification that 
UPDATED_DT_REG is more fittable
then RF_REG and then DT_REG
'''