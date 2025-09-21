# -*- coding: utf-8 -*-
"""
Created on Thu Aug  7 22:06:02 2025

@author: vishal
"""

# =============================================================================
# Business Problem
# =============================================================================
'''
Build a Decision Tree & Random Forest model on the fraud data.
Treat those who have taxable_income <= 30000 as Risky and others as Good (discretize the taxable 
'''
# Busines Objective
'''

'''
# Business Constraints
'''

'''

# =============================================================================
# Data Injection
# =============================================================================
import pandas as pd

fraud = pd.read_csv('Fraud_check.csv')
fraud.head()

fraud.columns
# =============================================================================
# Data Dictionary
# =============================================================================

# | Feature Name    | Type                   | Discription                           | Relevance |
# |-----------------|------------------------|---------------------------------------|-----------|
# | Undergrad       | Qualitative, Binary    | Person is UnderGraduate or Not        | Relevant  |
# | Marital.Status  | Qualitative, Nominal   | Person is Married, Divorsed or Single | Relevant  |
# | Taxable.Income  | Quantitative, Descrete | Income of person taxable              | Relevant  |
# | City.Population | Quantitative, Descrete | Population of cit                     | Relevant  |
# | Work.Experience | Quantitative, Descrete | Work Experience of person in carrier  | Relevant  |
# | Urban           | Qualitative, Binary    |Person is leave in Urban Are or Not    | Relevant  |

