import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px

base_credit = pd.read_csv('C:/Users/Pichau/Documents/machine_learning/credit_risk_dataset.csv')


# grafico = px.scatter_matrix(base_credit, dimensions=['person_age', 'person_income','loan_amnt'], color= 'loan_status')
# grafico.show()

# print(base_credit[base_credit['person_age'] < 0])
# base_credit2 = base_credit.drop('person_age', axis=1)
# print(base_credit2)

# base_credit3 = base_credit.drop(base_credit[base_credit['person_age'] > 120].index)
# print(base_credit3.loc[base_credit3['person_age'] > 120])

# base_credit.loc[base_credit['person_age'] > 120, 'person_age'] = 27
# # print(base_credit.loc[base_credit['person_age'] > 120])

# # print(base_credit.head())

# grafico = px.scatter_matrix(base_credit, dimensions=['person_age', 'person_income','loan_amnt'], color= 'loan_status')
# grafico.show()

# base_credit['person_emp_length'] = base_credit['person_emp_length'].fillna(
#     base_credit['person_emp_length'].mean()
# )

# print(base_credit.loc[pd.isnull(base_credit['person_emp_length'])])

X_credit = base_credit.iloc[:, [1, 0, 6]].values

Y_credit = base_credit.iloc[:, 8].values
print(type(Y_credit))