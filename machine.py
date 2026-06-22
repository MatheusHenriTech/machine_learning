import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle


# with open('credit.pkl', 'rb') as f:
#     X_credit_treinamento, y_credit_treinamento, X_credit_teste, y_credit_teste = pickle.load(f)

# knn_credit = KNeighborsClassifier(n_neighbors=5, metric='minkowski', p=2)
# knn_credit.fit(X_credit_treinamento, y_credit_treinamento)

# previsoes = knn_credit.predict(X_credit_teste)

# print(accuracy_score(y_credit_teste, previsoes))

with open('census.pkl', 'rb') as f:
    X_census_treinamento, y_census_treinamento, X_census_teste, y_census_teste = pickle.load(f)

knn_census = KNeighborsClassifier(n_neighbors=10)
knn_census.fit(X_census_treinamento, y_census_treinamento)

previsoes = knn_census.predict(X_census_teste)

print(accuracy_score(y_census_teste, previsoes))