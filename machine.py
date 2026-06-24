import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
from sklearn.svm import SVC
import pickle


with open('credit.pkl', 'rb') as f:
    X_credit_treinamento, y_credit_treinamento, X_credit_teste, y_credit_teste = pickle.load(f)

svm_credit = SVC(kernel='poly', random_state=1, C=1.0)
svm_credit.fit(X_credit_treinamento, y_credit_treinamento)

previsoes = svm_credit.predict(X_credit_teste)
print(previsoes)
