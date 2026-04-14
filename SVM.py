import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

svm_data = pd.read_csv("Project 4 Data Preprocessing - Raw Data.csv")
svm_model = SVC(kernel='linear', C=1.0) 

svm_data.dropna(how='all', inplace=True)
svm_data.reset_index(drop=True, inplace=True)

q_cols = [c for c in svm_data.columns if c.startswith('q')]
for col in q_cols:
    svm_data[col] = svm_data[col].astype(str).str.extract(r'^(\d)').astype(int)

X = svm_data[q_cols].values

svm_data['total'] = svm_data[q_cols].sum(axis=1)
def categorize(score):
    if score <= 13: return 0   # Minimal
    elif score <= 19: return 1  # Mild
    elif score <= 28: return 2  # Moderate
    else: return 3              # Severe

Y = svm_data['total'].apply(categorize).values

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

svm_model.fit(X_train, Y_train)
Y_pred = svm_model.predict(X_test)

print(classification_report(Y_test, Y_pred))
print(confusion_matrix(Y_test, Y_pred))

print("Linear SVM model trained successfully.")