import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("Project 4 Data Preprocessing - Raw Data.csv")
df.dropna(how='all', inplace=True)
df.reset_index(drop=True, inplace=True)

q_cols = [c for c in df.columns if c.startswith('q')]
for col in q_cols:
    df[col] = df[col].astype(str).str.extract(r'^(\d)').astype(int)

df['total'] = df[q_cols].sum(axis=1)

def categorize(score):
    if score <= 13: return 0    # Minimal
    elif score <= 19: return 1  # Mild
    elif score <= 28: return 2  # Moderate
    else: return 3              # Severe

df['severity'] = df['total'].apply(categorize)

X = df[q_cols].values
Y = df['severity'].values

class_names = ['Minimal', 'Mild', 'Moderate', 'Severe']

# --- Distribution plot ---
print('Number of samples in each class:')
print(df['severity'].value_counts().sort_index())

plt.figure(figsize=(4, 3))
sns.countplot(x=df['severity'])
plt.title('Severity Distribution')
plt.xlabel('Severity Class')
plt.ylabel('Count')
plt.xticks(ticks=[0,1,2,3], labels=class_names)
plt.show()

# --- Train/test split ---
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

print(f"Number of samples in X_train: {len(X_train)}")
print(f"Number of samples in X_test:  {len(X_test)}")
print(f"Number of samples in y_train: {len(Y_train)}")
print(f"Number of samples in y_test:  {len(Y_test)}")

# --- Train Random Forest ---
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
rf_model.fit(X_train, Y_train)

# Evaluation
Y_pred = rf_model.predict(X_test)

print(f"\nAccuracy: {accuracy_score(Y_test, Y_pred):.2%}")
present_classes = np.unique(np.concatenate([Y_test, Y_pred]))
present_names = [class_names[i] for i in present_classes]
print(classification_report(Y_test, Y_pred, labels=present_classes, target_names=present_names))
# Confusion Matrix 
cm = confusion_matrix(Y_test, Y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=present_names)
disp.plot(cmap=plt.cm.Blues)
plt.title('Confusion Matrix - Random Forest')
plt.show()

# Feature Importance 
importances = pd.Series(rf_model.feature_importances_, index=q_cols)
importances.sort_values().plot(kind='barh', color='teal', figsize=(8, 6))
plt.title('Feature Importance - Which questions matter most?')
plt.tight_layout()
plt.show()