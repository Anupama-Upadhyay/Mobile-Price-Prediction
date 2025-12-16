#✅ STEP 1: Data Collection and Exploration

#Libraries are imported for data handling, visualization, modeling, and saving files.
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

import pickle

#📌 Load Dataset

df = pd.read_csv("train.csv")
df.head()
df.info()
df.describe()

#✅ STEP 2: Data Cleaning and Transformation

df.isnull().sum()
df.duplicated().sum()
df = df.drop_duplicates()

#📝 Explanation
#No missing values found.
#Duplicate rows removed.

#✅ STEP 3: Exploratory Data Analysis (EDA)

sns.countplot(x="price_range", data=df)
plt.show()
sns.boxplot(x="price_range", y="ram", data=df)
plt.show()
# Correlation matrix
corr_matrix = df.corr()

# Plot heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(
    corr_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap of Mobile Features")
plt.show()

#📝 EDA Insights

    #Higher RAM → higher price range.
     #Balanced target classes.

#✅ STEP 4: Feature Selection

features = ['battery_power', 'ram', 'int_memory', 'dual_sim']
X = df[features]
y = df['price_range']

#✅ STEP 5: Model Development

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

#✅ STEP 6: Model Evaluation and Hyperparameter Tuning

y_pred = model.predict(X_test_scaled)
accuracy_score(y_test, y_pred)
print(classification_report(y_test, y_pred))
param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [None, 10]
}

grid = GridSearchCV(RandomForestClassifier(), param_grid, cv=3)
grid.fit(X_train_scaled, y_train)
grid.best_params_



