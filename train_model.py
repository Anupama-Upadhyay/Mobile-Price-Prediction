#(STEP 7 – Model Saving)
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("train.csv")

X = df[['battery_power', 'ram', 'int_memory', 'dual_sim']]
y = df['price_range']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

model = RandomForestClassifier()
model.fit(X_train_scaled, y_train)

pickle.dump(model, open("mobile_model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
#📌 Files Created

#     mobile_model.pkl

#       scaler.pkl