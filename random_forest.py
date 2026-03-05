
import pandas as pd
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import os


data = pd.read_csv('data/bids.csv')


data['tender_value'] = data['tender_value'].astype(str).str.replace(',', '').astype(float)
data['bid_value'] = data['bid_value'].astype(str).str.replace(',', '').astype(float)


dept_encoder = LabelEncoder()
loc_encoder = LabelEncoder()
data['department'] = dept_encoder.fit_transform(data['department'])
data['location'] = loc_encoder.fit_transform(data['location'])


os.makedirs('model', exist_ok=True)
joblib.dump(dept_encoder, 'model/department_encoder.pkl')
joblib.dump(loc_encoder, 'model/location_encoder.pkl')


scaler = StandardScaler()
data[['tender_value', 'bid_value']] = scaler.fit_transform(data[['tender_value', 'bid_value']])
joblib.dump(scaler, 'model/preprocess.pkl')


X = data[['tender_value', 'bid_value', 'department', 'location']]
y = data['Rigging_Suspected']  


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"✅ Accuracy: {accuracy * 100:.2f}%")
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))
print("\n📉 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))


joblib.dump(model, 'model/random_forest.pkl')
print("✅ Supervised Random Forest model trained and saved.")
