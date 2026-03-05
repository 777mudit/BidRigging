import pandas as pd
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder, StandardScaler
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


iso_model = IsolationForest(contamination=0.1, random_state=42)
iso_model.fit(X)


joblib.dump(iso_model, 'model/isolation_forest.pkl')

print("Isolation Forest model trained and saved successfully.")
