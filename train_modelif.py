import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os


os.makedirs('model', exist_ok=True)


data = pd.DataFrame({
    'tender_id': ['TEND_00185', 'TEND_01227', 'TEND_00406', 'TEND_00231', '0'],
    'bidder_id': ['COMP_047', 'COMP_088', 'COMP_050', 'COMP_010', 'COMP_040'],
    'tender_value': ['6,473,388', '6,600,634', '4,354,572', '2,284,489', '82'],
    'bid_value': ['2,005,826', '2,889,664', '2,658,275', '1,423,369', '2,12'],
    'award_status': ['Lost', 'Lost', 'Lost', 'Lost', 'Lost'],
    'submission_date': ['2023-08-09', '2024-12-23', '20-01-5', '20-11', '2-1'],
    'department': ['Education', 'Education', 'IT', 'Health', 'Infrastructure'],
    'location': ['Chennai', 'Kolkata', 'Chennai', 'Bangalore', 'Kolkata']
})


data['tender_value'] = data['tender_value'].str.replace(',', '').astype(float)
data['bid_value'] = data['bid_value'].str.replace(',', '').astype(float)


data['award_status'] = data['award_status'].map({'Won': 1, 'Lost': 0})


data.drop(['tender_id', 'bidder_id', 'submission_date'], axis=1, inplace=True)


dept_encoder = LabelEncoder()
loc_encoder = LabelEncoder()
data['department'] = dept_encoder.fit_transform(data['department'])
data['location'] = loc_encoder.fit_transform(data['location'])


joblib.dump(dept_encoder, 'model/department_encoder.pkl')
joblib.dump(loc_encoder, 'model/location_encoder.pkl')


X = data.drop('award_status', axis=1)
y = data['award_status']


scaler = StandardScaler()
X[['tender_value', 'bid_value']] = scaler.fit_transform(
    X[['tender_value', 'bid_value']]
)


joblib.dump(scaler, 'model/preprocess.pkl')


clf = RandomForestClassifier(random_state=42)
clf.fit(X, y)


joblib.dump(clf, 'model/random_forest.pkl')

print("✅ Model, scaler, and encoders saved to 'model/' folder.")
