import pandas as pd
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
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

w

X = data[['tender_value', 'bid_value', 'department', 'location']]
y = data['Rigging_Suspected']  # Supervised label


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# Evaluate
y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred))

# Save the model
joblib.dump(clf, 'model/random_forest.pkl')

print("✅ Supervised model trained and saved as 'random_forest.pkl'")
