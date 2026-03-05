# import streamlit as st
# import pandas as pd
# import joblib
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.preprocessing import StandardScaler

# # Set Seaborn theme
# sns.set_theme(style="whitegrid")

# # Load encoders and scaler
# dept_encoder = joblib.load('model/department_encoder.pkl')
# loc_encoder = joblib.load('model/location_encoder.pkl')
# scaler = joblib.load('model/preprocess.pkl')
# model = joblib.load('model/random_forest.pkl')

# # Title
# st.title("📊 Bid Rigging Detection System")
# st.write("Upload a CSV file with tender and bid data to predict suspicious bids using a trained Random Forest model.")

# # File uploader
# uploaded_file = st.file_uploader("📁 Upload CSV File", type=["csv"])

# if uploaded_file is not None:
#     raw_data = pd.read_csv(uploaded_file)
#     st.write("### 📄 Preview of Uploaded Data")
#     st.dataframe(raw_data.head())

#     required_cols = ['tender_value', 'bid_value', 'department', 'location']
#     if not all(col in raw_data.columns for col in required_cols):
#         st.error("❗Missing required columns: 'tender_value', 'bid_value', 'department', 'location'")
#     else:
#         display_data = raw_data.copy()

#         # Preprocessing
#         raw_data['tender_value'] = raw_data['tender_value'].astype(str).str.replace(',', '').astype(float)
#         raw_data['bid_value'] = raw_data['bid_value'].astype(str).str.replace(',', '').astype(float)

#         known_departments = set(dept_encoder.classes_)
#         raw_data['department'] = raw_data['department'].apply(lambda x: x if x in known_departments else 'Unknown')
#         if 'Unknown' not in dept_encoder.classes_:
#             dept_encoder.classes_ = np.append(dept_encoder.classes_, 'Unknown')

#         known_locations = set(loc_encoder.classes_)
#         raw_data['location'] = raw_data['location'].apply(lambda x: x if x in known_locations else 'Unknown')
#         if 'Unknown' not in loc_encoder.classes_:
#             loc_encoder.classes_ = np.append(loc_encoder.classes_, 'Unknown')

#         # Encode
#         raw_data['department'] = dept_encoder.transform(raw_data['department'])
#         raw_data['location'] = loc_encoder.transform(raw_data['location'])

#         # Scale
#         raw_data[['tender_value', 'bid_value']] = scaler.transform(raw_data[['tender_value', 'bid_value']])

#         # Features
#         X = raw_data[['tender_value', 'bid_value', 'department', 'location']]

#         # Predict
#         preds = model.predict(X)
#         display_data['Rigging_Predicted'] = np.where(preds == 1, 'Suspicious', 'Normal')

#         # Decode departments for visualizations
#         dept_decoder = dict(zip(dept_encoder.transform(dept_encoder.classes_), dept_encoder.classes_))
#         display_data['Department'] = display_data['department'].map(dept_decoder)

#         # Results
#         st.write("### 🔍 Detected Suspicious Bids")
#         st.dataframe(display_data[display_data['Rigging_Predicted'] == 'Suspicious'])

#         st.write("### 📋 All Predictions")
#         st.dataframe(display_data)

#         # --- Visualizations ---

#         # 1. Line plot - Bid Value vs Tender Value
#         st.write("### 📈 Bid Value vs Tender Value")
#         fig1, ax1 = plt.subplots(figsize=(10, 5))
#         sns.lineplot(data=display_data, x='tender_value', y='bid_value', hue='Rigging_Predicted', 
#                      palette=['#f54242', '#42f55a'], ax=ax1)
#         ax1.set_title("Bid Value vs Tender Value (Suspicious vs Normal)", fontsize=14)
#         ax1.set_xlabel("Tender Value (Scaled)")
#         ax1.set_ylabel("Bid Value (Scaled)")
#         st.pyplot(fig1)

#         # 2. Line plot - Suspicious Bids over Tender Value (for trend analysis)
#         st.write("### 📈 Suspicious Bids Trend by Tender Value")
#         fig2, ax2 = plt.subplots(figsize=(10, 5))
#         suspicious_data = display_data[display_data['Rigging_Predicted'] == 'Suspicious']
#         sns.lineplot(data=suspicious_data, x='tender_value', y='bid_value', marker='o', color='red', ax=ax2)
#         ax2.set_title("Suspicious Bids Over Tender Value", fontsize=14)
#         ax2.set_xlabel("Tender Value (Scaled)")
#         ax2.set_ylabel("Bid Value (Scaled)")
#         st.pyplot(fig2)

#         # 3. 
#         st.write("### 🥧 Prediction Distribution")
#         fig3, ax1 = plt.subplots()
#         pie_counts = display_data['Rigging_Predicted'].value_counts()
#         ax1.pie(pie_counts, labels=pie_counts.index, autopct='%1.1f%%', startangle=90, 
#                 colors=['#f54242', '#42f55a'], textprops={'fontsize': 12})
#         ax1.set_title("Suspicious vs Normal Bids", fontsize=14)
#         # Display the plot
#         st.pyplot(fig3)


#         # Download
#         csv_data = display_data.to_csv(index=False).encode('utf-8')
#         st.download_button("⬇️ Download Results CSV", data=csv_data, file_name="rf_results.csv", mime="text/csv")


import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler


sns.set_theme(style="whitegrid")


dept_encoder = joblib.load('model/department_encoder.pkl')
loc_encoder = joblib.load('model/location_encoder.pkl')
scaler = joblib.load('model/preprocess.pkl')
model = joblib.load('model/random_forest.pkl')


st.title("📊 Bid Rigging Detection System")
st.write("Upload a CSV file with tender and bid data to predict suspicious bids using a trained Random Forest model.")


uploaded_file = st.file_uploader("📁 Upload CSV File", type=["csv"])

if uploaded_file is not None:
    raw_data = pd.read_csv(uploaded_file)
    st.write("### 📄 Preview of Uploaded Data")
    st.dataframe(raw_data.head())

    required_cols = ['tender_value', 'bid_value', 'department', 'location']
    if not all(col in raw_data.columns for col in required_cols):
        st.error("❗Missing required columns: 'tender_value', 'bid_value', 'department', 'location'")
    else:
        display_data = raw_data.copy()

        # Preprocessing
        raw_data['tender_value'] = raw_data['tender_value'].astype(str).str.replace(',', '').astype(float)
        raw_data['bid_value'] = raw_data['bid_value'].astype(str).str.replace(',', '').astype(float)

        known_departments = set(dept_encoder.classes_)
        raw_data['department'] = raw_data['department'].apply(lambda x: x if x in known_departments else 'Unknown')
        if 'Unknown' not in dept_encoder.classes_:
            dept_encoder.classes_ = np.append(dept_encoder.classes_, 'Unknown')

        known_locations = set(loc_encoder.classes_)
        raw_data['location'] = raw_data['location'].apply(lambda x: x if x in known_locations else 'Unknown')
        if 'Unknown' not in loc_encoder.classes_:
            loc_encoder.classes_ = np.append(loc_encoder.classes_, 'Unknown')

        # Encode
        raw_data['department'] = dept_encoder.transform(raw_data['department'])
        raw_data['location'] = loc_encoder.transform(raw_data['location'])

        # Scale
        raw_data[['tender_value', 'bid_value']] = scaler.transform(raw_data[['tender_value', 'bid_value']])

        # Features
        X = raw_data[['tender_value', 'bid_value', 'department', 'location']]

        # Predict
        preds = model.predict(X)
        display_data['Rigging_Predicted'] = np.where(preds == 1, 'Suspicious', 'Normal')

        # Decode departments for visualizations
        dept_decoder = dict(zip(dept_encoder.transform(dept_encoder.classes_), dept_encoder.classes_))
        display_data['Department'] = display_data['department'].map(dept_decoder)

        # Results
        st.write("### 🔍 Detected Suspicious Bids")
        st.dataframe(display_data[display_data['Rigging_Predicted'] == 'Suspicious'])

        st.write("### 📋 All Predictions")
        st.dataframe(display_data)

        # Accuracy if actual labels are present
        if 'actual_label' in raw_data.columns:
            y_true = raw_data['actual_label']
            accuracy = accuracy_score(y_true, preds)
            st.success(f"✅ Model Accuracy: {accuracy * 100:.2f}%")

        # --- Visualizations ---

        # 1. Line plot - Bid Value vs Tender Value
        st.write("### 📈 Bid Value vs Tender Value")
        fig1, ax1 = plt.subplots(figsize=(10, 5))
        sns.lineplot(data=display_data, x='tender_value', y='bid_value', hue='Rigging_Predicted',
                     palette=['#f54242', '#42f55a'], ax=ax1)
        ax1.set_title("Bid Value vs Tender Value (Suspicious vs Normal)", fontsize=14)
        ax1.set_xlabel("Tender Value (Scaled)")
        ax1.set_ylabel("Bid Value (Scaled)")
        st.pyplot(fig1)

        # 2. Line plot - Suspicious Bids over Tender Value
        st.write("### 📈 Suspicious Bids Trend by Tender Value")
        fig2, ax2 = plt.subplots(figsize=(10, 5))
        suspicious_data = display_data[display_data['Rigging_Predicted'] == 'Suspicious']
        sns.lineplot(data=suspicious_data, x='tender_value', y='bid_value', marker='o', color='red', ax=ax2)
        ax2.set_title("Suspicious Bids Over Tender Value", fontsize=14)
        ax2.set_xlabel("Tender Value (Scaled)")
        ax2.set_ylabel("Bid Value (Scaled)")
        st.pyplot(fig2)

        # 3. Pie chart
        st.write("### 🥧 Prediction Distribution")
        fig3, ax3 = plt.subplots()
        pie_counts = display_data['Rigging_Predicted'].value_counts()
        ax3.pie(pie_counts, labels=pie_counts.index, autopct='%1.1f%%', startangle=90,
                colors=['#f54242', '#42f55a'], textprops={'fontsize': 12})
        ax3.set_title("Suspicious vs Normal Bids", fontsize=14)
        st.pyplot(fig3)

        # Download button
        csv_data = display_data.to_csv(index=False).encode('utf-8')
        st.download_button("⬇️ Download Results CSV", data=csv_data, file_name="rf_results.csv", mime="text/csv")
