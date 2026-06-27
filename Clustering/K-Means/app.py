import streamlit as st
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.title("Customer Segmentation using K-Means")

# Load data
df = pd.read_csv("Mall_Customers.csv")

# Select FEATURES (no target in K-Means)
features = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
X = df[features]

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train KMeans
k = st.slider("Number of Clusters", 2, 8, 4)
kmeans = KMeans(n_clusters=k, random_state=42)
df["Cluster"] = kmeans.fit_predict(X_scaled)

st.subheader("Enter Customer Details")

age = st.number_input("Age", 18, 80, 30)
income = st.number_input("Annual Income (k$)", 10, 150, 50)
score = st.number_input("Spending Score", 1, 100, 50)

if st.button("Predict Cluster"):
    user_data = pd.DataFrame([[age, income, score]], columns=features)
    user_scaled = scaler.transform(user_data)
    cluster = kmeans.predict(user_scaled)[0]

    st.success(f"✅ Customer belongs to **Cluster {cluster}**")
