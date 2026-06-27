import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.neighbors import NearestNeighbors

# Load data
df = pd.read_csv("Mall_Customers.csv")
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Load scaler & model
scaler = pickle.load(open("scaler.pkl", "rb"))
dbscan = pickle.load(open("dbscan.pkl", "rb"))

X_scaled = scaler.transform(X)
labels = dbscan.fit_predict(X_scaled)

# Fit Nearest Neighbors
nn = NearestNeighbors(n_neighbors=1)
nn.fit(X_scaled)

st.set_page_config(page_title="Mall Customers DBSCAN", layout="centered")
st.title("Mall Customers Segmentation")
st.caption("DBSCAN Clustering Model")

income = st.slider("Annual Income (k$)", 10, 150, 50)
score = st.slider("Spending Score (1-100)", 1, 100, 50)

if st.button("Predict Cluster"):

    new_point = scaler.transform([[income, score]])
    dist, idx = nn.kneighbors(new_point)

    if dist[0][0] <= dbscan.eps:
        st.success(f"Customer belongs to Cluster {labels[idx[0][0]]}")
    else:
        st.warning("Noise Customer (Outlier)")
