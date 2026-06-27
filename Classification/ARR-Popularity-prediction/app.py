import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder

# Load data
df = pd.read_csv("arr_spotify_tracks.csv")

# Encode genre
le = LabelEncoder()
df['genre_encoded'] = le.fit_transform(df['genre'])

X = df[['genre_encoded']]
y = df['popularity']

# Train model
model = LinearRegression()
model.fit(X, y)

# UI
st.title("🎵 A. R. Rahman Song Popularity Predictor")

genre = st.selectbox("Select Genre", df['genre'].unique())

if st.button("Predict Popularity"):
    genre_encoded = le.transform([genre])[0]
    prediction = model.predict([[genre_encoded]])
    st.success(f"🎧 Predicted Popularity: {int(prediction[0])}/100")
