import streamlit as st
import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import plotly.express as px
import plotly.graph_objects as go

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(page_title="InsightShop AI", layout="centered")

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------
st.markdown("""
<style>
.main { background-color: #f5f7f9; }
.stButton>button {
    width: 100%;
    border-radius: 20px;
    height: 3em;
    background-color: #4F46E5;
    color: white;
}
.metric-card {
    background: white;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0 4px 6px rgba(0,0,0,0.05);
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD DATA & TRAIN MODEL
# --------------------------------------------------
@st.cache_resource
def load_data():
    df = pd.read_csv("Subscription_Conversion.csv")

    X = df[['Age', 'EstimatedSalary']]
    y = df['Purchased']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_scaled, y)

    return model, df, scaler

# --------------------------------------------------
# MAIN APP
# --------------------------------------------------
try:
    model, df, scaler = load_data()

    # Sidebar
    st.sidebar.title("🛠️ Control Panel")
    st.sidebar.markdown("Adjust parameters to simulate user subscription profiles.")
    age = st.sidebar.number_input("User Age", 18, 70, 30)
    salary = st.sidebar.number_input("Annual Income ($)", 15000, 150000, 50000, 1000)

    # Header
    st.title("🎯 Insights")
    st.caption("Predicting User Subscription Behavior using KNN Classification")

    # Tabs
    tab1, tab2 = st.tabs(["🔮 Subscription Prediction", "📊 Customer Insights"])

    with tab1:
        # Metrics
        m1, m2, m3 = st.columns(3)
        m1.metric("Dataset Size", len(df))
        m2.metric("Subscription Rate", f"{(df.Purchased.mean()*100):.1f}%")
        m3.metric("KNN Neighbors", model.n_neighbors)

        # Prediction
        user_input = scaler.transform([[age, salary]])
        prediction = model.predict(user_input)[0]
        prob = model.predict_proba(user_input)[0][1]

        st.write("---")

        c1, c2 = st.columns([1, 1.5])

        with c1:
            st.subheader("Prediction Result")
            if prediction == 1:
                st.success(f"### WILL SUBSCRIBE\nEstimated Probability: {prob:.1%}")
                st.progress(prob)
            else:
                st.error(f"### UNLIKELY TO SUBSCRIBE\nEstimated Probability: {(1 - prob):.1%}")
                st.progress(1 - prob)

            st.info(f"Target Profile: {age} years old | ${salary:,} annual income")

        with c2:
            fig = px.scatter(
                df,
                x="Age",
                y="EstimatedSalary",
                color="Purchased",
                title="Customer Subscription Landscape",
                template="plotly_white"
            )

            fig.add_trace(
                go.Scatter(
                    x=[age],
                    y=[salary],
                    mode="markers",
                    marker=dict(color="yellow", size=15, line=dict(width=2, color="black")),
                    name="Current User"
                )
            )

            fig.update_layout(height=350, margin=dict(l=0, r=0, t=30, b=0))
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader("Raw Dataset")
        st.dataframe(df.style.background_gradient(subset=['EstimatedSalary'], cmap='BuGn'),
                     use_container_width=True)

        st.subheader("Feature Distributions")
        col1, col2 = st.columns(2)

        with col1:
            st.plotly_chart(
                px.histogram(df, x="Age", color="Purchased", barmode="overlay"),
                use_container_width=True
            )

        with col2:
            st.plotly_chart(
                px.box(df, y="EstimatedSalary", x="Purchased", color="Purchased"),
                use_container_width=True
            )

except FileNotFoundError:
    st.error("Error: 'Subscription_Conversion.csv' not found.")
except Exception as e:
    st.exception(e)
