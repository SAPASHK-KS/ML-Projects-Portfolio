import streamlit as st
import pandas as pd
import pickle
import os

# =========================
# SAFE PATH LOADING
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = pickle.load(open(os.path.join(BASE_DIR, "model.pkl"), "rb"))
encoders = pickle.load(open(os.path.join(BASE_DIR, "encoders.pkl"), "rb"))

st.set_page_config(page_title="Mushroom Classifier", layout="centered")

st.title("Mushroom Classification App")
st.caption("Decision Tree Classifier")

# =========================
# CATEGORY MAPPINGS
# =========================
odor_map = {
    "Almond": "a",
    "Anise": "l",
    "Creosote": "c",
    "Fishy": "y",
    "Foul": "f",
    "Musty": "m",
    "None": "n",
    "Pungent": "p",
    "Spicy": "s"
}

cap_shape_map = {
    "Bell": "b",
    "Conical": "c",
    "Convex": "x",
    "Flat": "f",
    "Knobbed": "k",
    "Sunken": "s"
}

cap_color_map = {
    "Brown": "n",
    "Buff": "b",
    "Cinnamon": "c",
    "Gray": "g",
    "Green": "r",
    "Pink": "p",
    "Purple": "u",
    "Red": "e",
    "White": "w",
    "Yellow": "y"
}

gill_color_map = {
    "Black": "k",
    "Brown": "n",
    "Buff": "b",
    "Chocolate": "h",
    "Gray": "g",
    "Green": "r",
    "Orange": "o",
    "Pink": "p",
    "Purple": "u",
    "Red": "e",
    "White": "w",
    "Yellow": "y"
}

habitat_map = {
    "Grasses": "g",
    "Leaves": "l",
    "Meadows": "m",
    "Paths": "p",
    "Urban": "u",
    "Waste": "w",
    "Woods": "d"
}

# =========================
# INPUT FIELDS
# =========================
col1, col2 = st.columns(2)

with col1:
    odor = st.selectbox("Odor", list(odor_map.keys()))
    cap_shape = st.selectbox("Cap Shape", list(cap_shape_map.keys()))
    habitat = st.selectbox("Habitat", list(habitat_map.keys()))

with col2:
    cap_color = st.selectbox("Cap Color", list(cap_color_map.keys()))
    gill_color = st.selectbox("Gill Color", list(gill_color_map.keys()))

# =========================
# PREDICTION
# =========================
if st.button("Check Mushroom", use_container_width=True):

    input_data = {
        "cap-shape": cap_shape_map[cap_shape],
        "cap-color": cap_color_map[cap_color],
        "odor": odor_map[odor],
        "gill-color": gill_color_map[gill_color],
        "habitat": habitat_map[habitat]
    }

    input_df = pd.DataFrame([input_data])

    for col in input_df.columns:
        input_df[col] = encoders[col].transform(input_df[col])

    prediction = model.predict(input_df)[0]

    if prediction == 1:
        st.error("Poisonous Mushroom")
    else:
        st.success("Edible Mushroom")
