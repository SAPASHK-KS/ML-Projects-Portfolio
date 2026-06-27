import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# =====================
# LOAD DATA
# =====================
df = pd.read_csv("mushrooms.csv")

# =====================
# SELECT FEATURES (MATCH STREAMLIT)
# =====================
features = ["cap-shape", "cap-color", "odor", "gill-color", "habitat"]

df = df[features + ["class"]]

# =====================
# ENCODE DATA
# =====================
encoders = {}
for col in df.columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# =====================
# SPLIT DATA
# =====================
X = df.drop("class", axis=1)
y = df["class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =====================
# TRAIN MODEL
# =====================
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# =====================
# EVALUATE
# =====================
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# =====================
# SAVE
# =====================
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(encoders, open("encoders.pkl", "wb"))
