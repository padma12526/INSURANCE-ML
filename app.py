import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# Page configuration
st.set_page_config(
    page_title="Insurance Cost Prediction",
    page_icon="🏥",
    layout="centered"
)

# Application title
st.title("🏥 Medical Insurance Cost Prediction")
st.write("Predict medical insurance charges using Machine Learning.")

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("insurance.csv")

try:
    df = load_data()
except FileNotFoundError:
    st.error("insurance.csv file not found. Please upload it to GitHub.")
    st.stop()

# Features and target
X = df.drop("charges", axis=1)
y = df["charges"]

# Numerical and categorical columns
numerical_features = ["age", "bmi", "children"]
categorical_features = ["sex", "smoker", "region"]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ]
)

# Machine Learning pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ]
)

# Train and test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model.fit(X_train, y_train)

# Model evaluation
y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

# Display model performance
st.subheader("Model Performance")

col1, col2 = st.columns(2)

col1.metric("R² Score", round(r2, 3))
col2.metric("Mean Absolute Error", round(mae, 2))

st.divider()

# User input section
st.subheader("Enter Customer Details")

age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    value=25
)

sex = st.selectbox(
    "Gender",
    ["male", "female"]
)

bmi = st.number_input(
    "BMI",
    min_value=10.0,
    max_value=60.0,
    value=25.0,
    step=0.1
)

children = st.number_input(
    "Number of Children",
    min_value=0,
    max_value=10,
    value=0
)

smoker = st.selectbox(
    "Smoking Status",
    ["no", "yes"]
)

region = st.selectbox(
    "Region",
    ["southwest", "southeast", "northwest", "northeast"]
)

# Prediction button
if st.button("Predict Insurance Charges"):

    input_data = pd.DataFrame({
        "age": [age],
        "sex": [sex],
        "bmi": [bmi],
        "children": [children],
        "smoker": [smoker],
        "region": [region]
    })

    prediction = model.predict(input_data)[0]

    st.success(
        "Estimated Insurance Charges: "
        + f"${prediction:,.2f}"
    )

    st.caption(
        "This is a machine learning estimate, "
        "not an actual insurance quotation."
    )

# Dataset preview
with st.expander("View Original Insurance Dataset"):
    st.dataframe(df)

st.divider()
st.caption("Built with Python, Pandas, Scikit-learn and Streamlit.")