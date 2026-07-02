import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Lung Capacity Predictor",
    page_icon="🫁",
    layout="wide"
)

# -----------------------------
# Title
# -----------------------------
st.title("🫁 Lung Capacity Prediction App")
st.write("This app uses a Ridge Regression model to predict lung capacity based on age, height, gender, and smoking status.")

# -----------------------------
# Train Model
# -----------------------------
@st.cache_resource
def train_ridge_model(file_path):

    # Load dataset
    df = pd.read_csv(file_path)

    # Remove duplicates
    df = df.drop_duplicates()

    # Features & Target
    X = df.drop(columns=["LungCap"])
    y = df["LungCap"]

    # One Hot Encoding
    X_encoded = pd.get_dummies(
        X,
        columns=["Gender", "Smoke"],
        drop_first=True
    )

    # Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded,
        y,
        test_size=0.2,
        random_state=42
    )

    # Scaling
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    # Model
    model = Ridge(alpha=10.0)

    model.fit(X_train_scaled, y_train)

    return model, scaler, X_encoded.columns


# -----------------------------
# Load Dataset Automatically
# -----------------------------
try:

    data_file = "LungCapData2.csv"

    model, scaler, expected_columns = train_ridge_model(data_file)

except Exception as e:

    st.error(f"Error Loading Dataset:\n{e}")

    st.stop()

st.markdown("---")

# -----------------------------
# Prediction Inputs
# -----------------------------
st.subheader("💡 Enter Subject Information for Prediction")

col1, col2 = st.columns(2)

with col1:

    age = st.number_input(
        "Age (Years)",
        min_value=1,
        max_value=100,
        value=10,
        step=1
    )

    height = st.number_input(
        "Height (Inches)",
        min_value=10.0,
        max_value=100.0,
        value=61.0,
        step=0.5
    )

with col2:

    gender = st.selectbox(
        "Gender",
        ["male", "female"]
    )

    smoke = st.selectbox(
        "Does the subject smoke?",
        ["no", "yes"]
    )

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔮 Predict Lung Capacity"):

    input_data = pd.DataFrame([{
        "Age": age,
        "Height": height,
        "Gender": gender,
        "Smoke": smoke
    }])

    # One Hot Encoding
    input_encoded = pd.get_dummies(
        input_data,
        columns=["Gender", "Smoke"]
    )

    # Match training columns
    input_final = input_encoded.reindex(
        columns=expected_columns,
        fill_value=0
    )

    # Scaling
    input_scaled = scaler.transform(input_final)

    # Prediction
    prediction = model.predict(input_scaled)[0]

    st.markdown("---")

    st.success(f"### 🫁 Predicted Lung Capacity: **{prediction:.3f}**")
