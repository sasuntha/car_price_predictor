# app.py
import streamlit as st
import pandas as pd
import pickle
from datetime import datetime

# Load trained model
with open("sri_lanka_car_price_predictor.pkl", "rb") as f:
    model = pickle.load(f)

st.set_page_config(page_title="Sri Lanka Car Price Predictor", page_icon="🚗", layout="centered")
st.title("🚗 Sri Lanka Car Price Predictor")

st.markdown("""
Predict the estimated price of a used car in Sri Lanka based on specifications.
""")

# --- Sidebar: Car Details ---
st.sidebar.header("Car Details Input")

brand = st.sidebar.selectbox("Brand", ['TOYOTA', 'NISSAN', 'SUZUKI', 'MITSUBISHI', 'KIA', 'HYUNDAI', 'AUDI', 'BMW', 'OTHER'])
model_name = st.sidebar.text_input("Model (e.g., Corolla, A1)", "Corolla")
yom = st.sidebar.number_input("Year of Manufacture", 1980, datetime.now().year, 2018)
engine = st.sidebar.number_input("Engine Capacity (cc)", 600, 5000, 1500)
gear = st.sidebar.selectbox("Gear", ["Automatic", "Manual"])
fuel = st.sidebar.selectbox("Fuel Type", ["Petrol", "Other"])
mileage = st.sidebar.number_input("Mileage (KM)", 0, 500000, 45000)
date = st.sidebar.date_input("Listing Date", datetime(2023,1,1))
leasing = st.sidebar.checkbox("Leasing Available")

# Optional features
st.sidebar.markdown("### Additional Features")
ac = st.sidebar.checkbox("Air Condition")
ps = st.sidebar.checkbox("Power Steering")
pm = st.sidebar.checkbox("Power Mirror")
pw = st.sidebar.checkbox("Power Window")

# --- Transform input ---
gear_val = 1 if gear == "Automatic" else 0
fuel_val = 1 if fuel == "Petrol" else 0
date_val = pd.Timestamp(date).value // 10**9
car_age = datetime.now().year - yom
mileage_per_year = mileage / (car_age + 1)

input_data = pd.DataFrame([{
    "Brand": brand,
    "Model": model_name.upper(),
    "YOM": yom,
    "Engine (cc)": engine,
    "Gear": gear_val,
    "Fuel Type": fuel_val,
    "Millage(KM)": mileage,
    "Date": date_val,
    "AIR CONDITION": int(ac),
    "POWER STEERING": int(ps),
    "POWER MIRROR": int(pm),
    "POWER WINDOW": int(pw),
    "Leasing": int(leasing),
    "Car_Age": car_age,
    "Mileage_per_Year": mileage_per_year
}])

# --- Predict ---
if st.button("Predict Price"):
    try:
        prediction = model.predict(input_data)[0]
        st.success(f"💰 Estimated Price: LKR {prediction:,.0f}")
    except Exception as e:
        st.error(f"⚠️ Prediction failed: {e}")
