
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Traffic Congestion Prediction",
    page_icon="🚦",
    layout="wide"
)

# Load model
model = joblib.load("models/random_forest.pkl")

# Dashboard heading
st.title("🚦 Traffic Congestion Prediction System")
st.write("Predict traffic volume using machine learning.")

st.subheader("Enter Traffic Details")

# User inputs
hour = st.slider("Hour of the day", 0, 23, 12)

temp = st.number_input("Temperature (Kelvin)", value=280.0)
rain = st.number_input("Rain (mm)", min_value=0.0, value=0.0)
snow = st.number_input("Snow (mm)", min_value=0.0, value=0.0)
clouds = st.slider("Cloud coverage (%)", 0, 100, 50)

# Holiday selection
holiday_options = [
    "None",
    "Columbus Day",
    "Veterans Day",
    "Thanksgiving Day",
    "Christmas Day",
    "New Years Day",
    "Washingtons Birthday",
    "Memorial Day",
    "Independence Day",
    "Labor Day",
    "State Fair"
]

holiday = st.selectbox("Select Holiday", holiday_options)

# Weather selection
weather = st.selectbox(
    "Weather",
    ["Clear", "Clouds", "Rain", "Snow", "Mist", "Drizzle", "Fog"]
)

# Prediction
if st.button("Predict Traffic"):

    input_data = pd.DataFrame([{
        "holiday": holiday,
        "temp": temp,
        "rain_1h": rain,
        "snow_1h": snow,
        "clouds_all": clouds,
        "weather_main": weather,
        "hour": hour,
        "day": 15,
        "month": 6,
        "day_of_week": 2,
        "is_weekend": 0
    }])

    # Display selected input
    st.write("Selected Holiday:", holiday)
    st.write("Model Input:")
    st.dataframe(input_data)

    # Predict traffic
    prediction = model.predict(input_data)
    traffic = prediction[0]

    st.metric(
        "Predicted Traffic Volume",
        f"{traffic:.0f} vehicles"
    )

    # Traffic classification
    if traffic <= 1193:
        st.success("Low Traffic 🟢")

    elif traffic <= 3380:
        st.info("Moderate Traffic 🟡")

    elif traffic <= 4933:
        st.warning("High Traffic 🟠")

    else:
        st.error("Very High Traffic 🔴")

# Traffic Analytics
st.divider()
st.header("📊 Traffic Data Analysis")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Traffic Volume Distribution")
    st.image("reports/graphs/traffic_distribution.png")

with col2:
    st.subheader("Average Traffic by Hour")
    st.image("reports/graphs/hourly_traffic.png")

st.subheader("Traffic by Day of Week")
st.image("reports/graphs/weekly_traffic.png")

