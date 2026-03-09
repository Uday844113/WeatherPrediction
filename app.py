import streamlit as st
import pickle
import os
import matplotlib.pyplot as plt

st.set_page_config(page_title="AI Weather Prediction", page_icon="🌦️")

st.title("🌦️ AI Weather Prediction Dashboard")
st.write("Predict weather conditions using a Machine Learning model.")

model_path = os.path.join(os.path.dirname(__file__), "wp.pkl")

with open(model_path, "rb") as file:
    model = pickle.load(file)

st.sidebar.title("Project Information")
st.sidebar.write("Model: Machine Learning Classifier")
st.sidebar.write("Author: Uday Kumar")
st.sidebar.write("Built with: Streamlit + Scikit-learn")

st.subheader("Enter Weather Parameters")

col1, col2 = st.columns(2)

with col1:
    precipitation = st.slider("Precipitation (mm)", 0.0, 100.0, 10.0)
    max_temp = st.slider("Max Temperature (°C)", -10.0, 50.0, 25.0)

with col2:
    min_temp = st.slider("Min Temperature (°C)", -10.0, 40.0, 15.0)
    wind_speed = st.slider("Wind Speed (km/h)", 0.0, 50.0, 10.0)

if st.button("Predict Weather"):

    input_data = [[precipitation, max_temp, min_temp, wind_speed]]

    prediction = model.predict(input_data)[0]

    icons = {
        "rain": "🌧️",
        "sun": "☀️",
        "cloudy": "☁️",
        "snow": "❄️",
        "drizzle": "🌦️"
    }

    icon = icons.get(prediction.lower(), "🌤️")

    st.success(f"Predicted Weather: {prediction} {icon}")

    if precipitation > 50:
        st.warning("⚠️ Heavy rain expected")
    elif wind_speed > 35:
        st.warning("⚠️ Strong winds expected")
    else:
        st.info("Weather conditions look normal")

    st.subheader("Weather Feature Visualization")

    features = ["Precipitation", "Max Temp", "Min Temp", "Wind Speed"]
    values = [precipitation, max_temp, min_temp, wind_speed]

    fig, ax = plt.subplots()
    ax.bar(features, values)
    ax.set_ylabel("Values")

    st.pyplot(fig)