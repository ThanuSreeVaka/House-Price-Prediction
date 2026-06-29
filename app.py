import streamlit as st
import pickle
import numpy as np

# Load model
model = pickle.load(open("model.pkl", "rb"))

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 House Price Prediction")
st.write("Predict California house prices using Machine Learning.")

st.divider()

income = st.number_input("Median Income", min_value=0.0, value=3.5)
house_age = st.number_input("House Age", min_value=0.0, value=20.0)
rooms = st.number_input("Average Rooms", min_value=0.0, value=5.0)
bedrooms = st.number_input("Average Bedrooms", min_value=0.0, value=1.0)
population = st.number_input("Population", min_value=0.0, value=1000.0)
occupancy = st.number_input("Average Occupancy", min_value=0.0, value=3.0)
latitude = st.number_input("Latitude", value=34.0)
longitude = st.number_input("Longitude", value=-118.0)

if st.button("Predict House Price"):

    data = np.array([[income,
                      house_age,
                      rooms,
                      bedrooms,
                      population,
                      occupancy,
                      latitude,
                      longitude]])
    prediction = model.predict(data)

    st.success(f"🏡 Estimated House Price: ${prediction[0]*100000:,.2f}")
    st.balloons()

st.divider()

st.caption("Built using Python • Scikit-learn • Streamlit")