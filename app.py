import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load('land_model.pkl')

# App title
st.title("Land Price Predictor")

# User inputs
area = st.number_input("Land Area (sq.m)", min_value=0.0, value=300.0)
tenure = st.selectbox("Land Tenure Type", ["Freehold", "Customary"])
use_type = st.selectbox("Land Use Type", ["Residential", "Commercial"])
dist_cbd = st.number_input("Distance to CBD (km)", min_value=0.0, value=2.0)
dist_road = st.number_input("Distance to Road (km)", min_value=0.0, value=0.5)
amenities = st.number_input("Amenities within 1km", min_value=0, value=8)

# Predict button
if st.button("Predict Price"):
    input_data = pd.DataFrame({
        'Land Area(sq.mtrs)': [area],
        'Land Tenure Type': [tenure],
        'Land Use Type': [use_type],
        'Distance to CBD (km)': [dist_cbd],
        'Distance to Road (km)': [dist_road],
        'Amenities count within 1km.': [amenities]
    })
    prediction = model.predict(input_data)[0]
    st.success(f"Predicted Sale Price: {prediction:,.0f} UGX")

# Optional: Add UX touches
st.markdown("---")
st.write("Based on historical data from Laroo. Predictions are estimates.")