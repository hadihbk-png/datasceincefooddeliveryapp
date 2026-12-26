"""Streamlit front end for the delivery-time model.

Local:            streamlit run streamlit_app.py
Streamlit Cloud:  main file = streamlit_app.py, Python 3.11
"""
from __future__ import annotations

import streamlit as st

from predict import load_model, predict_minutes

st.set_page_config(page_title="Delivery time estimator · Dubai", page_icon="🛵", layout="centered")


@st.cache_resource
def get_model():
    return load_model()


try:
    model = get_model()
except Exception as e:  # show the real cause on the page instead of a blank failure
    st.error("The model could not be loaded. Details below. Please share them with the maintainer.")
    st.exception(e)
    st.stop()
typical_err = round(model["cv_rmse"], 1)

st.title("How long will this delivery take?")
st.caption("Enter the order details to get an estimated delivery time in minutes.")

AREAS = ["Al Barsha", "Business Bay", "Deira", "Downtown Dubai", "Dubai Marina",
         "Dubai Silicon Oasis", "Jumeirah", "Jumeirah Village Circle"]
FOODS = ["Burgers", "Desserts", "Fried chicken", "Grills", "Pizza", "Salads", "Sandwiches", "Seafood"]
TIMES = ["Morning", "Lunch", "Afternoon", "Evening", "Late night"]
VEHICLES = ["Motorbike", "Car", "Bicycle"]
TRAFFIC = ["Unknown", "Low", "Medium", "High"]
WEATHER = ["Unknown", "Clear", "Extreme heat", "Sandstorm", "Rain", "Fog"]

with st.form("order"):
    c1, c2 = st.columns(2)
    area = c1.selectbox("Area", AREAS, index=AREAS.index("Dubai Marina"))
    food = c2.selectbox("Food type", FOODS, index=FOODS.index("Pizza"))
    tod = c1.selectbox("Time of day", TIMES, index=TIMES.index("Evening"))
    vehicle = c2.selectbox("Vehicle", VEHICLES)
    dist = c1.number_input("Distance (km)", min_value=0.1, max_value=100.0, value=4.0, step=0.1)
    items = c2.number_input("Items in order", min_value=1, max_value=50, value=2, step=1)
    traffic = c1.selectbox("Traffic (optional)", TRAFFIC, index=TRAFFIC.index("Medium"))
    weather = c2.selectbox("Weather (optional)", WEATHER, index=WEATHER.index("Clear"))
    submitted = st.form_submit_button("Estimate delivery time", type="primary", use_container_width=True)

if submitted:
    order = {
        "area": area, "food_type": food, "time_of_day": tod, "vehicle_type": vehicle,
        "distance_km": dist, "items_in_order": int(items),
        "traffic_level": None if traffic == "Unknown" else traffic,
        "weather": None if weather == "Unknown" else weather,
    }
    try:
        minutes = predict_minutes(order)
        st.metric("Estimated delivery time", f"{minutes} min")
        st.caption(f"Typical error is about ±{typical_err} min. Unusual delays (restaurant backlogs, "
                   "courier issues) are not in the data and can make a delivery much longer.")
    except ValueError as e:
        st.error(f"Could not estimate: {e}")

with st.expander("About this model"):
    st.write("**Model:** stacked ensemble of CatBoost, LightGBM and Ridge regression")
    st.write(f"**Cross-validated RMSE:** {model['cv_rmse']:.2f} min · **Test RMSE:** {model['test_rmse']:.2f} min")
    st.write("Trained on ~9,800 cleaned Dubai food-delivery orders. See report.md in the repository for details.")
