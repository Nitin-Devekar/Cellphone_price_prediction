import streamlit as st
import joblib
import numpy as np  

# Load the trained model and scaler
model = joblib.load('Cellphone_price_prediction_model.pkl')
scaler = joblib.load('Cellphone_price_scaler.pkl')

# Define the Streamlit app title
title = "Cellphone Price Prediction"
st.title(title) 

# Create input fields for the features
mobile_wt = st.number_input('Mobile Weight (grams)', min_value=0, max_value=500, step=1)
resoloution = st.number_input('Resolution (Pixels)', min_value=0,  step=1)
ppi = st.number_input('Pixels Per Inch (PPI)', min_value=0, max_value=800,  step=1)

# Standard smartphone CPU core layouts (Dual, Quad, Hexa, Octa, Deca)
cpu_core = st.selectbox('CPU Cores', options=[2, 4, 6, 8, 10])
cpu_freq = st.number_input('CPU Frequency (GHz)', min_value=0.5, max_value=4.0, value=2.4, step=0.1)

# Real-world memory and RAM steps (removed extreme non-smartphone values like 1024GB RAM)
internal_mem = st.selectbox("Internal Memory (GB)", options=[4, 8, 16, 32, 64, 128, 256, 512, 1024], index=5)
ram = st.selectbox("RAM (GB)", options=[1, 2, 3, 4, 6, 8, 12, 16, 24, 32], index=5)

# Standard modern megapixel configurations
Rear_Cam = st.selectbox('Rear Camera (MP)', options=[0, 2, 5, 8, 12, 13, 16, 32, 48, 50, 64, 108, 200], index=9)
Front_Cam = st.selectbox('Front Camera (MP)', options=[0, 2, 5, 8, 12, 13, 16, 32, 48, 50, 64], index=4)

battery = st.number_input('Battery Power (mAh)', min_value=1000, max_value=10000, value=5000, step=50)

# Thickness is more precisely measured in millimetres (mm) rather than centimetres (cm)
thickness = st.number_input('Mobile Thickness (mm)', min_value=4.0, max_value=20.0,  step=0.1)



# Create a button to trigger the prediction
if st.button('Predict Price'):
    # Prepare the input data using the correct variable names from above
    input_data = np.array([[
        mobile_wt,
    resoloution,
    ppi,
    cpu_core,
    cpu_freq,
    internal_mem,
    ram,
    Rear_Cam,
    Front_Cam,
    battery,
    thickness,
        
    ]])
    
    # Scale the input data using the loaded scaler
    input_data_scaled = scaler.transform(input_data)

    # Make the prediction using the loaded model
    prediction = model.predict(input_data_scaled)
    
    # Display the predicted price
    predicted_val = float(prediction[0])

    st.success(f'Predicted Price: **${predicted_val:,.2f}**')
