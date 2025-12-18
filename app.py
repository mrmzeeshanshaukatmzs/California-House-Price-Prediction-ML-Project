# Creating APIs in this file 
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import pickle
import numpy as np
import pandas as pd
from typing import List


# Initializing FastAPI app
app = FastAPI(
    title="House Price Prediction API",
    description="API for predicting house prices using a trained Linear Regression model",
    version="1.0.0"
)


# Loading the trained model and scaler
try:
    with open('linear_regression_model.pkl', 'rb') as file:
        model = pickle.load(file)

    with open('scaler.pkl', 'rb') as file:
        scaler = pickle.load(file)

    print("Model and scaler loaded successfully!")

except FileNotFoundError as e:
    print(f"Error loading model or scaler: {e}")
    print("Please ensure you have run the training notebook and saved the model file.")


class HouseFeatures(BaseModel):
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float


# Defining the output model
class PredictionResponse(BaseModel):
    """Response model for predictions"""
    predicted_price: float
    input_features: dict


@app.get("/", response_class=HTMLResponse)
async def root():
    """Root endpoint with a user-friendly HTML page"""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>House Price Prediction API</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                background: #f9f9f9;
                margin: 0;
                padding: 0;
            }
            .container {
                max-width: 500px;
                margin: 60px auto;
                background: #fff;
                border-radius: 10px;
                box-shadow: 0 2px 8px rgba(0,0,0,0.1);
                padding: 32px 40px;
                text-align: center;
            }
            h1 {
                color: #2d6cdf;
                margin-bottom: 10px;
            }
            p {
                color: #444;
                margin-bottom: 24px;
            }
            a.button {
                display: inline-block;
                padding: 12px 28px;
                background: #2d6cdf;
                color: #fff;
                border-radius: 6px;
                text-decoration: none;
                font-size: 1.1em;
                font-weight: bold;
                transition: background 0.25s ease;
            }
            a.button:hover {
                background: #174ea6;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🏠 House Price Prediction API</h1>
            <p>Welcome! This API predicts California house prices using a machine learning model.
Students: Click below to explore and test the API endpoints.</p>
            <a href="/docs" class="button">Start Predicting</a>
        </div>
    </body>
    </html>
    """


@app.post("/predict", response_model=PredictionResponse)
async def predict_house_price(features: HouseFeatures):
    """
    Predict house price based on input features.

    Args:
        features (HouseFeatures): Object containing all required house features.

    Returns:
        PredictionResponse: Predicted price and input features.
    """
    try:
        # Converting input to numpy array
        input_data = np.array([[
            features.MedInc,
            features.HouseAge,
            features.AveRooms,
            features.AveBedrms,
            features.Population,
            features.AveOccup,
            features.Latitude,
            features.Longitude
        ]])

        # Scaling the input data using the saved scaler
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]

        # Converting prediction to a more readable format (multiply by 100,000 for actual price)
        predicted_price = float(prediction * 100000)

        return PredictionResponse(
            predicted_price=predicted_price,
            input_features=features.dict()
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


# Example usage and testing
if __name__ == "__main__":
    import uvicorn

    # Running the server
    uvicorn.run(app, host="127.0.0.1", port=8000)
