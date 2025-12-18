# 🏠 House Price Prediction API using FastAPI & Machine Learning

## 📌 Project Overview
This project demonstrates an **end-to-end Machine Learning pipeline** for predicting **California house prices** and deploying the trained model as a **RESTful API** using **FastAPI**.

The system includes:
- Data exploration and visualization
- Feature scaling and model training
- Model evaluation and persistence
- API deployment for real-time predictions

The API allows users to send house feature data and receive predicted house prices in real-time.

---

## 🚀 Key Features
- Trained **Linear Regression model** using the California Housing dataset
- **StandardScaler** for feature normalization
- **FastAPI** backend for high-performance API serving
- Interactive **Swagger UI** for testing endpoints
- User-friendly **HTML landing page**
- Fully reproducible ML pipeline
- Clean and modular code structure

---

## 🧠 Machine Learning Workflow
- Dataset: **California Housing Dataset** (Scikit-learn)
- Target Variable: Median house value (in hundred-thousands)
- Algorithm: **Linear Regression**
- Feature Scaling: **StandardScaler**
- Train-Test Split: 80% training, 20% testing
- Evaluation Metrics:
  - Mean Squared Error (MSE)
  - Root Mean Squared Error (RMSE)
  - R² Score

---

## 📊 Data Visualization & Analysis
The project includes extensive data exploration:
- Distribution of house prices
- Feature correlation heatmap
- Scatter plots for key features
- Geographic visualization (Latitude & Longitude)
- Prediction vs Actual value plots
- Residual analysis

---

## 🧾 Input Features
The model uses the following features:
- `MedInc` – Median income
- `HouseAge` – Median house age
- `AveRooms` – Average number of rooms
- `AveBedrms` – Average number of bedrooms
- `Population` – Block population
- `AveOccup` – Average house occupancy
- `Latitude` – Geographic latitude
- `Longitude` – Geographic longitude

---

## 📦 Project Structure
- `main.py` – FastAPI application and API endpoints
- `training_script.py` – Data processing, model training, and evaluation
- `linear_regression_model.pkl` – Saved trained model
- `scaler.pkl` – Saved feature scaler
- `README.md` – Project documentation

---

## 🔌 API Endpoints

### 🔹 Root Endpoint
- **GET /**  
- Displays a user-friendly HTML welcome page

### 🔹 Prediction Endpoint
- **POST /predict**
- Accepts house features as JSON
- Returns predicted house price

#### Sample Request
```json
{
  "MedInc": 5.2,
  "HouseAge": 20,
  "AveRooms": 6.5,
  "AveBedrms": 1.1,
  "Population": 1500,
  "AveOccup": 3.0,
  "Latitude": 34.05,
  "Longitude": -118.25
}
