import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
print("All Libraries Installed successfully.")

# Setting random seed for reproducibility
np.random.seed(42)


# Data Loading
housing = fetch_california_housing(as_frame= True)  # as_frame=True returns the data as pandas DataFrames / Series instead of NumPy arrays
X = housing.data 
y = housing.target

print("Dataset Loaded Successfully!")
print(f"Features (X) Shape{X.shape}")
print(f"Features (Y) Shape{y.shape}")
print("\nDataset Description: ")
print(housing.DESCR[:500] + "...")

# Displaying Basic Information about Dataset
print("Features Names:")
print(X.columns.tolist())
print("\n First five rows of Feature (X):")
print(X.head())
print("\n Print five rows of Target (y):")
print(y.head())
print("\n Basic Statistics:")
print(X.describe())


# Data Exploration and Visualization
print("Checking for Missing Values in Features:")
print(X.isnull().sum())

# Basic Statistics
print("Target Variable Statistics:")
print(f"Mean of house values {y.mean():.2f} (in hundred of thousands)")
print(f"Median of house values {y.median():.2f} (in hundred of thousands)")
print(f"Min of house values {y.min():.2f} (in hundred of thousands)")
print(f"Max of house values {y.max():.2f} (in hundred of thousands)")


# Create Visualization
plt.figure(figsize=(15, 10))
plt.subplot(2, 3, 1)
plt.hist(y, bins=50, alpha=0.7, color='skyblue')
plt.title("Distribuiton of House Prices")
plt.xlabel("Price (in hundred of thousands)")
plt.ylabel('Frequency')


# Seeing Correlation using heatmap
plt.subplot(2, 3, 2)
correlation_matrix = X.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('Feature Correlation Matrix')

# Scatter plot: MedInc vs Price
plt.subplot(2, 3, 3)
plt.scatter(X['MedInc'], y, alpha=0.5, s=1)
plt.title('Median Income vs House Price')
plt.xlabel('Median Income')
plt.ylabel('House Price')

# Scatter plot: HouseAge vs Price
plt.subplot(2, 3, 4)
plt.scatter (X['HouseAge'], y, alpha=0.5, s=1)
plt.title('House Age vs House Price')
plt.xlabel('House Age')
plt.ylabel('House Price')
# Scatter plot: AveRooms vs Price
plt.subplot(2, 3, 5)
plt.scatter(X['AveRooms'], y, alpha=0.5, s=1)
plt.title('Average Rooms vs House Price')
plt.xlabel('Average Rooms')
plt.ylabel('House Price')

#Geographic plot
plt.subplot(2, 3, 6)
plt.scatter (X['Longitude'], X['Latitude'], c=y, cmap='viridis', alpha=0.6, s=1)
plt.colorbar(label='House Price')
plt.title('Geographic Distribution of House Prices')
plt.xlabel('Longitude')
plt.ylabel('Latitude')

plt.tight_layout()
plt.show()



# Data Preprocessing and Cleaning
X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=0.2, random_state=42, shuffle=True
)
print("Data split completed!")
print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"y_test shape: {y_test.shape}")

print(f"\nTraining set: {len (X_train)} samples {len(X_train)/len (X)*100:.1f}%)")
print(f"Test set: {len (X_test)} samples {len(X_test)/len (X)*100:.1f}%)")


# Scalling 
scaler = StandardScaler()
# Fit the scaler on training data and transform both training and test data
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled =  scaler.transform(X_test)
print("Feature scaling completed!")
print(f"\noriginal X_train statistics:")
print(f"Mean: {X_train.mean().mean():.3f}")
print(f"Std: {X_train.std().mean():.3f}")
print(f"\nScaled X_train statistics:")
print(f"Mean: {X_train_scaled.mean():.3f}")
print(f"Std: {X_train_scaled.std():.3f}")

print(f"\nScaled X_train statistics:")
print(f"Mean: {X_train_scaled.mean():.3f}")
print(f"Std: (X_train_scaled.std():.3f)")

print("\nFirst 5 rows of scaled X_train:")
print(X_train_scaled[:5])



# Model Training
model = LinearRegression()

print("Training the Linear Regression model.....")
#Training the model

model.fit(X_train_scaled, y_train)
print("Model training completed!")
print(f"\nModel coefficients: {model.coef_}")
print(f"Model intercept: {model.intercept_:.4f}")


# Model Evaluation
y_train_pred = model.predict(X_train_scaled)
y_test_pred = model.predict(X_test_scaled)

# Calculate evaluation metrics
train_mse = mean_squared_error(y_train, y_train_pred)
test_mse = mean_squared_error(y_test, y_test_pred)

train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)

# Print results
print("Model Evaluation Results:")
print("=" * 40)

print("Training Set:")
print(f" Mean Squared Error: {train_mse:.4f}")
print(f" R² Score: {train_r2:.4f}")

print("\nTest Set:")
print(f" Mean Squared Error: {test_mse:.4f}")
print(f" R² Score: {test_r2:.4f}")

print(f" Root Mean Squared Error: {np.sqrt(train_mse):.4f}")
print(f" R2 Score: {train_r2:.4f}")

print(f"\nTest Set:")
print(f" Mean Squared Error: {test_mse:.4f}")
print(f" Root Mean Squared Error: {np.sqrt(test_mse):.4f}")
print(f" R2 Score: {test_r2:.4f}")

print(f"\nModel Performance Summary:")
print(f"The model explains {test_r2*100:.1f}% of the variance in house prices.")
print(f"Average prediction error: ${np.sqrt(test_mse)*100:.0f}k")


# Visualize Prediction vs Actual Values
plt.figure(figsize=(15, 5))

# Training set predictions
plt.subplot(1, 3, 1)
plt.scatter(y_train, y_train_pred, alpha=0.5, s=1)
plt.plot([y_train.min(), y_train.max()],[y_train.min(), y_train.max()],'r--', lw=2)
plt.xlabel('Actual Prices')
plt.ylabel('Predicted Prices')
plt.title(f'Training Set\nR2 = {train_r2:.3f}')


# Test set predictions
plt.subplot(1, 3, 2)
plt.scatter(y_test, y_test_pred, alpha=0.5, s=1)
plt.plot([y_test.min(), y_test.max()],[y_test.min(), y_test.max()],'r--', lw=2)  # red dashed line, width=2
plt.xlabel('Actual Prices')
plt.ylabel('Predicted Prices')
plt.title(f'Test Set\nR²= {test_r2:.3f}')


#Residuals plot
# Residuals plot
plt.subplot(1, 3, 3)
# Compute residuals
residuals = y_test - y_test_pred
# Scatter plot of residuals vs predicted values
plt.scatter(y_test_pred, residuals, alpha=0.5, s=1)
plt.axhline(y=0, color='r', linestyle='--')  # reference line at 0
plt.xlabel('Predicted Prices')
plt.ylabel('Residuals')
plt.title('Residuals Plot')

plt.tight_layout()
plt.show()




# Saving the trained model using pickle
model_filename = 'linear_regression_model.pkl'
with open(model_filename, 'wb') as file:
   pickle.dump(model, file)

print(f"Trained model saved to{model_filename}")

#Save the scaler as well (very important for deployment!)
scaler_filename = 'scaler.pkl'
with open(scaler_filename, 'wb') as file:
   pickle.dump(scaler, file)

print(f"Scaler saved to {scaler_filename}")

#Verify that we can load the model back
print("\nVerifying saved files...")
with open (model_filename, 'rb') as file:
    loaded_model = pickle.load(file)
with open(scaler_filename, 'rb') as file:
    loaded_scaler = pickle.load(file)


print("Model and scaler loaded successfully for verification.")

#Testing the loaded model with a sample prediction
sample_prediction = loaded_model.predict(X_test_scaled[:1])
print(f"\nSample prediction with loaded model: ${sample_prediction [0]*100:.0f}k")
print(f"Actual value for sample: ${y_test.iloc[0]*100:.0f}k")
print(f"Prediction error: ${abs(sample_prediction[0] - y_test.iloc[0]) * 100:.0f}k")
