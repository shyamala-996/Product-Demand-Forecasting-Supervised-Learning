# Predict product sales using historical data
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Historical Data
# Features: [Ad_Spend, Discount, Season, Previous_Sales]
X = np.array([
    [1000, 10, 1, 200],
    [1500, 20, 2, 250],
    [800, 5, 1, 180],
    [2000, 25, 3, 300],
    [1200, 15, 2, 230],
    [1800, 18, 3, 270]
])
print("Ad_Spend, Discount, Season, Previous_Sales: \n", X)

# Target: Sales
y = np.array([250, 320, 210, 400, 280, 350])
print("Sales:", y)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

print("R2 Score:", r2_score(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))

# Predict new sales
new_data = np.array([[1600, 15, 2, 260]])
predicted_sales = model.predict(new_data)

print("Predicted Sales:", predicted_sales[0])
