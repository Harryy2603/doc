import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt

def linear_regression_experiment():
    print("--- Linear Regression Experiment ---")
    
    # 1. Hardcoded Dataset (Small and Simple)
    data = {
        'Hours_Studied': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        'Test_Score':    [40,  45,  55,  60,  65,  70,  80,  85,  90,  95]
    }
    df = pd.DataFrame(data)
    
    # 2. Define Features (X) and Target (y)
    # X needs to be a 2D array, so we use .values.reshape(-1, 1)
    X = df['Hours_Studied'].values.reshape(-1, 1)
    y = df['Test_Score'].values
    
    # 3. Split the data (optional but good practice)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    # 4. Implement and Train the Model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # 5. Predict and Evaluate
    y_pred = model.predict(X_test)
    
    # Metrics for Regression
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    
    print(f"\nModel Coefficients:")
    print(f"  Intercept: {model.intercept_:.2f}")
    print(f"  Slope (Hours_Studied): {model.coef_[0]:.2f}")
    
    print("\nEvaluation Metrics:")
    print(f"  R-squared (R2 Score): {r2:.4f}")
    print(f"  Mean Squared Error (MSE): {mse:.2f}")
    
    # 6. Plot the Results
    plt.figure(figsize=(8, 5))
    plt.scatter(X, y, color='blue', label='Actual Data Points')
    # Plot the full regression line
    plt.plot(X, model.predict(X), color='red', linewidth=2, label='Regression Line')
    plt.title('Linear Regression: Hours Studied vs Test Score')
    plt.xlabel('Hours Studied')
    plt.ylabel('Test Score')
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    linear_regression_experiment()