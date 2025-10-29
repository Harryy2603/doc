import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

def logistic_regression_experiment():
    print("\n--- Logistic Regression")
    data = {
        'Tumor_Size': [0.5, 1.2, 2.1, 0.8, 3.5, 4.0, 1.5, 2.5, 3.0, 0.7],
        'Age': [30, 45, 55, 32, 60, 65, 40, 50, 58, 35],
        'Malignant': [0, 0, 1, 0, 1, 1, 0, 1, 1, 0] # 0: Benign, 1: Malignant
    }
    df = pd.DataFrame(data)
    
    # We use only Tumor_Size for a simple 2D probability plot
    X = df[['Tumor_Size']] 
    y = df['Malignant']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    model = LogisticRegression(random_state=42)
    model.fit(X_train, y_train)
    
    # Predict and Evaluate (using the test set)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\nEvaluation Metrics:")
    print(f"  Accuracy Score: {accuracy:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))
    
    # Plot the Sigmoid Curve
    plt.figure(figsize=(8, 5))
    
    # 1. Create a range of x values for the smooth curve
    X_plot = np.linspace(X['Tumor_Size'].min(), X['Tumor_Size'].max(), 300).reshape(-1, 1)
    # 2. Predict the probability of the positive class (Malignant=1)
    y_plot_proba = model.predict_proba(X_plot)[:, 1]
    
    plt.scatter(df['Tumor_Size'], df['Malignant'], color='blue', label='Actual Data (0 or 1)')
    plt.plot(X_plot, y_plot_proba, color='red', linewidth=2, label='Sigmoid Probability Curve')
    
    plt.title('Logistic Regression: Sigmoid Curve')
    plt.xlabel('Tumor Size')
    plt.ylabel('Probability of Malignant (P=1)')
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    logistic_regression_experiment()