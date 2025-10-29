import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

def svm_experiment():
    print("\n--- SVM Algorithm")
    data = {
        'Weight': [150, 160, 170, 120, 130, 140, 180, 110],
        'Size': [7.0, 7.5, 8.0, 6.0, 6.5, 7.0, 8.5, 5.5],
        'Sweetness': [8, 7, 9, 4, 5, 3, 9, 2],
        'Fruit_Type': [0, 0, 0, 1, 1, 1, 0, 1] # 0: Apple, 1: Orange
    }
    df = pd.DataFrame(data)
    
    # Use only 2 features for 2D plotting of the hyperplane
    X = df[['Weight', 'Size']]
    y = df['Fruit_Type']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)
    
    # Implement SVM with a linear kernel
    model = SVC(kernel='linear', C=10, random_state=42) # Increased C for clear boundary
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\nEvaluation Metrics:")
    print(f"  SVM (Linear Kernel) Accuracy: {accuracy:.4f}")
    
    # Plotting the Hyperplane
    plt.figure(figsize=(8, 6))
    
    # Scatter plot of the data points
    plt.scatter(X['Weight'], X['Size'], c=y, cmap=plt.cm.coolwarm, s=100)
    
    # Get the coefficients for the linear decision boundary: w0*x + w1*y + b = 0
    w = model.coef_[0]
    b = model.intercept_[0]
    
    # Create the x-values for the line
    x_min, x_max = X['Weight'].min() - 10, X['Weight'].max() + 10
    x_points = np.linspace(x_min, x_max)
    
    # Calculate y-values for the hyperplane (decision boundary)
    # y = (-w[0]/w[1]) * x - (b/w[1])
    y_decision = (-w[0] / w[1]) * x_points - (b / w[1])
    
    # Calculate y-values for the two margins
    y_margin_plus = y_decision + 1 / w[1]
    y_margin_minus = y_decision - 1 / w[1]
    
    # Plot the Hyperplane and Margins
    plt.plot(x_points, y_decision, 'k-', label='Decision Boundary')
    plt.plot(x_points, y_margin_plus, 'k--', label='Margins')
    plt.plot(x_points, y_margin_minus, 'k--')
    
    plt.title('SVM with Linear Kernel: Decision Boundary')
    plt.xlabel('Weight')
    plt.ylabel('Size')
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    svm_experiment()