import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

def confusion_matrix_experiment():
    print("\n--- Confusion Matrix ---")
    data = {
        'Feature_A': [1.0, 1.5, 2.0, 5.0, 5.5, 6.0, 1.2, 5.8],
        'Feature_B': [1.0, 2.0, 1.5, 5.0, 6.0, 5.5, 1.8, 5.2],
        'Class': [0, 0, 0, 1, 1, 1, 0, 1]
    }
    df = pd.DataFrame(data)
    X = df[['Feature_A', 'Feature_B']]
    y = df['Class']
    
    # Small dataset means we'll skip the split to get a more illustrative matrix
    # In a real scenario, use train_test_split
    X_train, X_test, y_train, y_test = X, X, y, y # Training and testing on the same set for guaranteed results
    
    model = KNeighborsClassifier(n_neighbors=3)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    # Generate the Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\nEvaluation Metrics:")
    print(f"  Accuracy Score: {accuracy:.4f}")
    print("\nConfusion Matrix (True/Predicted):\n", cm)
    
    # Interpret the Matrix
    print("\nInterpretation:")
    print(f"  True Positives (TP): {cm[1, 1]} (Correctly predicted Class 1)")
    print(f"  True Negatives (TN): {cm[0, 0]} (Correctly predicted Class 0)")
    print(f"  False Positives (FP): {cm[0, 1]} (Incorrectly predicted Class 1)")
    print(f"  False Negatives (FN): {cm[1, 0]} (Incorrectly predicted Class 0)")
    
    # Plot the Confusion Matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Class 0 Pred', 'Class 1 Pred'], 
                yticklabels=['Class 0 Actual', 'Class 1 Actual'])
    plt.title('Confusion Matrix Heatmap')
    plt.ylabel('Actual Class')
    plt.xlabel('Predicted Class')
    plt.show()

if __name__ == "__main__":
    confusion_matrix_experiment()