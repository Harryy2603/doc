import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

def decision_tree_experiment():
    print("\n--- 3. Decision Tree (ID3 Concept) Experiment (Final Corrected Code) ---")
    
    # Hardcoded Dataset using actual categorical labels
    data = {
        'Outlook': ['Sunny', 'Sunny', 'Overcast', 'Rainy', 'Rainy', 'Rainy', 'Overcast', 'Sunny', 'Sunny', 'Rainy'],
        'Temperature': [85, 80, 83, 70, 68, 65, 64, 72, 69, 75],
        'Humidity': [85, 90, 78, 96, 80, 70, 65, 95, 70, 80],
        'Play_Tennis': [0, 0, 1, 1, 1, 0, 1, 0, 1, 1] # 0: No, 1: Yes
    }
    df = pd.DataFrame(data)
    
    # 1. Correctly handle the categorical feature 'Outlook' using One-Hot Encoding
    df_encoded = pd.get_dummies(df, columns=['Outlook'], drop_first=False)
    
    # Define Features (X) and Target (y)
    X = df_encoded.drop('Play_Tennis', axis=1)
    y = df_encoded['Play_Tennis']
    
    # Use the full dataset for training/testing to ensure a complete, stable tree
    X_train, X_test, y_train, y_test = X, X, y, y
    
    # Implement Decision Tree using the 'entropy' criterion (ID3 concept)
    model = DecisionTreeClassifier(criterion='entropy', max_depth=4, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\nEvaluation Metrics:")
    print(f"  Accuracy Score (Trained on Full Set): {accuracy:.4f}")
    
    # Plot the Decision Tree (setting label='none' is the closest we can get to minimal labels)
    plt.figure(figsize=(18, 12))
    plot_tree(model, 
              filled=True, 
              feature_names=X.columns.tolist(),
              class_names=['No Play', 'Play'],
              rounded=True, 
              fontsize=10,
              # This parameter hides the metrics like entropy, value, and samples.
              # Only the split condition and the final class remain.
              label='none' ) 
    plt.title('Decision Tree (Entropy/ID3 Concept) with One-Hot Encoding - Minimal Labels')
    plt.show()

if __name__ == "__main__":
    decision_tree_experiment()