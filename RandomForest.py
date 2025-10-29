import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

def random_forest_experiment():
    print("\n---Random Forest Algorithm")
    data = {
        'Hours_Studied': [1, 3, 5, 2, 6, 7, 4, 8, 1, 9],
        'Attendance': [80, 95, 90, 70, 98, 92, 85, 99, 65, 95],
        'Previous_Grade': [50, 70, 80, 45, 85, 75, 60, 90, 30, 88],
        'Pass_Fail': [0, 1, 1, 0, 1, 1, 1, 1, 0, 1] # 0: Fail, 1: Pass
    }
    df = pd.DataFrame(data)
    X = df[['Hours_Studied', 'Attendance', 'Previous_Grade']]
    y = df['Pass_Fail']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\nEvaluation Metrics:")
    print(f"  Random Forest Accuracy Score: {accuracy:.4f}")

    # Feature Importance (the basis for your plot)
    feature_importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\nFeature Importances:")
    print(feature_importance)
    print("\nExplanation:")
    print("The Y-axis (Importance Score) shows how much each feature (e.g., Attendance) contributed to the model's predictive power.")
    
    # Plot Feature Importance
    plt.figure(figsize=(8, 5))
    feature_importance.plot(kind='bar')
    plt.title('Random Forest Feature Importance')
    plt.ylabel('Importance Score (Contribution to Model)')
    plt.xticks(rotation=0)
    plt.show()

if __name__ == "__main__":
    random_forest_experiment()