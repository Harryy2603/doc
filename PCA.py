import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import numpy as np

def pca_experiment():
    print("\n--- Principle Component Analysis (PCA)")
    data = {
        # F1 and F2 are highly correlated; F3 and F4 are less so/random
        'F1_HighCorr': [10, 12, 9, 11, 8, 13, 10, 9],
        'F2_HighCorr': [1, 2, 0, 1.5, -0.5, 2.5, 1.2, 0.8],
        'F3_LowCorr': [5, 5.5, 6, 4.5, 7, 3, 5, 6.5],
        'F4_LowCorr': [20, 18, 22, 19, 21, 17, 20, 23]
    }
    df = pd.DataFrame(data)
    X = df.values
    
    # 1. Standardize the data (crucial for PCA)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 2. Implement PCA
    pca = PCA(n_components=None)
    pca.fit(X_scaled)
    
    print("\nPCA Results:")
    print(f"  Original Feature Dimensions: {X.shape[1]}")
    
    explained_variance = pca.explained_variance_ratio_
    print("\nExplained Variance Ratio by Component (Scree Plot Data):")
    for i, var in enumerate(explained_variance):
        print(f"  PC{i+1}: {var:.4f}")
    
    print(f"\nConclusion: PC1 alone captures {explained_variance[0]*100:.2f}% of the variance.")
    
    # Plot the Explained Variance (Scree Plot)
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(explained_variance) + 1), explained_variance, marker='o', linestyle='--')
    plt.title('Explained Variance by Principal Component (Scree Plot)')
    plt.xlabel('Principal Component Index')
    plt.ylabel('Explained Variance Ratio')
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    pca_experiment()