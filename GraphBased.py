import pandas as pd
from sklearn.cluster import SpectralClustering
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

def spectral_clustering_experiment():
    print("\n--- Graph-Based Clustering (Spectral) ---")
    data = {
        'X_Coord': [1, 1.2, 0.8, 1.1, 5, 5.2, 5.5, 5.1, 10, 10.3, 10.1, 10.4, 3, 8],
        'Y_Coord': [1, 1.1, 0.9, 1.2, 5, 5.1, 5.4, 5.3, 1, 1.1, 0.9, 1.2, 5, 3],
    }
    df = pd.DataFrame(data)
    X = df[['X_Coord', 'Y_Coord']].values
    
    # Implement Spectral Clustering (n_clusters must be specified)
    n_clusters = 3 
    model = SpectralClustering(n_clusters=n_clusters, random_state=42, affinity='nearest_neighbors')
    labels = model.fit_predict(X)
    
    print("\nClustering Results:")
    print(f"  Target Number of Clusters: {n_clusters}")
    print(f"  Cluster Labels: {labels}")

    # Calculate Silhouette Score
    silhouette_avg = silhouette_score(X, labels)
    print(f"  Silhouette Score: {silhouette_avg:.4f}")
    
    # Plot the results
    plt.figure(figsize=(8, 6))
    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', s=100)
    plt.title(f'Spectral Clustering (k={n_clusters})')
    plt.xlabel('X_Coord')
    plt.ylabel('Y_Coord')
    plt.show()

if __name__ == "__main__":
    spectral_clustering_experiment()