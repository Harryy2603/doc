import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

def dbscan_experiment():
    print("\n--- 7. DBSCAN Clustering Experiment ---")
    # Dataset with clear clusters and some noise/outliers
    data = {
        'X_Coord': [1, 1.2, 0.8, 1.1, 5, 5.2, 5.5, 5.1, 10, 10.3, 10.1, 10.4, 3, 8],
        'Y_Coord': [1, 1.1, 0.9, 1.2, 5, 5.1, 5.4, 5.3, 1, 1.1, 0.9, 1.2, 5, 3],
    }
    df = pd.DataFrame(data)
    X = df[['X_Coord', 'Y_Coord']].values
    
    # Implement DBSCAN (eps=maximum distance, min_samples=density)
    model = DBSCAN(eps=0.5, min_samples=3)
    model.fit(X)
    labels = model.labels_ # Cluster labels (-1 for noise)
    
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    
    print("\nClustering Results:")
    print(f"  Estimated Number of Clusters: {n_clusters}")
    print(f"  Cluster Labels (Noise is -1): {labels}")

    # Calculate Silhouette Score (requires more than 1 cluster)
    if n_clusters > 1:
        silhouette_avg = silhouette_score(X, labels)
        print(f"  Silhouette Score: {silhouette_avg:.4f}")
    else:
        print("  Silhouette Score not calculated (too few clusters/too much noise).")
    
    # Plot the results
    plt.figure(figsize=(8, 6))
    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', s=100)
    plt.title(f'DBSCAN Clustering (Clusters: {n_clusters})')
    plt.xlabel('X_Coord')
    plt.ylabel('Y_Coord')
    plt.show()

if __name__ == "__main__":
    dbscan_experiment()