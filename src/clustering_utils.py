import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import os
from scipy.cluster.hierarchy import linkage, dendrogram, cophenet
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA

def compute_linkage_matrix(df_scaled, method='ward', metric='euclidean'):
    """
    Computes the hierarchical linkage matrix using SciPy.
    Note: 'ward' linkage only works with 'euclidean' metric.
    """
    if method == 'ward' and metric != 'euclidean':
        metric = 'euclidean'
    return linkage(df_scaled, method=method, metric=metric)

def calculate_cophenetic_correlation(Z, df_scaled):
    """
    Calculates the Cophenetic Correlation Coefficient, which evaluates
    how faithfully the dendrogram preserves the pairwise distances.
    """
    # Calculate cophenetic correlation coefficient
    c, coph_dists = cophenet(Z, pdist(df_scaled))
    return c

def create_dendrogram_fig(Z, labels=None, truncate_mode=None, p=30, threshold=None):
    """
    Generates a Matplotlib Figure representing the hierarchical clustering dendrogram.
    """
    # Create the figure with a transparent/clean styling
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Modern styling
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#64748b')
    ax.spines['bottom'].set_color('#64748b')
    ax.tick_params(colors='#64748b', labelsize=9)
    ax.grid(axis='y', linestyle=':', alpha=0.5)
    
    # Generate dendrogram
    dendrogram_info = dendrogram(
        Z,
        labels=labels,
        truncate_mode=truncate_mode,
        p=p,
        ax=ax,
        leaf_rotation=90.,
        leaf_font_size=9.,
        show_contracted=True,
        above_threshold_color='#64748b'
    )
    
    ax.set_title("Hierarchical Clustering Dendrogram", fontsize=14, fontweight='bold', color='#1e293b', pad=15)
    ax.set_xlabel("Sample Index or (Cluster Size)", fontsize=11, color='#1e293b', labelpad=10)
    ax.set_ylabel("Height / Distance Threshold", fontsize=11, color='#1e293b', labelpad=10)
    
    # Add distance cut threshold if supplied
    if threshold is not None:
        ax.axhline(y=threshold, color='#ef4444', linestyle='--', linewidth=2, label=f'Threshold Cut (h = {threshold:.2f})')
        ax.legend(loc='best', framealpha=0.8, edgecolor='#e2e8f0')
        
    plt.tight_layout()
    return fig

def fit_hierarchical_clustering(df_scaled, n_clusters=None, distance_threshold=None, linkage_type='ward', metric_type='euclidean'):
    """
    Fits Scikit-Learn AgglomerativeClustering.
    Note: To use distance_threshold, n_clusters must be set to None.
    """
    if linkage_type == 'ward' and metric_type != 'euclidean':
        metric_type = 'euclidean'
        
    # If using distance threshold, n_clusters must be None
    if distance_threshold is not None:
        model = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=distance_threshold,
            linkage=linkage_type,
            metric=metric_type
        )
    else:
        model = AgglomerativeClustering(
            n_clusters=n_clusters,
            distance_threshold=None,
            linkage=linkage_type,
            metric=metric_type
        )
        
    labels = model.fit_predict(df_scaled)
    return model, labels

def run_pca_projection(df_scaled, n_components=3):
    """
    Projects high-dimensional data into 2D or 3D space using PCA.
    """
    num_features = df_scaled.shape[1]
    n_comp = min(n_components, num_features)
    
    pca = PCA(n_components=n_comp)
    pca_result = pca.fit_transform(df_scaled)
    explained_variance = pca.explained_variance_ratio_
    
    return pca_result, explained_variance

def save_clustering_model(model, Z, features_used, scaling_method, cluster_names, filename):
    """
    Saves the trained model metadata in the models/ directory.
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(os.path.dirname(current_dir), 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    file_path = os.path.join(models_dir, filename)
    
    payload = {
        'model': model,
        'linkage_matrix': Z,
        'features_used': features_used,
        'scaling_method': scaling_method,
        'cluster_names': cluster_names
    }
    
    with open(file_path, 'wb') as f:
        pickle.dump(payload, f)
        
    return file_path
