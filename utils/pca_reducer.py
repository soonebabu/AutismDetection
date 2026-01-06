"""
Reduce features using PCA
Cuts features by half while keeping important info
"""

from sklearn.decomposition import PCA
import numpy as np

def reduce_features_pca(features, variance_keep=0.5):
    """
    Use PCA to reduce number of features
    variance_keep: how much variance to keep (0.5 = 50%)
    Returns reduced features and PCA object
    """
    print("\n--- Starting PCA Reduction ---")
    print(f"Original features: {features.shape}")
    print(f"Keeping {variance_keep*100}% of variance")
    
    # Figure out how many components needed
    # First do a quick PCA to see variance
    test_pca = PCA()
    test_pca.fit(features)
    
    # Calculate cumulative variance
    cumsum = np.cumsum(test_pca.explained_variance_ratio_)
    
    # Find where we reach target variance
    n_components = np.where(cumsum >= variance_keep)[0][0] + 1
    
    print(f"Need {n_components} components for {variance_keep*100}% variance")
    
    # Now do real PCA with that many components
    pca = PCA(n_components=n_components)
    features_reduced = pca.fit_transform(features)
    
    print(f"Reduced features: {features_reduced.shape}")
    
    # Check actual variance kept
    actual_variance = np.sum(pca.explained_variance_ratio_)
    print(f"Actual variance kept: {actual_variance:.3f}")
    
    return features_reduced, pca

def apply_pca_transform(pca_obj, features):
    """
    Apply existing PCA to new data
    """
    return pca_obj.transform(features)