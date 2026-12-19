import numpy as np

def pearson_correlation(X: list) -> np.ndarray:
    """
    Returns the correlation matrix as a NumPy array.
    """
    # Write code here
    arr = np.asarray(X, dtype=np.float64)
    n_samples = arr.shape[0]


    centered = arr - np.mean(arr, axis=0, keepdims=True)
    covariance = (centered.T @ centered) / (n_samples - 1)


    std = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    std = np.where(np.all(arr == arr[0], axis=0), 0.0, std)
    denominator = np.outer(std, std)

    corr = np.full(covariance.shape, np.nan, dtype=np.float64)
    valid = denominator > 0.0
    corr[valid] = np.clip(covariance[valid] / denominator[valid], -1.0, 1.0)
    np.fill_diagonal(corr, np.where(std > 0.0, 1.0, np.nan))

    return corr
    pass