import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    # Write code here
    X = [[row[i] for row in A] for i in range(len(A[0]))]
    return np.array(X)
    pass
