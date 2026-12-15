import numpy as np

def leaky_relu(x: list | float, alpha: float = 0.01) -> np.ndarray:
    """
    Returns elementwise Leaky ReLU values as a NumPy array matching the input shape.
    """
    # Write code here
    out = np.array(x, dtype=np.float64, copy=True)
    out[out < 0] *= alpha
    return out