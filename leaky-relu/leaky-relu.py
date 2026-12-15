import numpy as np

def leaky_relu(x: list | float, alpha: float = 0.01) -> np.ndarray:
    """
    Returns elementwise Leaky ReLU values as a NumPy array matching the input shape.
    """
    # Write code here
    f = []
    arr = np.asarray(x, dtype = float)
    for nums in arr:
        if nums >= 0:
             f.append(nums)
        else :
            f.append(alpha*nums)
    return f
       