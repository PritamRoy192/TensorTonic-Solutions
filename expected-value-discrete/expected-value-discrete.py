import numpy as np

def expected_value_discrete(x: list, p: list) -> float:
    """
    Returns the expected value as a Python float.
    """
    # Write code here
    x_new = np.asarray(x, dtype = float)
    p_new = np.asarray(p, dtype = float)

    return float(x_new@p_new)
    