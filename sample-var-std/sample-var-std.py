import numpy as np

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    # Write code here
    x_new = np.asarray(x, dtype = float)

    var = float(np.var(x_new, ddof = 1))
    sd = float(np.std(x_new , ddof = 1))

    return {
        "variance": var,
        "standard_deviation":sd,
    }
    