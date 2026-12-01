import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    # Write code here
    pe = np.zeros((seq_len,d_model), dtype = float)
    positions = np.arange(seq_len, dtype = float)[:,np.newaxis]
    div_term = np.exp(np.arange(0, d_model, 2, dtype=float) * -(np.log(base) / d_model))
    angles = positions*div_term
    pe[:, 0::2] = np.sin(angles)
    pe[:, 1::2] = np.cos(angles[:, :d_model // 2])

    return pe