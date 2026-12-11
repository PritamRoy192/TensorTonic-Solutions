import numpy as np

def initialize_mcts_edges(policy_logits: np.ndarray, legal_mask: np.ndarray) -> dict:
    """
    Returns: N as an int64 array; W, Q, and P as float64 arrays in a dictionary.
    """
    logits = np.asarray(policy_logits, dtype=np.float64).ravel()
    mask = np.asarray(legal_mask, dtype=bool).ravel()
    n = logits.size

    N = np.zeros(n, dtype=np.int64)
    W = np.zeros(n, dtype=np.float64)
    Q = np.zeros(n, dtype=np.float64)
    P = np.zeros(n, dtype=np.float64)

    if mask.any():
        legal = logits[mask]
        exp_logits = np.exp(legal - legal.max())
        P[mask] = exp_logits / exp_logits.sum()

    return {"N": N, "W": W, "Q": Q, "P": P}
