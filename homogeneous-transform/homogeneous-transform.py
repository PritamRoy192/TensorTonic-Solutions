import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    # Write code here
    T_arr = np.asarray(T, dtype=np.float64)
    pts = np.asarray(points, dtype=np.float64)

    xyz = pts @ T_arr[:3, :3].T + T_arr[:3, 3]
    w = pts @ T_arr[3, :3] + T_arr[3, 3]

    return xyz / w[..., None]
    