import numpy as np

def generate_anchors(feature_size: int, image_size: float, scales: list[float], aspect_ratios: list[float]) -> list[list[float]]:
    """
    Returns a list of [x1, y1, x2, y2] anchor boxes.
    """
    # Write code here
    stride = (image_size/feature_size)

    coords = (np.arange(feature_size, dtype = np.float64)+0.5)* stride

    s = np.asarray(scales, dtype = np.float64)

    sqrt_r = np.sqrt(np.asarray(aspect_ratios,dtype = np.float64))

    half_w = (0.5 * np.outer(s, sqrt_r)).ravel()
    half_h = (0.5 * np.outer(s, 1.0 / sqrt_r)).ravel()

    anchors = np.empty((feature_size, feature_size, half_w.size, 4), dtype=np.float64)
    anchors[..., 0] = coords[None, :, None] - half_w[None, None, :] 
    anchors[..., 1] = coords[:, None, None] - half_h[None, None, :] 
    anchors[..., 2] = coords[None, :, None] + half_w[None, None, :] 
    anchors[..., 3] = coords[:, None, None] + half_h[None, None, :] 

    return anchors.reshape(-1, 4)