import torch

def muon_spectral_update(
    parameter: torch.Tensor, gradient: torch.Tensor,
    previous_momentum: torch.Tensor, momentum_coefficient: int | float,
    learning_rate: int | float,
) -> dict:
    """
    Returns a dict of tensors: new_parameter, new_momentum, orthogonalized_update.
    """
    target_dtype = parameter.dtype
    target_device = parameter.device
    compute_dtype = torch.float64 if target_dtype == torch.float64 else torch.float32

    with torch.no_grad():
        w = parameter.to(device=target_device, dtype=compute_dtype)
        g = gradient.to(device=target_device, dtype=compute_dtype)
        b_prev = (
            torch.zeros_like(w)
            if previous_momentum is None
            else previous_momentum.to(device=target_device, dtype=compute_dtype)
        )

        b_t = momentum_coefficient * b_prev + g

        u, _, vh = torch.linalg.svd(b_t, full_matrices=False)
        o_t = u @ vh

        w_next = w - learning_rate * o_t

        return {
            "new_parameter": w_next.to(dtype=target_dtype),
            "new_momentum": b_t.to(dtype=target_dtype),
            "orthogonalized_update": o_t.to(dtype=target_dtype),
        }