"""Alternative prototype decision rules on a common L2-normalized representation."""

from __future__ import annotations

import torch
import torch.nn.functional as F

METRICS = ("cosine", "euclidean", "manhattan", "chebyshev", "correlation")


@torch.inference_mode()
def prototype_distances(vectors: torch.Tensor, codebook: torch.Tensor, metric: str) -> torch.Tensor:
    """Return [sample, prototype] distances (smaller is better).

    All rules first L2-normalize both arguments. Correlation additionally
    centers each vector over its components. No dataset statistics are fitted.
    Undefined query directions are handled in nearest_prototype, not here.
    """
    if metric not in METRICS:
        raise ValueError(f"Unknown metric: {metric}")
    if vectors.ndim != 2 or codebook.ndim != 2 or vectors.shape[1] != codebook.shape[1]:
        raise ValueError("Vectors and prototypes must be matrices with matching dimensions.")
    if (
        len(codebook) == 0
        or not torch.isfinite(vectors).all()
        or not torch.isfinite(codebook).all()
    ):
        raise ValueError("Inputs must be finite and the codebook must not be empty.")
    if (codebook == 0).all(dim=1).any():
        raise ValueError("Codebook prototypes must be nonzero.")
    x = F.normalize(vectors, dim=1)
    c = F.normalize(codebook, dim=1)
    if metric == "cosine":
        return 1 - x @ c.T
    if metric == "correlation":
        if (codebook == codebook[:, :1]).all(dim=1).any():
            raise ValueError("Correlation requires nonconstant codebook prototypes.")
        x = x - x.mean(dim=1, keepdim=True)
        c = c - c.mean(dim=1, keepdim=True)
        if (c == 0).all(dim=1).any():
            raise ValueError("Correlation requires nonconstant codebook prototypes.")
        return 1 - F.normalize(x, dim=1) @ F.normalize(c, dim=1).T
    order = {"euclidean": 2.0, "manhattan": 1.0, "chebyshev": float("inf")}[metric]
    # Direct differences avoid cancellation in the squared-norm matrix identity.
    return torch.cdist(x, c, p=order, compute_mode="donot_use_mm_for_euclid_dist")


@torch.inference_mode()
def nearest_prototype(
    vectors: torch.Tensor, codebook: torch.Tensor, metric: str = "cosine", *, seed: int = 42
) -> torch.Tensor:
    vectors = vectors.detach().cpu()
    codebook = codebook.detach().cpu()
    distances = prototype_distances(vectors, codebook, metric)
    predictions = distances.argmin(dim=1)
    undefined = (vectors == 0).all(dim=1)
    if metric == "correlation":
        undefined |= (vectors == vectors[:, :1]).all(dim=1)
    if undefined.any():
        generator = torch.Generator().manual_seed(seed + 1)
        guesses = torch.randint(len(codebook), (len(vectors),), generator=generator)
        predictions[undefined] = guesses[undefined]
    return predictions
