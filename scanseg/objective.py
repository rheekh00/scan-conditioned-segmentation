"""Connect the aligned renderer, shared segmentation network and masked objective."""

from torch import Tensor

from .model import ScanUNet
from .paired import paired_loss
from .synthesis import SyntheticPair


def paired_objective(model: ScanUNet, pair: SyntheticPair) -> Tensor:
    """Return a differentiable scalar for one pair on the model's device.

    Treat the two views as separate scans in one network call. They share
    weights, spatial coordinates and supervision, but each has its own context.
    This function does not update parameters or carry optimizer state.
    """
    if pair.images.ndim != 4 or pair.images.shape[0] != 2:
        raise ValueError("expected two aligned volumes [2,D,H,W]")
    sites = pair.images[0].numel()
    if pair.target.shape != (1, model.classes, sites) or pair.annotated.shape != (
        1,
        sites,
    ):
        raise ValueError("class count and grid must match the shared supervision")

    parameter = next(model.parameters())
    scans = pair.images.unsqueeze(1).to(parameter)
    logits = model(scans)
    probabilities = logits.float().softmax(dim=1).flatten(2).unsqueeze(1)
    return paired_loss(
        probabilities, pair.target.to(scans.device), pair.annotated.to(scans.device)
    )
