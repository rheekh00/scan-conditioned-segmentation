"""Trace how a zero-initialized conditioning head starts using scan context."""

import torch

from scanseg.model import ScanUNet
from scanseg.objective import paired_objective
from scanseg.phantom import phantom
from scanseg.synthesis import synthesize_pair


def grad_norm(parameters):
    return torch.linalg.vector_norm(
        torch.cat([p.grad.flatten() for p in parameters])
    ).item()


@torch.no_grad()
def swap_context(model, views):
    """Keep two patches from view A fixed and replace only their conditioning."""
    scan_a, scan_b = views[:, None].split(1)
    params_a = model.encode_scan(scan_a)
    params_b = model.encode_scan(scan_b)
    shifts = []
    for patch in scan_a.chunk(2, dim=-1):
        reference = model.forward_patch(patch, params_a)
        alternate = model.forward_patch(patch, params_b)
        shifts.append((reference - alternate).abs().max().item())
    return max(shifts)


def trace():
    labels = phantom(size=32, depth=8)
    pair = synthesize_pair(labels, classes=8, seeds=(5, 19))
    model = ScanUNet(classes=8, mode="mix")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    rows = []
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss = paired_objective(model, pair)
        loss.backward()
        rows.append(
            (
                step,
                loss.item(),
                grad_norm(p for b in model.blocks for p in b.head.parameters()),
                grad_norm(model.context.parameters()),
                grad_norm(p for b in model.blocks for p in (b.down, b.up)),
                swap_context(model, pair.images),
            )
        )
        if step == 0:
            optimizer.step()
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(7)
    print("                          Gradient norms                Context swap")
    print("Updates    Loss       Heads      Encoder      Bases     Max |delta logit|")
    for step, loss, heads, encoder, bases, delta in trace():
        print(
            f"{step:7d}  {loss:.5f}   {heads:9.3e}  {encoder:9.3e}  {bases:9.3e}     {delta:9.3e}"
        )
