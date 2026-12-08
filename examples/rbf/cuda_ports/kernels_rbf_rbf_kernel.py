"""GPU port of kernels.rbf:rbf_kernel. See kernels_rbf_rbf_kernel.TASK.md for the contract."""

import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps")


def rbf_kernel(x, y, gamma):
    xt = torch.from_numpy(x).to(DEVICE)
    yt = torch.from_numpy(y).to(DEVICE)
    dist2 = torch.cdist(xt, yt).square_()
    return torch.exp(dist2.mul_(-gamma)).cpu().numpy()
