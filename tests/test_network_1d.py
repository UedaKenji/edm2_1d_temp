import torch
import numpy as np

from training_1d.networks_edm2_1d import Precond


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    B, C, L, D = 2, 1, 256, 4

    net = Precond(
        seq_length=L,
        seq_channels=C,
        param_dim=D,
        use_fp16=False,
        model_channels=64,
    ).to(device).train()

    x = torch.randn(B, C, L, device=device)
    sigma = torch.ones(B, 1, device=device)
    params = torch.randn(B, D, device=device)

    # Forward without logvar
    dx, dparam = net(x, sigma, params)
    assert dx.shape == (B, C, L)
    assert dparam.shape == (B, D)

    # Forward with logvar
    dx2, dparam2, logvar = net(x, sigma, params, return_logvar=True)
    assert dx2.shape == (B, C, L)
    assert dparam2.shape == (B, D)
    assert logvar.shape == (B, 1, 1)

    # Simple backward pass
    loss = (dx2.square().mean() + dparam2.square().mean() + logvar.mean())
    loss.backward()
    print('OK: forward/backward shapes and gradients')


if __name__ == '__main__':
    main()

