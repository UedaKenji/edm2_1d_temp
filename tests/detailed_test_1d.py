import torch

from training_1d.networks_edm2_1d import Precond
from training_1d.training_loop_1d import EDM2Loss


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
    params = torch.randn(B, D, device=device)

    loss_fn = EDM2Loss(param_weight=1.0)
    loss_map = loss_fn(net=net, x=x, params=params)
    # Expect (B,C,L) elementwise map + (B,1,1) param + (B,1,1) logvar summed inside loss_fn
    assert loss_map.shape == (B, C, L), f"unexpected loss shape {loss_map.shape}"

    # Reduction and backward
    loss = loss_map.sum()
    loss.backward()
    print('OK: loss shape and backward works')


if __name__ == '__main__':
    main()

