# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

"""Generate random images using the given model."""

import os
import re
import warnings
import click
import tqdm
import pickle
import numpy as np
import torch
import PIL.Image
import dnnlib
from torch_utils import distributed as dist
import training_1d
#----------------------------------------------------------------------------
# Wrapper for torch.Generator that allows specifying a different random seed
# for each sample in a minibatch.

class StackedRandomGenerator:
    def __init__(self, device, seeds):
        super().__init__()
        self.generators = [torch.Generator(device).manual_seed(int(seed) % (1 << 32)) for seed in seeds]

    def randn(self, size, **kwargs):
        assert size[0] == len(self.generators)
        return torch.stack([torch.randn(size[1:], generator=gen, **kwargs) for gen in self.generators])

    def randn_like(self, input):
        return self.randn(input.shape, dtype=input.dtype, layout=input.layout, device=input.device)

    def randint(self, *args, size, **kwargs):
        assert size[0] == len(self.generators)
        return torch.stack([torch.randint(*args, size=size[1:], generator=gen, **kwargs) for gen in self.generators])


#----------------------------------------------------------------------------
# Helper: load snapshot and validate sigma_data consistency.

def load_precond(snapshot_pkl: str, device: torch.device | str | None = None, strict: bool = False):
    import pickle
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with open(snapshot_pkl, 'rb') as f:
        snap = pickle.load(f)
    net = snap.ema.to(device).float().eval()
    net.requires_grad_(False)
    # If loss_fn present, check sigma_data consistency.
    try:
        lf = getattr(snap, 'loss_fn', None)
        if lf is not None and hasattr(lf, 'sigma_data'):
            if hasattr(net, 'sigma_data'):
                s_net = float(net.sigma_data)
                s_lf = float(lf.sigma_data)
                if abs(s_net - s_lf) > 1e-6:
                    msg = f"Warning: sigma_data mismatch between net ({s_net}) and loss ({s_lf})."
                    if strict:
                        raise RuntimeError(msg)
                    else:
                        print(msg)
    except Exception:
        pass
    return net, snap


#----------------------------------------------------------------------------
# EDM sampler from the paper
# "Elucidating the Design Space of Diffusion-Based Generative Models",
# extended to support classifier-free guidance.

@torch.no_grad()
def edm_sampler(
    net,
    batch_size: int=1,
    labels=None,
    gnet = None,
    num_steps=32, sigma_min=0.002, sigma_max=80, rho=7, guidance=1,
    S_churn=0, S_min=0, S_max=float('inf'), S_noise=1,
    dtype=torch.float32, device: torch.device | None = None, seeds: list[int] | None = None,
    trace=False,
):
    # Infer device and interface from net
    if device is None:
        device = next(iter(net.parameters())).device if any(True for _ in net.parameters()) else torch.device('cpu')
    B = int(batch_size)
    C = int(getattr(net, 'seq_channels', 1))
    L = int(getattr(net, 'seq_length', 1))

    # Infer optional inputs based on model interface.
    need_param = int(getattr(net, 'param_dim', 0)) > 0
    need_labels = int(getattr(net, 'label_dim', 0)) > 0
    # Labels are provided by caller when needed; otherwise ignore.
    if need_labels:
        if labels is None:
            labels = torch.zeros(B, int(getattr(net, 'label_dim', 0)), device=device, dtype=dtype)
        else:
            assert labels.ndim == 2 and labels.shape[0] == B and labels.shape[1] == int(getattr(net, 'label_dim', 0)), \
                f'labels must be (B,{getattr(net,"label_dim",0)})'
            labels = labels.to(device=device, dtype=dtype)
    else:
        labels = None

    # Initialize states (x, optional param) at t=t0
    if seeds is not None:
        rnd = StackedRandomGenerator(device, seeds)
        x_next = rnd.randn([B, C, L], device=device, dtype=dtype)
        if need_param:
            D = int(getattr(net, 'param_dim', 0))
            p_next = rnd.randn([B, D], device=device, dtype=dtype)
        else:
            p_next = None
    else:
        x_next = torch.randn([B, C, L], device=device, dtype=dtype)
        p_next = torch.randn([B, int(getattr(net, 'param_dim', 0))], device=device, dtype=dtype) if need_param else None

    # Guided denoiser for 1D Precond: net(x, sigma(B,), param(optional), class_labels(optional)) -> (D_x, D_param, logvar)
    def denoise(x, p, t_scalar):
        # t を (B,) にした上でネットへ渡す
        t_vec = torch.full((B,), float(t_scalar), device=x.device, dtype=x.dtype)
        Dx, Dp, _ = net(x, t_vec, p, labels, return_logvar=False)
        Dx = Dx.to(dtype)
        Dp = Dp.to(dtype) if Dp is not None else None
        if guidance == 1 or gnet is None:
            return Dx, Dp
        ref_Dx, ref_Dp, _ = gnet(x, t_vec, p, labels, return_logvar=False)
        ref_Dx = ref_Dx.to(dtype)
        ref_Dp = ref_Dp.to(dtype) if ref_Dp is not None else None
        Dx = ref_Dx.lerp(Dx, guidance)
        if Dp is not None and ref_Dp is not None:
            Dp = ref_Dp.lerp(Dp, guidance)
        return Dx, Dp

    # 時間離散化（全バッチで共通スケジュール）
    step_idx = torch.arange(num_steps, dtype=dtype, device=device)
    t_steps = (sigma_max ** (1 / rho)
               + step_idx / (num_steps - 1)
               * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    t_steps = torch.cat([t_steps, torch.zeros_like(t_steps[:1])])  # t_N = 0

    # メインループ（x と param を同時にサンプリング）
    x_next = x_next * t_steps[0]  # (B,C,L)

    if trace: 
        x_trace = [x_next.cpu().clone()]
        if need_param:
            p_trace = [p_next.cpu().clone()]
        else:
            p_trace = None

    if need_param:
        p_next = p_next * t_steps[0]
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):  # 0..N-1
        x_cur = x_next
        p_cur = p_next

        # S_churn で一時的にノイズ増量
        if S_churn > 0 and S_min <= t_cur <= S_max:
            gamma = min(S_churn / num_steps, np.sqrt(2) - 1)
            t_hat = t_cur + gamma * t_cur  # scalar
            # (t_hat^2 - t_cur^2)^0.5 はスカラーなので (B,C,L) にブロードキャスト
            x_hat = x_cur + torch.sqrt(t_hat**2 - t_cur**2) * S_noise * torch.randn_like(x_cur)
            if need_param:
                p_hat = p_cur + torch.sqrt(t_hat**2 - t_cur**2) * S_noise * torch.randn_like(p_cur)
        else:
            t_hat = t_cur
            x_hat = x_cur
            p_hat = p_cur if need_param else None

        # Euler step
        Dx_hat, Dp_hat = denoise(x_hat, p_hat, t_hat)
        d_cur_x = (x_hat - Dx_hat) / t_hat
        x_next = x_hat + (t_next - t_hat) * d_cur_x
        if need_param:
            d_cur_p = (p_hat - Dp_hat) / t_hat
            p_next = p_hat + (t_next - t_hat) * d_cur_p

        ## 2次補正
        #if i < num_steps - 1:
        #    Dx_next, Dp_next = denoise(x_next, p_next, t_next)
        #    d_prime_x = (x_next - Dx_next) / t_next
        #    x_next = x_hat + (t_next - t_hat) * (0.5 * d_cur_x + 0.5 * d_prime_x)
        #    if need_param:
        #        d_prime_p = (p_next - Dp_next) / t_next
        #        p_next = p_hat + (t_next - t_hat) * (0.5 * d_cur_p + 0.5 * d_prime_p)
        if trace:
            x_trace.append(x_next.cpu().clone())
            if need_param:
                p_trace.append(p_next.cpu().clone())
        
    
    if trace:
        if need_param:
            return x_trace, p_trace
        else:
            return x_trace, None
    
    if need_param:
        return x_next, p_next
    else:
        return x_next, None
