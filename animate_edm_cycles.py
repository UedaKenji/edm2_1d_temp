#!/usr/bin/env python3
"""
Create an animation that alternates reverse (denoising) and forward (noise injection)
diffusion cycles using the 1D EDM sampler.
"""

from __future__ import annotations

import argparse
import pathlib
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation

from edm_generator_1d import edm_sampler, load_precond
from training_1d.dataset_1d import SequenceScaler1D, ParamScaler, Dataset1dim


@dataclass
class FrameData:
    signal: np.ndarray
    sigma: float
    cycle: int
    step: int
    phase: str
    param: Optional[np.ndarray]


@dataclass
class DatasetContext:
    data_scaler: "SequenceScaler1D"
    param_scaler: "ParamScaler"
    freqs: np.ndarray
    param_names: List[str]


def make_sigma_schedule(
    num_steps: int,
    sigma_min: float,
    sigma_max: float,
    rho: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Match the scheduler used inside edm_sampler."""
    step_idx = torch.arange(num_steps, dtype=dtype, device=device)
    schedule = (
        sigma_max ** (1.0 / rho)
        + step_idx / max(num_steps - 1, 1)
        * (sigma_min ** (1.0 / rho) - sigma_max ** (1.0 / rho))
    ) ** rho
    schedule = torch.cat([schedule, torch.zeros_like(schedule[:1])])
    return schedule.cpu()


def load_cts_context(
    data_path: pathlib.Path,
    data_method: str = "zscore",
    per_channel: bool = True,
    param_methods: Optional[dict] = None,
) -> DatasetContext:
    """Load CTS dataset scalers (denormalize) following eval_test.py."""
    # Local import to avoid NameError if top-level imports are optimized out
    from training_1d.dataset_1d import SequenceScaler1D as _SequenceScaler1D, ParamScaler as _ParamScaler
    from dataset_cts.cts_dataset import CTSdataset

    ds = CTSdataset.load_model(str(data_path))
    data_np = ds.data  # (N, L)
    params_np = ds.params  # (N, D)
    freqs = ds.freqs

    N, L = data_np.shape
    data_scaler = _SequenceScaler1D(channels=1, method=data_method, per_channel=per_channel)
    data_scaler.fit(data_np.reshape(N, 1, L))

    D = params_np.shape[1]
    param_scaler = _ParamScaler(nfeatures=D, methods=param_methods or {})
    param_scaler.fit(params_np)
    param_names = ["ne (1e20/m^3)", "Te (eV)", "Ti (eV)", "C6_ratio"][:D]
    return DatasetContext(
        data_scaler=data_scaler,
        param_scaler=param_scaler,
        freqs=freqs,
        param_names=param_names,
    )


def forward_diffusion_trace(
    clean_sample: torch.Tensor,
    sigma_schedule: torch.Tensor,
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """Simulate the forward process that gradually injects noise."""
    forward_sigmas = torch.flip(sigma_schedule, dims=[0])
    states: List[torch.Tensor] = [clean_sample.clone()]
    current = clean_sample.clone()
    for sigma_prev, sigma_next in zip(forward_sigmas[:-1], forward_sigmas[1:]):
        delta = torch.clamp(sigma_next.pow(2) - sigma_prev.pow(2), min=0.0).sqrt()
        if delta.item() == 0:
            states.append(current.clone())
            continue
        noise = torch.randn_like(current)
        current = current + delta * noise
        states.append(current.clone())
    return states, forward_sigmas


def forward_diffusion_trace_param(
    clean_param: torch.Tensor,
    sigma_schedule: torch.Tensor,
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """Forward diffusion for parameter vectors."""
    forward_sigmas = torch.flip(sigma_schedule, dims=[0])
    states: List[torch.Tensor] = [clean_param.clone()]
    current = clean_param.clone()
    for sigma_prev, sigma_next in zip(forward_sigmas[:-1], forward_sigmas[1:]):
        delta = torch.clamp(sigma_next.pow(2) - sigma_prev.pow(2), min=0.0).sqrt()
        if delta.item() == 0:
            states.append(current.clone())
            continue
        noise = torch.randn_like(current)
        current = current + delta * noise
        states.append(current.clone())
    return states, forward_sigmas


def reverse_diffusion_trace(
    net,
    sigma_schedule: torch.Tensor,
    labels,
    gnet,
    guidance: float,
    dtype: torch.dtype,
    device: torch.device,
    S_churn: float,
    S_min: float,
    S_max: float,
    S_noise: float,
    x_sigma_max: Optional[torch.Tensor] = None,
    p_sigma_max: Optional[torch.Tensor] = None,
    seeds: list[int] | None = None,
    ):
    """Run EDM reverse diffusion starting from a provided sigma_max state (if given)."""
    B = 1
    C = int(getattr(net, "seq_channels", 1))
    L = int(getattr(net, "seq_length", 1))
    need_param = int(getattr(net, "param_dim", 0)) > 0
    D = int(getattr(net, "param_dim", 0)) if need_param else 0

    rnd = None
    if seeds is not None:
        rnd = StackedRandomGenerator(device, seeds)

    if x_sigma_max is not None:
        x_next = x_sigma_max.to(device=device, dtype=dtype).clone()
    else:
        x_next = (rnd.randn([B, C, L], device=device, dtype=dtype) if rnd is not None else torch.randn([B, C, L], device=device, dtype=dtype))
        x_next = x_next * sigma_schedule[0]

    if need_param:
        if p_sigma_max is not None:
            p_next = p_sigma_max.to(device=device, dtype=dtype).clone()
        else:
            p_next = (rnd.randn([B, D], device=device, dtype=dtype) if rnd is not None else torch.randn([B, D], device=device, dtype=dtype))
            p_next = p_next * sigma_schedule[0]
    else:
        p_next = None

    # Guided denoiser (same as edm_sampler)
    def denoise(x, p, t_scalar):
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

    x_trace = [x_next.cpu().clone()]
    p_trace = [p_next.cpu().clone()] if need_param else None

    for t_cur, t_next in zip(sigma_schedule[:-1], sigma_schedule[1:]):
        x_cur = x_next
        p_cur = p_next
        if S_churn > 0 and S_min <= t_cur <= S_max:
            gamma = min(S_churn / len(sigma_schedule), np.sqrt(2) - 1)
            t_hat = t_cur + gamma * t_cur
            x_hat = x_cur + torch.sqrt(t_hat**2 - t_cur**2) * S_noise * torch.randn_like(x_cur)
            if need_param:
                p_hat = p_cur + torch.sqrt(t_hat**2 - t_cur**2) * S_noise * torch.randn_like(p_cur)
        else:
            t_hat = t_cur
            x_hat = x_cur
            p_hat = p_cur if need_param else None

        Dx_hat, Dp_hat = denoise(x_hat, p_hat, t_hat)
        d_cur_x = (x_hat - Dx_hat) / t_hat
        x_next = x_hat + (t_next - t_hat) * d_cur_x
        if need_param:
            d_cur_p = (p_hat - Dp_hat) / t_hat
            p_next = p_hat + (t_next - t_hat) * d_cur_p

        x_trace.append(x_next.cpu().clone())
        if need_param and p_trace is not None:
            p_trace.append(p_next.cpu().clone())

    return x_trace, p_trace


def gather_cycle_frames(
    net,
    cycle_idx: int,
    args,
    sigma_schedule: torch.Tensor,
    hold_repeats: int,
    ds_ctx: DatasetContext | None,
) -> Tuple[List[FrameData], float, float, torch.Tensor, Optional[torch.Tensor]]:
    """Run one reverse/forward cycle and convert it into animation frames."""
    seeds = [args.seed + cycle_idx] if args.seed is not None else None
    x_trace, p_trace = reverse_diffusion_trace(
        net=net,
        sigma_schedule=sigma_schedule,
        labels=None,
        gnet=None,
        guidance=args.guidance,
        dtype=torch.float32,
        device=next(net.parameters()).device,
        S_churn=args.S_churn,
        S_min=args.S_min,
        S_max=args.S_max,
        S_noise=args.S_noise,
        x_sigma_max=args.init_noise if cycle_idx == 0 else args.prev_noise_x,
        p_sigma_max=args.init_noise_p if cycle_idx == 0 else args.prev_noise_p,
        seeds=seeds if cycle_idx == 0 and args.init_noise is None else None,
    )
    if len(x_trace) != len(sigma_schedule):
        raise RuntimeError("Trace length and sigma schedule length do not match.")
    param_list: Sequence[Optional[np.ndarray]]
    if p_trace is not None:
        if ds_ctx is not None:
            p_stack = torch.cat([p.to("cpu") for p in p_trace], dim=0)
            denorm_p = ds_ctx.param_scaler.denormalize(p_stack)
            param_list = [p.cpu().numpy().copy() for p in denorm_p]
        else:
            param_list = [p.squeeze(0).cpu().numpy().copy() for p in p_trace]
    else:
        param_list = [None] * len(x_trace)

    frames: List[FrameData] = []
    y_min, y_max = float("inf"), -float("inf")

    def _denorm_signal(state: torch.Tensor) -> np.ndarray:
        if ds_ctx is None:
            return state.squeeze(0).cpu().numpy().copy()
        t = torch.as_tensor(state)
        if t.ndim == 1:
            t = t.view(1, ds_ctx.data_scaler.channels, -1)
        elif t.ndim == 2:
            # assume (C,L)
            t = t.unsqueeze(0)
        elif t.ndim > 3:
            t = t.view(t.shape[0], t.shape[1], -1)
        denorm_x = ds_ctx.data_scaler.denormalize(t.cpu())
        return denorm_x.squeeze(0).numpy().copy()

    x_raw_trace = [x.cpu() for x in x_trace]

    for step_idx, (state, sigma_val, param) in enumerate(
        zip(x_raw_trace, sigma_schedule, param_list)
    ):
        squeezed = _denorm_signal(state)
        y_min = min(y_min, squeezed.min())
        y_max = max(y_max, squeezed.max())
        frames.append(
            FrameData(
                signal=squeezed,
                sigma=float(sigma_val),
                cycle=cycle_idx,
                step=step_idx,
                phase="reverse",
                param=param,
            )
        )

    # Hold on the clean sample.
    final_frame = frames[-1]
    for _ in range(max(hold_repeats - 1, 0)):
        frames.append(
            FrameData(
                signal=final_frame.signal.copy(),
                sigma=final_frame.sigma,
                cycle=cycle_idx,
                step=final_frame.step,
                phase="hold",
                param=final_frame.param.copy() if final_frame.param is not None else None,
            )
        )

    clean_sample_model = x_raw_trace[-1].unsqueeze(0).to(torch.float32)
    forward_states, forward_sigmas = forward_diffusion_trace(clean_sample_model, sigma_schedule)
    next_noise_state = forward_states[-1].squeeze(0).detach()
    if p_trace is not None:
        clean_param = p_trace[-1].unsqueeze(0).to(torch.float32)
        forward_param_states, _ = forward_diffusion_trace_param(clean_param, sigma_schedule)
        next_noise_param = forward_param_states[-1].squeeze(0).detach()
    else:
        next_noise_param = None
    # skip the final sigma_max frame in visualization (already shown at start of reverse)
    for idx, (state, sigma_val) in enumerate(
        zip(forward_states[1:-1], forward_sigmas[1:-1]), start=1
    ):
        squeezed = _denorm_signal(state)
        y_min = min(y_min, squeezed.min())
        y_max = max(y_max, squeezed.max())
        frames.append(
            FrameData(
                signal=squeezed,
                sigma=float(sigma_val),
                cycle=cycle_idx,
                step=idx,
                phase="forward",
                param=None,
            )
        )

    return frames, y_min, y_max, next_noise_state, next_noise_param
    return frames, y_min, y_max, next_noise_state, next_noise_param


def build_animation_frames(net, args, ds_ctx: DatasetContext | None) -> Tuple[List[FrameData], np.ndarray]:
    device = next(net.parameters()).device
    sigma_schedule = make_sigma_schedule(
        num_steps=args.steps,
        sigma_min=args.sigma_min,
        sigma_max=args.sigma_max,
        rho=args.rho,
        device=device,
        dtype=torch.float32,
    )
    hold_repeats = max(1, int(round(args.hold_ms / args.frame_interval_ms)))

    frames: List[FrameData] = []
    prev_noise_x: torch.Tensor | None = args.init_noise
    prev_noise_p: torch.Tensor | None = args.init_noise_p
    for cycle_idx in range(args.cycles):
        args.prev_noise_x = prev_noise_x
        args.prev_noise_p = prev_noise_p
        cycle_frames, cmin, cmax, next_noise_x, next_noise_p = gather_cycle_frames(
            net,
            cycle_idx,
            args,
            sigma_schedule,
            hold_repeats,
            ds_ctx,
        )
        frames.extend(cycle_frames)
        prev_noise_x = next_noise_x
        prev_noise_p = next_noise_p

    sample_length = frames[0].signal.shape[-1]
    x_axis = np.linspace(-3, 3, sample_length)
    return frames, x_axis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Animate repeated EDM 1D sampling cycles.")
    parser.add_argument("--network", required=True, help="Path to network snapshot pkl.")
    parser.add_argument("--steps", type=int, default=20, help="Diffusion steps per phase.")
    parser.add_argument("--cycles", type=int, default=10, help="Number of reverse/forward cycles.")
    parser.add_argument("--sigma-min", type=float, default=0.002, help="Minimum noise level.")
    parser.add_argument("--sigma-max", type=float, default=80.0, help="Maximum noise level.")
    parser.add_argument("--rho", type=float, default=7.0, help="Rho parameter for the schedule.")
    parser.add_argument("--guidance", type=float, default=1.0, help="Classifier-free guidance scale.")
    parser.add_argument("--seed", type=int, default=None, help="Base seed, incremented per cycle.")
    parser.add_argument("--S-churn", type=float, default=40.0, help="EDM S_churn.")
    parser.add_argument("--S-min", type=float, default=0.05, help="EDM S_min.")
    parser.add_argument("--S-max", type=float, default=50.0, help="EDM S_max.")
    parser.add_argument("--S-noise", type=float, default=1.003, help="EDM S_noise.")
    parser.add_argument("--frame-interval-ms", type=int, default=100, help="Frame duration in ms.")
    parser.add_argument("--hold-ms", type=int, default=1500, help="Extra time to show sigma=0 samples.")
    parser.add_argument("--output", type=pathlib.Path, default=None, help="Optional path to save the animation (gif/mp4).")
    parser.add_argument("--no-show", action="store_true", help="Skip showing the animation window.")
    parser.add_argument("--dpi", type=int, default=120, help="DPI when saving the animation.")
    parser.add_argument("--device", type=str, default=None, help="Override torch device (e.g., cuda:0).")
    parser.add_argument("--init-noise", type=str, default=None, help="Path to .npy holding initial sigma_max noise (model scale).")
    parser.add_argument(
        "--cts-pkl",
        type=pathlib.Path,
        default=pathlib.Path("dataset_cts/cts_dataset100k.pkl"),
        help="CTS dataset pickle used to denormalize signals/params (matching eval_test.py).",
    )
    parser.add_argument(
        "--no-denorm",
        action="store_true",
        help="Skip denormalization (use model scale values).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    if args.init_noise:
        noise_arr = np.load(args.init_noise)
        args.init_noise = torch.as_tensor(noise_arr, dtype=torch.float32)
        # optional paired param noise with same filename pattern: *.p.npy
        param_path = pathlib.Path(args.init_noise)
        param_candidate = param_path.with_suffix(param_path.suffix + ".p.npy")
        if param_candidate.exists():
            args.init_noise_p = torch.as_tensor(np.load(param_candidate), dtype=torch.float32)
        else:
            args.init_noise_p = None
    else:
        args.init_noise = None
        args.init_noise_p = None

    net, _ = load_precond(args.network, device=device)
    ds_ctx = None
    if not args.no_denorm:
        print(f"Loading dataset from {args.cts_pkl}")
        ds_ctx = load_cts_context(args.cts_pkl)

    frames, x_axis = build_animation_frames(net, args, ds_ctx)

    num_channels = frames[0].signal.shape[0]
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0"])
    fig, ax = plt.subplots(figsize=(8, 6))
    lines = [
        ax.plot([], [], color=color_cycle[idx % len(color_cycle)], label=f"channel {idx}")[0]
        for idx in range(num_channels)
    ]
    ax.set_xlim(-2, 2)
    ax.set_xlabel("Frequency [GHz]")
    ax.set_ylabel("Amplitude")
    ax.set_title("EDM 1D reverse/forward diffusion cycles")
    if num_channels > 1:
        ax.legend(loc="upper right")

    info_text = ax.text(
        0.02,
        0.98,
        "",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=16,
        bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"),
    )

    def format_param(param: Optional[np.ndarray]) -> str:
        names = ds_ctx.param_names if (ds_ctx and ds_ctx.param_names) else ["ne", "Te", "Ti", "C6"]
        units = ["", "", "", ""]
        names = names[: len(units)]
        if param is None:
            pairs = [f"{n} {u}: N/A".strip() for n, u in zip(names, units)]
            if len(pairs) >= 3:
                return " / ".join(pairs[:2]) + "\n" + " / ".join(pairs[2:])
            return " / ".join(pairs)
        vals = [f"{v:.3f}" for v in param[: len(names)]]
        pairs = [f"{n} {u}: {v}".strip() for n, u, v in zip(names, units, vals)]
        if len(pairs) >= 3:
            return " / ".join(pairs[:2]) + "\n" + " / ".join(pairs[2:])
        return " / ".join(pairs)

    def init():
        for line in lines:
            line.set_data([], [])
        info_text.set_text("")
        return (*lines, info_text)

    def update(frame: FrameData):
        for chan_idx, line in enumerate(lines):
            line.set_data(x_axis, frame.signal[chan_idx])
        y_all = frame.signal.reshape(-1)
        y_min, y_max = float(y_all.min()), float(y_all.max())
        padding = 0.05 * max(abs(y_min), abs(y_max), 1e-8)
        ax.set_ylim(y_min - padding, y_max + padding)
        info_lines = [
            f"cycle {frame.cycle + 1}/{args.cycles}",
            f"phase: {frame.phase}",
            f"sigma: {frame.sigma:.4f}",
            format_param(frame.param),
        ]
        info_text.set_text("\n".join(info_lines))
        return (*lines, info_text)

    anim = FuncAnimation(
        fig,
        update,
        frames=frames,
        init_func=init,
        interval=args.frame_interval_ms,
        blit=True,
        repeat=True,
    )

    if args.output:
        output_path = args.output
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.suffix.lower() == ".gif":
            anim.save(output_path, writer="imagemagick", dpi=args.dpi)
        else:
            anim.save(output_path, writer="ffmpeg", dpi=args.dpi)

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
