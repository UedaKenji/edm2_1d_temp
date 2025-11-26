# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

"""Main training loop."""

import os
import time
import copy
import pickle
import psutil
import numpy as np
import torch
import dnnlib
from torch_utils import distributed as dist
from torch_utils import training_stats
from torch_utils import persistence
from torch_utils import misc
from training_1d.dataset_1d import Dataset1dim
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Optional

#----------------------------------------------------------------------------
# Uncertainty-based loss function (Equations 14,15,16,21) proposed in the
# paper "Analyzing and Improving the Training Dynamics of Diffusion Models".

@persistence.persistent_class
class EDM2Loss:
    """1D EDM2 loss supporting optional continuous params.

    Args:
        P_mean, P_std: log-normal noise schedule parameters.
        sigma_data: expected data std.
    """
    def __init__(self, P_mean=-0.4, P_std=1.0, sigma_data=0.5, param_weight=1.0):
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data
        self.param_weight = param_weight

    def __call__(self, net, x, params=None, labels=None):
        B = x.shape[0]
        rnd_normal = torch.randn([B, 1, 1], device=x.device)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2
        x_noise = torch.randn_like(x) * sigma

        # Add noise to params if present
        params_noisy = None
        if params is not None and isinstance(params, torch.Tensor) and params.numel() > 0:
            assert params.shape[0] == B
            sigma_vec = sigma.squeeze(-1)  # (B,1)
            params_noisy = params + torch.randn_like(params) * sigma_vec

        x_hat, p_hat, logvar = net(x + x_noise, sigma, params_noisy, labels, return_logvar=True)

        # Sequence loss
        x_loss = (weight / logvar.exp()) * ((x_hat - x) ** 2)

        # Optional param loss
        if (params is not None and isinstance(params, torch.Tensor) and params.numel() > 0) and (p_hat is not None):
            # Compute a per-sample scalar param loss and broadcast to (B,1,1) so that
            # the training reduction (sum over C and L) implicitly balances against x_loss.
            # Do NOT multiply by (C*L) here; summation already applies that factor.
            w_vec = (weight / logvar.exp()).squeeze(-1)         # (B,1)
            p_err2 = (p_hat - params) ** 2                      # (B,D)
            p_loss_scalar = (w_vec * p_err2).mean(dim=1, keepdim=True)  # (B,1)
            p_loss_map = p_loss_scalar.unsqueeze(-1) * self.param_weight  # (B,1,1)
            return x_loss + p_loss_map + logvar

        return x_loss + logvar

#----------------------------------------------------------------------------
# Learning rate decay schedule used in the paper "Analyzing and Improving
# the Training Dynamics of Diffusion Models".

def learning_rate_schedule(cur_nsmpl, batch_size, ref_lr=100e-4, ref_batches=70e3, rampup_Mimg=10):
    """Root-decay LR schedule keyed by processed samples (1D用).

    - cur_nsample: これまでに処理したサンプル数
    - ref_batches: 減衰基準となるバッチ数
    - rampup_Mseq: ウォームアップ長（百万サンプル単位）
    """
    lr = ref_lr
    if ref_batches > 0:
        lr /= np.sqrt(max(cur_nsmpl / (ref_batches * batch_size), 1))
    if rampup_Mimg > 0:
        lr *= min(cur_nsmpl / (rampup_Mimg * 1e6), 1)
    return lr

@dataclass
class TrainConfig:
    dataset_kwargs: Dict[str, Any] = field(default_factory=lambda: dict(
        class_name='training_1d.dataset_1d.Dataset1dim'
    ))
    dataloader_kwargs: Dict[str, Any] = field(default_factory=lambda: dict(
        class_name='torch.utils.data.DataLoader', pin_memory=True, num_workers=2, prefetch_factor=2
    ))
    network_kwargs: Dict[str, Any] = field(default_factory=lambda: dict(
        class_name='training_1d.networks_edm2_1d.Precond'
    ))
    loss_kwargs: Dict[str, Any] = field(default_factory=lambda: dict(
        class_name='training_1d.training_loop.EDM2Loss'
    ))
    optimizer_kwargs: Dict[str, Any] = field(default_factory=lambda: dict(
        class_name='torch.optim.Adam', betas=(0.9, 0.99)
    ))
    lr_kwargs: Dict[str, Any] = field(default_factory=lambda: dict(
        func_name='training_1d.training_loop.learning_rate_schedule'
    ))
    ema_kwargs: Optional[Dict[str, Any]] = field(default_factory=lambda: dict(
        class_name='training.phema.PowerFunctionEMA'
    ))

    run_dir: str = '.'
    seed: int = 0
    batch_size: int = 2048
    batch_gpu: Optional[int] = None
    total_nsmpl: int = 8 << 30
    slice_nsmpl: Optional[int] = None
    status_nsmpl: int = 128 << 10
    snapshot_nsmpl: int = 8 << 20
    checkpoint_nsmpl: int = 128 << 20
    force_finite: bool = True
    cudnn_benchmark: bool = True

    def update(self, cfg:dict):
        for key, value in cfg.items():
            if hasattr(self, key):
                if value is not None:   
                    setattr(self, key, value)


#----------------------------------------------------------------------------
# Main training loop.

def training_loop(
    dataset_kwargs      = dict(class_name='training_1d.dataset_1d.Dataset1dim'),
    dataloader_kwargs  = dict(class_name='torch.utils.data.DataLoader', pin_memory=True, num_workers=2, prefetch_factor=2),
    network_kwargs      = dict(class_name='training_1d.networks_edm2_1d.Precond'),
    loss_kwargs         = dict(class_name='training_1d.training_loop.EDM2Loss'),
    optimizer_kwargs    = dict(class_name='torch.optim.Adam', betas=(0.9, 0.99)),
    lr_kwargs           = dict(func_name='training_1d.training_loop.learning_rate_schedule'),
    ema_kwargs          = dict(class_name='training.phema.PowerFunctionEMA'),

    run_dir             = '.',      # Output directory.
    seed                = 0,        # Global random seed.
    batch_size          = 2048,     # Total batch size for one training iteration.
    batch_gpu           = None,     # Limit batch size per GPU. None = no limit.
    total_nsmpl         = 8<<30,   # Train for a total of N training samples.
    slice_nsmpl         = None,    # Train for a maximum of N training sample in one invocation. None = no limit.
    status_nsmpl        = 128<<10,  # Report status every N training samples. None = disable.
    snapshot_nsmpl      = 8<<20,    # Save network snapshot every N training samples. None = disable.
    checkpoint_nsmpl    = 128<<20,  # Save state checkpoint every N training samples. None = disable.

    loss_scaling        = 1,        # Loss scaling factor for reducing FP16 under/overflows.
    force_finite        = True,     # Get rid of NaN/Inf gradients before feeding them to the optimizer.
    cudnn_benchmark     = True,     # Enable torch.backends.cudnn.benchmark?
    device              = torch.device('cuda'),
):
    # Initialize.
    prev_status_time = time.time()
    misc.set_random_seed(seed, dist.get_rank())
    torch.backends.cudnn.benchmark = cudnn_benchmark
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    # Validate batch size.
    batch_gpu_total = batch_size // dist.get_world_size()
    if batch_gpu is None or batch_gpu > batch_gpu_total:
        batch_gpu = batch_gpu_total
    num_accumulation_rounds = batch_gpu_total // batch_gpu
    assert batch_size == batch_gpu * num_accumulation_rounds * dist.get_world_size()
    assert total_nsmpl % batch_size == 0
    assert slice_nsmpl is None or slice_nsmpl % batch_size == 0
    assert status_nsmpl is None or status_nsmpl % batch_size == 0
    assert snapshot_nsmpl is None or (snapshot_nsmpl % batch_size == 0 and snapshot_nsmpl % 1024 == 0)
    assert checkpoint_nsmpl is None or (checkpoint_nsmpl % batch_size == 0 and checkpoint_nsmpl % 1024 == 0)

    # Setup dataset, encoder, and network.
    dist.print0('Loading dataset...')
    dataset_obj =  dnnlib.util.construct_class_by_name(**dataset_kwargs)
    ref_sample, ref_param, ref_label = dataset_obj[0]

    dist.print0('Setting up encoder...')
    # 1D pipeline does not use an image encoder; keep placeholder for snapshots.
    encoder = None
    dist.print0('Constructing network...')
    # ref_sample has shape (C, L) for a single item; channels is dim=0, length is dim=-1.
    interface_kwargs = dict(seq_length=int(ref_sample.shape[-1]),
                            seq_channels=int(ref_sample.shape[0]),
                            param_dim=int(ref_param.shape[-1]),
                            label_dim=int(ref_label.shape[-1]))
    net = dnnlib.util.construct_class_by_name(**network_kwargs, **interface_kwargs)
    net.train().requires_grad_(True).to(device)


    # Print network summary.
    if dist.get_rank() == 0:
        dummy_x = torch.zeros([batch_gpu, net.seq_channels, net.seq_length], device=device)
        dummy_sigma = torch.ones([batch_gpu], device=device)
        dummy_param = torch.zeros([batch_gpu, net.param_dim], device=device) if getattr(net, 'param_dim', 0) > 0 else None
        dummy_labels = torch.zeros([batch_gpu, net.label_dim], device=device) if getattr(net, 'label_dim', 0) > 0 else None
        inputs = [dummy_x, dummy_sigma]
        if dummy_param is not None:
            inputs.append(dummy_param)
        if dummy_labels is not None:
            inputs.append(dummy_labels)
        misc.print_module_summary(net, inputs, max_nesting=2)

    # Setup training state.
    dist.print0('Setting up training state...')
    # Ensure output directory exists for checkpoints/snapshots/logs when running single-process.
    if dist.get_rank() == 0 and not os.path.isdir(run_dir):
        os.makedirs(run_dir, exist_ok=True)
    state = dnnlib.EasyDict(cur_nsmpl=0, total_elapsed_time=0)
    # Use DDP only if torch.distributed is initialized; otherwise keep plain module.
    if (device.type == 'cuda') and torch.distributed.is_available() and torch.distributed.is_initialized():
        ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[device])
    else:
        ddp = net
        
    loss_fn = dnnlib.util.construct_class_by_name(**loss_kwargs)
    optimizer = dnnlib.util.construct_class_by_name(params=net.parameters(), **optimizer_kwargs)
    ema = dnnlib.util.construct_class_by_name(net=net, **ema_kwargs) if ema_kwargs is not None else None

    # Load previous checkpoint and decide how long to train.
    checkpoint = dist.CheckpointIO(state=state, net=net, loss_fn=loss_fn, optimizer=optimizer, ema=ema)
    checkpoint.load_latest(run_dir)
    stop_at_nsmpl = total_nsmpl
    if slice_nsmpl is not None:
        granularity = checkpoint_nsmpl if checkpoint_nsmpl is not None else snapshot_nsmpl if snapshot_nsmpl is not None else batch_size
        slice_end_nsmpl = (state.cur_nsmpl + slice_nsmpl) // granularity * granularity # round down
        stop_at_nsmpl = min(stop_at_nsmpl, slice_end_nsmpl)
    assert stop_at_nsmpl > state.cur_nsmpl
    dist.print0(f'Training from {state.cur_nsmpl // 1000} ksmpl to {stop_at_nsmpl // 1000} ksmpl:')
    dist.print0()

    # Main training loop.
    dataset_sampler = misc.InfiniteSampler(dataset=dataset_obj, rank=dist.get_rank(), num_replicas=dist.get_world_size(), seed=seed, start_idx=state.cur_nsmpl)
    dataset_iterator = iter(dnnlib.util.construct_class_by_name(dataset=dataset_obj, sampler=dataset_sampler, batch_size=batch_gpu, **dataloader_kwargs))
    prev_status_nsmpl = state.cur_nsmpl
    cumulative_training_time = 0
    start_nsmpl = state.cur_nsmpl
    stats_jsonl = None
    use_cuda = (device.type == 'cuda') and torch.cuda.is_available()
    while True:
        done = (state.cur_nsmpl >= stop_at_nsmpl)

        # Report status.
        if status_nsmpl is not None and (done or state.cur_nsmpl % status_nsmpl == 0) and (state.cur_nsmpl != start_nsmpl or start_nsmpl == 0):
            cur_time = time.time()
            state.total_elapsed_time += cur_time - prev_status_time
            cur_process = psutil.Process(os.getpid())
            cpu_memory_usage = sum(p.memory_info().rss for p in [cur_process] + cur_process.children(recursive=True))
            peak_alloc = torch.cuda.max_memory_allocated(device) / 2**30 if use_cuda else 0.0
            peak_reserved = torch.cuda.max_memory_reserved(device) / 2**30 if use_cuda else 0.0
            dist.print0(' '.join(['Status:',
                'ksmpl',         f"{training_stats.report0('Progress/ksmpl',                              state.cur_nsmpl / 1e3):<9.1f}",
                'time',         f"{dnnlib.util.format_time(training_stats.report0('Timing/total_sec',   state.total_elapsed_time)):<12s}",
                'sec/tick',     f"{training_stats.report0('Timing/sec_per_tick',                        cur_time - prev_status_time):<8.2f}",
                'sec/ksmpl',     f"{training_stats.report0('Timing/sec_per_ksmpl',                        cumulative_training_time / max(state.cur_nsmpl - prev_status_nsmpl, 1) * 1e3):<7.3f}",
                'maintenance',  f"{training_stats.report0('Timing/maintenance_sec',                     cur_time - prev_status_time - cumulative_training_time):<7.2f}",
                'cpumem',       f"{training_stats.report0('Resources/cpu_mem_gb',                       cpu_memory_usage / 2**30):<6.2f}",
                'gpumem',       f"{training_stats.report0('Resources/peak_gpu_mem_gb',                  peak_alloc):<6.2f}",
                'reserved',     f"{training_stats.report0('Resources/peak_gpu_mem_reserved_gb',         peak_reserved):<6.2f}",
            ]))
            cumulative_training_time = 0
            prev_status_nsmpl = state.cur_nsmpl
            prev_status_time = cur_time
            if use_cuda:
                torch.cuda.reset_peak_memory_stats()

            # Flush training stats.
            training_stats.default_collector.update()
            if dist.get_rank() == 0:
                if stats_jsonl is None:
                    stats_jsonl = open(os.path.join(run_dir, 'stats.jsonl'), 'at')
                fmt = {'Progress/tick': '%.0f', 'Progress/ksmpl': '%.3f', 'timestamp': '%.3f'}
                items = [(name, value.mean) for name, value in training_stats.default_collector.as_dict().items()] + [('timestamp', time.time())]
                items = [f'"{name}": ' + (fmt.get(name, '%g') % value if np.isfinite(value) else 'NaN') for name, value in items]
                stats_jsonl.write('{' + ', '.join(items) + '}\n')
                stats_jsonl.flush()

            # Update progress and check for abort.
            dist.update_progress(state.cur_nsmpl // 1000, stop_at_nsmpl // 1000)
            if state.cur_nsmpl == stop_at_nsmpl and state.cur_nsmpl < total_nsmpl:
                dist.request_suspend()
            if dist.should_stop() or dist.should_suspend():
                done = True

        # Save network snapshot.
        if snapshot_nsmpl is not None and state.cur_nsmpl % snapshot_nsmpl == 0 and (state.cur_nsmpl != start_nsmpl or start_nsmpl == 0) and dist.get_rank() == 0:
            ema_list = ema.get() if ema is not None else optimizer.get_ema(net) if hasattr(optimizer, 'get_ema') else net
            ema_list = ema_list if isinstance(ema_list, list) else [(ema_list, '')]
            for ema_net, ema_suffix in ema_list:
                data = dnnlib.EasyDict(encoder=None, dataset_kwargs=dataset_kwargs, loss_fn=loss_fn)
                data.ema = copy.deepcopy(ema_net).cpu().eval().requires_grad_(False).to(torch.float16)
                fname = f'network-snapshot-{state.cur_nsmpl//1000:07d}{ema_suffix}.pkl'
                dist.print0(f'Saving {fname} ... ', end='', flush=True)
                with open(os.path.join(run_dir, fname), 'wb') as f:
                    pickle.dump(data, f)
                dist.print0('done')
                del data # conserve memory

        # Save state checkpoint.
        if checkpoint_nsmpl is not None and (done or state.cur_nsmpl % checkpoint_nsmpl == 0) and state.cur_nsmpl != start_nsmpl:
            checkpoint.save(os.path.join(run_dir, f'training-state-{state.cur_nsmpl//1000:07d}.pt'))
            # Only check DDP consistency if distributed has been initialized and using multi-process.
            if torch.distributed.is_available() and torch.distributed.is_initialized() and dist.get_world_size() > 1:
                misc.check_ddp_consistency(net)

        # Done?
        if done:
            break

        # Evaluate loss and accumulate gradients.
        batch_start_time = time.time()
        misc.set_random_seed(seed, dist.get_rank(), state.cur_nsmpl)
        optimizer.zero_grad(set_to_none=True)
        for round_idx in range(num_accumulation_rounds):
            with misc.ddp_sync(ddp, (round_idx == num_accumulation_rounds - 1)):
                seqs, params, labels = next(dataset_iterator)
                seqs = seqs.to(device)
                params = params.to(device) if (isinstance(params, torch.Tensor) and params.numel() > 0) else None
                labels = labels.to(device) if (isinstance(labels, torch.Tensor) and labels.numel() > 0) else None
                loss = loss_fn(net=ddp, x=seqs, params=params, labels=labels)
                training_stats.report('Loss/loss', loss)
                loss.sum().mul(loss_scaling / batch_gpu_total).backward()

        # Run optimizer and update weights.
        lr = dnnlib.util.call_func_by_name(cur_nsmpl=state.cur_nsmpl, batch_size=batch_size, **lr_kwargs)
        training_stats.report('Loss/learning_rate', lr)
        for g in optimizer.param_groups:
            g['lr'] = lr
        if force_finite:
            for param in net.parameters():
                if param.grad is not None:
                    torch.nan_to_num(param.grad, nan=0, posinf=0, neginf=0, out=param.grad)
        optimizer.step()

        # Update EMA and training state.
        state.cur_nsmpl += batch_size
        if ema is not None:
            # EMA implementations expect argument name 'cur_nimg'; pass sample count.
            ema.update(cur_nimg=state.cur_nsmpl, batch_size=batch_size)
        cumulative_training_time += time.time() - batch_start_time

#----------------------------------------------------------------------------
