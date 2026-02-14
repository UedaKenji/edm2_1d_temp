# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

import os
import re
import socket
import torch
import torch.distributed
from . import training_stats

_sync_device = None

#----------------------------------------------------------------------------

def init():
    global _sync_device

    if not torch.distributed.is_initialized():
        # Setup some reasonable defaults for env-based distributed init if
        # not set by the running environment.
        if 'MASTER_ADDR' not in os.environ:
            os.environ['MASTER_ADDR'] = 'localhost'
        if 'MASTER_PORT' not in os.environ:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(('', 0))
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            os.environ['MASTER_PORT'] = str(s.getsockname()[1])
            s.close()
        if 'RANK' not in os.environ:
            os.environ['RANK'] = '0'
        if 'LOCAL_RANK' not in os.environ:
            os.environ['LOCAL_RANK'] = '0'
        if 'WORLD_SIZE' not in os.environ:
            os.environ['WORLD_SIZE'] = '1'
        backend = 'gloo' if os.name == 'nt' else 'nccl'
        init_method = 'env://?use_libuv=False' if os.name == 'nt' else 'env://'
        torch.distributed.init_process_group(backend=backend, init_method=init_method)
        torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', '0')))

    _sync_device = torch.device('cuda') if get_world_size() > 1 else None
    training_stats.init_multiprocessing(rank=get_rank(), sync_device=_sync_device)

#----------------------------------------------------------------------------

def get_rank():
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0

#----------------------------------------------------------------------------

def get_world_size():
    return torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1

#----------------------------------------------------------------------------

def should_stop():
    return False

#----------------------------------------------------------------------------

def should_suspend():
    return False

#----------------------------------------------------------------------------

def request_suspend():
    pass

#----------------------------------------------------------------------------

def update_progress(cur, total):
    pass

#----------------------------------------------------------------------------

def print0(*args, **kwargs):
    if get_rank() == 0:
        print(*args, **kwargs)

#----------------------------------------------------------------------------

class CheckpointIO:
    def __init__(self, **kwargs):
        self._state_objs = kwargs

    def save(self, pt_path, verbose=True):
        if verbose:
            print0(f'Saving {pt_path} ... ', end='', flush=True)
        data = dict()
        for name, obj in self._state_objs.items():
            if obj is None:
                data[name] = None
            elif isinstance(obj, dict):
                # Save as built-in dict to avoid requiring custom globals during unpickling.
                data[name] = dict(obj)
            elif hasattr(obj, 'state_dict'):
                data[name] = obj.state_dict()
            elif hasattr(obj, '__getstate__'):
                data[name] = obj.__getstate__()
            elif hasattr(obj, '__dict__'):
                data[name] = obj.__dict__
            else:
                raise ValueError(f'Invalid state object of type {type(obj).__name__}')
        if get_rank() == 0:
            torch.save(data, pt_path)
        if verbose:
            print0('done')

    def load(self, pt_path, verbose=True):
        if verbose:
            print0(f'Loading {pt_path} ... ', end='', flush=True)
        # PyTorch 2.6+ defaults to weights_only=True which restricts unpickling of
        # non-builtin globals (e.g., dnnlib.util.EasyDict). Be permissive but safe:
        # 1) allowlist EasyDict when supported; 2) prefer safe load; 3) fall back.
        try:
            from torch.serialization import add_safe_globals, safe_globals  # type: ignore
        except Exception:
            add_safe_globals = None
            safe_globals = None
        try:
            if add_safe_globals is not None:
                add_safe_globals([dnnlib.EasyDict])  # allowlist for current process
        except Exception:
            pass
        data = None
        # Try safe load with weights_only=True first.
        try:
            if safe_globals is not None:
                with safe_globals([dnnlib.EasyDict]):
                    data = torch.load(pt_path, map_location=torch.device('cpu'), weights_only=True)  # type: ignore
            else:
                # Older torch without safe_globals: attempt normal load with weights_only=False.
                data = torch.load(pt_path, map_location=torch.device('cpu'), weights_only=False)  # type: ignore
        except Exception:
            # Final fallback (trusted local checkpoints only): unguarded load.
            data = torch.load(pt_path, map_location=torch.device('cpu'), weights_only=False)  # type: ignore
        for name, obj in self._state_objs.items():
            if obj is None:
                continue
            # Be robust to missing or None entries in older checkpoints.
            state = None
            try:
                state = data.get(name, None) if isinstance(data, dict) else None
            except Exception:
                state = None
            if isinstance(obj, dict):
                if state is not None:
                    obj.clear()
                    obj.update(state)
            elif hasattr(obj, 'load_state_dict'):
                if state is not None:
                    obj.load_state_dict(state)
            elif hasattr(obj, '__setstate__'):
                if state is not None:
                    obj.__setstate__(state)
            elif hasattr(obj, '__dict__'):
                if state is not None:
                    obj.__dict__.clear()
                    obj.__dict__.update(state)
            else:
                raise ValueError(f'Invalid state object of type {type(obj).__name__}')
        if verbose:
            print0('done')

    def load_latest(self, run_dir, pattern=r'training-state-(\d+).pt', verbose=True):
        fnames = [entry.name for entry in os.scandir(run_dir) if entry.is_file() and re.fullmatch(pattern, entry.name)]
        if len(fnames) == 0:
            return None
        pt_path = os.path.join(run_dir, max(fnames, key=lambda x: float(re.fullmatch(pattern, x).group(1))))
        self.load(pt_path, verbose=verbose)
        return pt_path

#----------------------------------------------------------------------------
