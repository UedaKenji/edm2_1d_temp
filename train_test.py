# %%
import os, glob, json, yaml

from training_1d import networks_edm2_1d
from training_1d import training_loop
import click
import numpy as np 
import matplotlib.pyplot as plt
import torch
import yaml
import dnnlib

# %%
from training_1d.dataset_1d import Dataset1dim,SequenceScaler1D,ParamScaler,Dataset1dim2

from typing import Dict

class CtsDataset(Dataset1dim2):

    def __init__(self, data_path: str = 'dataset_cts/cts_dataset100k.pkl',
                 data_method: str = 'zscore', per_channel: bool = True,
                 param_methods: Dict[int, str] = None):
        # Robust import to support older pickles that reference top-level module 'cts_dataset'
        from dataset_cts.cts_dataset import CTSdataset


        ds = CTSdataset.load_model(data_path)
        data_np = ds.data  # (N, L)
        params_np = ds.params  # (N, D)

        # Data scaler for (N, C=1, L)
        N, L = data_np.shape[0], data_np.shape[1]
        data_3d = data_np.reshape(N, 1, L)
        data_scaler = SequenceScaler1D(channels=1, method=data_method, per_channel=per_channel)
        data_scaler.fit(data_3d)
        self.data = data_scaler.normalize(data_3d)  # Tensor (N,1,L)

        # Param scaler for (N, D)
        D = params_np.shape[1]
        param_scaler = ParamScaler(nfeatures=D, methods=param_methods or {})
        param_scaler.fit(params_np)
        self.params = param_scaler.normalize(params_np)  # Tensor (N,D)

        param_names = ["ne (1e20/m^3)", "Te (eV)", "Ti (eV)", "C6_ratio"][:D]
        super().__init__(param_scaler=param_scaler, data_scaler=data_scaler,
                         param_names=param_names,)

    def _get_item_raw(self, idx):
        return self.data[idx], self.params[idx]

    def __len__(self):
        return len(self.data)


hoge = CtsDataset()



# %%
i = np.random.randint(0, len(hoge))
X,param  = hoge[i][0], hoge[i][1]



plt.plot(hoge.data_scaler.denormalize(X.unsqueeze(0)).detach().cpu().numpy().squeeze())

print(hoge.param_scaler.denormalize(param.unsqueeze(0)).detach().cpu().numpy().squeeze())

# %%
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Optional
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

    loss_scaling: float = 1.0  # Loss scaling factor for reducing FP16 under/overflows.
    force_finite: bool = True
    cudnn_benchmark: bool = True
    device: str = 'cuda'

    def __post_init__(self):
        self.parse_nsmpl()

    def update(self, cfg:dict):
        for key, value in cfg.items():
            if hasattr(self, key):
                if value is not None:   
                    setattr(self, key, value)
        self.parse_nsmpl()

    def parse_nsmpl(self):
        self.total_nsmpl = parse_nsmpl(self.total_nsmpl)
        self.status_nsmpl = parse_nsmpl(self.status_nsmpl)
        self.snapshot_nsmpl = parse_nsmpl(self.snapshot_nsmpl)
        self.checkpoint_nsmpl = parse_nsmpl(self.checkpoint_nsmpl)
        self.device = torch.device(self.device)
        self.batch_gpu = None if self.batch_gpu == 'None' else self.batch_gpu
        self.slice_nsmpl = None if self.slice_nsmpl in ['None', None] else self.parse_nsmpl(self.slice_nsmpl)



def parse_nsmpl(s):
    if isinstance(s, int):
        return s
    if s.endswith('Ki'):
        return int(s[:-2]) << 10
    if s.endswith('Mi'):
        return int(s[:-2]) << 20
    if s.endswith('Gi'):
        return int(s[:-2]) << 30
    return int(s)


# %%
def _load_yaml(path: str) -> dict:
    with open(path, 'r') as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise click.ClickException('YAML root must be a mapping (dict).')
    return data

config_yml = dnnlib.EasyDict(_load_yaml("tmpdata/my_test_w_attn.yaml"))
config_yml

# %%

cfg = TrainConfig(dataset_kwargs=dict(class_name='__main__.CtsDataset'), network_kwargs=config_yml.network, loss_kwargs=config_yml.loss
                  )
cfg.update(config_yml.training)



asdict(cfg)



# %%
training_loop.training_loop(**asdict(cfg))



# %%
