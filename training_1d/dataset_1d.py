import os
import sys
from typing import Optional, Tuple, Union, Dict, List, Any
import numpy as np
import torch
from torch.utils.data import Dataset
import warnings
from torch_utils import persistence
from abc import ABC, abstractmethod

@persistence.persistent_class
class ParamScaler(torch.nn.Module):
    def __init__(self, nfeatures: int, methods: dict = None, ext_params: dict = None, min_std: float = 1e-12):
        # Note: We do not use register_buffer for simplicity. This scaler lives on CPU
        # and @persistent_class will pickle its state (methods/mode/p0/p1) alongside code.
        super().__init__()
        self.nfeatures = nfeatures
        # ユーザ向けの表現は文字列辞書（既定は zscore）
        self.methods: Dict[str, str] = {str(i): "zscore" for i in range(nfeatures)}
        def _canon(m: str) -> str:
            m = str(m).lower()
            # 同義語を正規化
            if m in ("normal", "zscore", "z-score", "standard", "standardize", "standardization"):
                return "zscore"
            if m in ("minmax",):
                return "minmax"
            if m in ("log",):
                return "log"
            if m in ("log1p",):
                return "log1p"
            if m in ("none", "identity"):
                return "none"
            return m
        if isinstance(methods, dict):
            for i, method in methods.items():
                j = int(i)
                if 0 <= j < nfeatures:
                    self.methods[str(j)] = _canon(method)
                else:
                    raise ValueError(f"Invalid feature index: {i}. Must be an integer between 0 and {nfeatures-1}.")
        elif methods is not None:
            raise ValueError("Methods must be a dict.")

        # ベクトル化用: モードは整数で保持（Tensor属性として保持）
        self._mode_map = {"none": 0, "zscore": 1, "normal": 1, "log": 3, "log1p": 4, "minmax": 2}
        mode_vals = [self._mode_map.get(self.methods[str(i)], self._mode_map["zscore"]) for i in range(nfeatures)]
        self.mode = torch.tensor(mode_vals, dtype=torch.int64)
        # 統計パラメータ（Tensor属性）。精度確保のため内部はfloat64で保持、演算時に入力dtypeへ合わせる。
        self.p0 = torch.zeros(nfeatures, dtype=torch.float64)
        self.p1 = torch.ones(nfeatures, dtype=torch.float64)
        # Allow very small standard deviations for physical data.
        self.min_std: float = float(min_std)

        # 外部指定（fitで上書きしない対象）
        self.ext_params: Dict[str, Dict] = {}
        if ext_params:
            self._load_params(ext_params)

    @property
    def D(self):
        return self.nfeatures

    def _load_params(self, params):
        self.ext_params = {}
        for i, p in params.items():
            key = str(i)
            method = self.methods.get(key, "zscore")
            idx = int(key)
            if method in ("zscore", "normal", "log", "log1p"):
                mean = p.get("mean", p.get("p0", None))
                std = p.get("std", p.get("p1", None))
                if mean is None or std is None:
                    raise ValueError(f"Parameters for feature {key} are not properly defined.")
                self.p0[idx] = torch.as_tensor(mean, dtype=self.p0.dtype)
                self.p1[idx] = torch.as_tensor(std, dtype=self.p1.dtype)
            elif method == "minmax":
                vmin = p.get("min", p.get("p0", None))
                vmax = p.get("max", p.get("p1", None))
                if vmin is None or vmax is None:
                    raise ValueError(f"Parameters for feature {key} are not properly defined.")
                self.p0[idx] = torch.as_tensor(vmin, dtype=self.p0.dtype)
                self.p1[idx] = torch.as_tensor(vmax, dtype=self.p1.dtype)
            elif method == "none":
                pass
            else:
                raise ValueError(f"Unknown method: {method}")
            self.ext_params[key] = {"method": method}

    def fit(self, X: torch.Tensor| np.ndarray):
        """
        X are required to be a 2D tensor or numpy array of shape [N, D].
        """
        if isinstance(X, np.ndarray):
            X = torch.as_tensor(X, dtype=torch.float32).detach().cpu().clone()
        elif isinstance(X, torch.Tensor):
            X = X.detach().to(torch.float32).cpu().clone()
        assert X.ndim == 2, "Input data must be a 2D tensor or numpy array."
        assert X.shape[1] == self.nfeatures, f"Input data must have {self.nfeatures} features."
        D = self.nfeatures
        # compute in float64 for accuracy; clamp by configurable min_std
        eps64 = torch.as_tensor(self.min_std, dtype=torch.float64)
        X64 = X.to(torch.float64)
        # ext指定のない次元のみ計算
        ext_mask = torch.zeros(D, dtype=torch.bool)
        if len(self.ext_params) > 0:
            idxs = [int(k) for k in self.ext_params.keys()]
            ext_mask[idxs] = True
        mode = self.mode.cpu()

        def _set(idx_mask: torch.Tensor, p0: torch.Tensor, p1: torch.Tensor):
            if idx_mask.any():
                sel = idx_mask.nonzero(as_tuple=False).flatten()
                self.p0[sel] = p0.to(self.p0.dtype)
                self.p1[sel] = p1.to(self.p1.dtype)

        # zscore
        m = (mode == self._mode_map["zscore"]) & (~ext_mask)
        if m.any():
            Xn = X64[:, m]
            mean = Xn.mean(dim=0)
            std = Xn.std(dim=0, unbiased=False).clamp_min(eps64)
            _set(m, mean, std)
        # minmax
        m = (mode == self._mode_map["minmax"]) & (~ext_mask)
        if m.any():
            Xm = X64[:, m]
            vmin = Xm.amin(dim=0)
            vmax = Xm.amax(dim=0)
            _set(m, vmin, vmax)
        # log
        m = (mode == self._mode_map["log"]) & (~ext_mask)
        if m.any():
            Xl = torch.log(torch.clamp(X64[:, m], min=eps64))
            mean = Xl.mean(dim=0)
            std = Xl.std(dim=0, unbiased=False).clamp_min(eps64)
            _set(m, mean, std)
        # log1p
        m = (mode == self._mode_map["log1p"]) & (~ext_mask)
        if m.any():
            Xl1p = torch.log1p(torch.clamp(X64[:, m], min=0))
            mean = Xl1p.mean(dim=0)
            std = Xl1p.std(dim=0, unbiased=False).clamp_min(eps64)
            _set(m, mean, std)
        # none
        m = (mode == self._mode_map["none"]) & (~ext_mask)
        if m.any():
            zeros = torch.zeros(m.sum(), dtype=torch.float64)
            ones = torch.ones(m.sum(), dtype=torch.float64)
            _set(m, zeros, ones)

    def forward(self, X):
        X = X.clone()
        D = X.shape[1]
        assert D == self.nfeatures, f"Input data must have {self.nfeatures} features, but got {D} features."
        eps = torch.as_tensor(self.min_std, dtype=X.dtype, device=X.device)
        mode = self.mode.to(X.device)
        p0 = self.p0.to(device=X.device, dtype=X.dtype)
        p1 = self.p1.to(device=X.device, dtype=X.dtype)

        # zscore
        m = mode == self._mode_map["zscore"]
        if m.any():
            X[:, m] = (X[:, m] - p0[m]) / p1[m].clamp_min(eps)
        # minmax
        m = mode == self._mode_map["minmax"]
        if m.any():
            denom = (p1[m] - p0[m]).clamp_min(eps)
            X[:, m] = (X[:, m] - p0[m]) / denom
        # log
        m = mode == self._mode_map["log"]
        if m.any():
            X[:, m] = (torch.log(torch.clamp(X[:, m], min=eps)) - p0[m]) / p1[m].clamp_min(eps)
        # log1p
        m = mode == self._mode_map["log1p"]
        if m.any():
            X[:, m] = (torch.log1p(torch.clamp(X[:, m], min=0)) - p0[m]) / p1[m].clamp_min(eps)
        # none: 何もしない
        return X

    def inverse(self, X):
        X = X.clone()
        D = X.shape[1]
        assert D == self.nfeatures, f"Input data must have {self.nfeatures} features, but got {D} features."
        eps = torch.as_tensor(self.min_std, dtype=X.dtype, device=X.device)
        mode = self.mode.to(X.device)
        p0 = self.p0.to(device=X.device, dtype=X.dtype)
        p1 = self.p1.to(device=X.device, dtype=X.dtype)

        # zscore
        m = mode == self._mode_map["zscore"]
        if m.any():
            X[:, m] = X[:, m] * p1[m] + p0[m]
        # minmax
        m = mode == self._mode_map["minmax"]
        if m.any():
            X[:, m] = X[:, m] * (p1[m] - p0[m]) + p0[m]
        # log
        m = mode == self._mode_map["log"]
        if m.any():
            X[:, m] = X[:, m] * p1[m].clamp_min(eps) + p0[m]
            X[:, m] = torch.exp(X[:, m])
        # log1p
        m = mode == self._mode_map["log1p"]
        if m.any():
            X[:, m] = X[:, m] * p1[m].clamp_min(eps) + p0[m]
            X[:, m] = torch.expm1(X[:, m])
        return X

    def normalize(self, X):
        """
        単なる正規化関数なので、テンソルの追跡はしない。
        X are required to be a 2D tensor or numpy array of shape [N, D].
        """
        # X = self._to_numpy(X)
        assert X.ndim == 2, "Input data must be a 2D tensor or numpy array."
        assert X.shape[1] == self.nfeatures, f"Input data must have {self.nfeatures} features."

        if isinstance(X, np.ndarray):
            X = torch.tensor(X, dtype=torch.float32)
        elif isinstance(X, torch.Tensor):
            X = X.detach().clone()
        else:
            raise TypeError("Input data must be a numpy array or a torch tensor.")

        return self.forward(X)

    def denormalize(self, X):
        """
        単なる逆正規化関数なので、テンソルの追跡はしない。
        X are required to be a 2D tensor or numpy array of shape [N, D].
        """
        # X = self._to_numpy(X)

        if isinstance(X, list):
            return [self.inverse(d.to("cpu")) for d in X]

        assert X.shape[1] == self.nfeatures, f"Input data must have {self.nfeatures} features."
        assert X.ndim == 2, "Input data must be a 2D tensor or numpy array."
        if isinstance(X, np.ndarray):
            X = torch.tensor(X, dtype=torch.float32)
        elif isinstance(X, torch.Tensor):
            X = X.detach().clone()
        else:
            raise TypeError("Input data must be a numpy array or a torch tensor.")

        return self.inverse(X)

    def get_params_dict(self):
        """JSONなどに保存できるdict形式でパラメータを返す"""
        result: Dict[str, Dict] = {}
        for i in range(self.nfeatures):
            key = str(i)
            method = self.methods.get(key, "zscore")
            if method in ("zscore", "normal", "log", "log1p"):
                result[key] = {"method": method, "mean": float(self.p0[i].item()), "std": float(self.p1[i].item())}
            elif method == "minmax":
                result[key] = {"method": method, "min": float(self.p0[i].item()), "max": float(self.p1[i].item())}
            elif method == "none":
                result[key] = {"method": method}
            else:
                result[key] = {"method": method}
        return result

    @property
    def param0(self):
        """p0の値を返す"""
        return self.p0

    @property
    def param1(self):
        """p1の値を返す"""
        return self.p1

    def extra_repr(self):
        return f"methods={self.methods}"

# Backward-compat alias
FeatureScaler = ParamScaler

@persistence.persistent_class
class SequenceScaler1D(torch.nn.Module):
    """Scaler for 1D sequences shaped (N, C, L).

    - Applies the same transform along the length axis L (broadcast across L).
    - Stats can be computed per channel (per_channel=True) or shared across channels.
    - Supports methods: 'normal' (z-score), 'minmax', 'log', 'log1p', 'none'.

    Args:
        channels:     Number of channels C.
        method:       One of {'normal','minmax','log','log1p','none'}.
        per_channel:  If True, compute separate stats per channel; else share across channels.
        ext_params:   Optional dict to override p0/p1. Accepts:
                      - per_channel=True: {'mean': List[float] or Tensor[C], 'std': List[float] or Tensor[C]} for 'normal'/'log'/'log1p',
                                         {'min': List[float], 'max': List[float]} for 'minmax'.
                      - per_channel=False: same keys but scalars.
    """
    def __init__(self, channels: int, method: str = 'zscore', per_channel: bool = True, ext_params: Optional[Dict] = None, min_std: float = 1e-12):
        super().__init__()
        self.channels = int(channels)
        # 同義語を正規化
        mm = str(method).lower()
        if mm in ("normal", "zscore", "z-score", "standard", "standardize", "standardization"):
            self.method = "zscore"
        elif mm in ("minmax",):
            self.method = "minmax"
        elif mm in ("log",):
            self.method = "log"
        elif mm in ("log1p",):
            self.method = "log1p"
        elif mm in ("none", "identity"):
            self.method = "none"
        else:
            self.method = mm
        self.per_channel = bool(per_channel)
        self._mode_map = {"none": 0, "zscore": 1, "normal": 1, "minmax": 2, "log": 3, "log1p": 4}
        if self.method not in self._mode_map:
            raise ValueError(f"Unknown method: {self.method}")
        # Keep tensors as plain attributes (CPU). Use float64 internally for accuracy.
        self.mode = torch.tensor(self._mode_map[self.method], dtype=torch.int64)
        self.p0 = torch.zeros(self.channels, dtype=torch.float64)
        self.p1 = torch.ones(self.channels, dtype=torch.float64)
        # Minimum standard deviation (for numerical stability). Physical data can have tiny std (e-10), so allow small min.
        self.min_std: float = float(min_std)

        if ext_params:
            self._load_params(ext_params)

    @property
    def C(self):
        return self.channels

    @property
    def L(self):
        return self.seq_length

    def _as_vec(self, val: Union[float, List[float], torch.Tensor]) -> torch.Tensor:
        t = torch.as_tensor(val, dtype=torch.float32)
        if t.ndim == 0:
            t = t.expand(self.channels)
        elif t.numel() != self.channels:
            raise ValueError(f"Expected length {self.channels}, got {t.numel()}")
        return t

    def _load_params(self, params: Dict):
        if self.method in ('zscore', 'normal', 'log', 'log1p'):
            mean = params.get('mean', params.get('p0', None))
            std = params.get('std', params.get('p1', None))
            if mean is None or std is None:
                raise ValueError('ext_params must include mean/std (or p0/p1)')
            self.p0 = self._as_vec(mean).to(self.p0.dtype)
            self.p1 = self._as_vec(std).to(self.p1.dtype)
        elif self.method == 'minmax':
            vmin = params.get('min', params.get('p0', None))
            vmax = params.get('max', params.get('p1', None))
            if vmin is None or vmax is None:
                raise ValueError('ext_params must include min/max (or p0/p1)')
            self.p0 = self._as_vec(vmin).to(self.p0.dtype)
            self.p1 = self._as_vec(vmax).to(self.p1.dtype)
        elif self.method == 'none':
            pass

    def fit(self, X: Union[torch.Tensor, np.ndarray]):
        if isinstance(X, np.ndarray):
            X = torch.as_tensor(X, dtype=torch.float32)
        elif isinstance(X, torch.Tensor):
            X = X.detach().to(torch.float32)
        else:
            raise TypeError('X must be Tensor or ndarray')
        assert X.ndim == 3, f"Expected X shape (N,C,L), got {tuple(X.shape)}"
        assert X.shape[1] == self.channels, f"channels mismatch: {X.shape[1]} vs {self.channels}"

        self.seq_length = X.shape[2]
    

        # Compute stats in float64 for better accuracy, then clamp with configurable min_std.
        eps64 = torch.as_tensor(self.min_std, dtype=torch.float64)
        X64 = X.to(torch.float64)
        reduce_dims = (0, 2) if self.per_channel else (0, 1, 2)

        if self.method == 'zscore':
            mu = X64.mean(dim=reduce_dims)
            sd = X64.std(dim=reduce_dims, unbiased=False).clamp_min(eps64)
            mu = mu if self.per_channel else mu.expand(self.channels)
            sd = sd if self.per_channel else sd.expand(self.channels)
            self.p0 = mu.to(self.p0.dtype)
            self.p1 = sd.to(self.p1.dtype)
        elif self.method == 'minmax':
            vmin = X64.amin(dim=reduce_dims)
            vmax = X64.amax(dim=reduce_dims)
            vmin = vmin if self.per_channel else vmin.expand(self.channels)
            vmax = vmax if self.per_channel else vmax.expand(self.channels)
            self.p0 = vmin.to(self.p0.dtype)
            self.p1 = vmax.to(self.p1.dtype)
        elif self.method == 'log':
            Xl = torch.log(torch.clamp(X64, min=eps64))
            mu = Xl.mean(dim=reduce_dims)
            sd = Xl.std(dim=reduce_dims, unbiased=False).clamp_min(eps64)
            mu = mu if self.per_channel else mu.expand(self.channels)
            sd = sd if self.per_channel else sd.expand(self.channels)
            self.p0 = mu.to(self.p0.dtype)
            self.p1 = sd.to(self.p1.dtype)
        elif self.method == 'log1p':
            Xl1 = torch.log1p(torch.clamp(X64, min=0))
            mu = Xl1.mean(dim=reduce_dims)
            sd = Xl1.std(dim=reduce_dims, unbiased=False).clamp_min(eps64)
            mu = mu if self.per_channel else mu.expand(self.channels)
            sd = sd if self.per_channel else sd.expand(self.channels)
            self.p0 = mu.to(self.p0.dtype)
            self.p1 = sd.to(self.p1.dtype)
        elif self.method == 'none':
            self.p0 = torch.zeros_like(self.p0)
            self.p1 = torch.ones_like(self.p1)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        X = X.clone()
        assert X.ndim == 3 and X.shape[1] == self.channels
        eps = torch.as_tensor(self.min_std, dtype=X.dtype, device=X.device)
        p0 = self.p0.to(device=X.device, dtype=X.dtype).view(1, self.channels, 1)
        p1 = self.p1.to(device=X.device, dtype=X.dtype).view(1, self.channels, 1)
        if self.method in ('zscore', 'normal'):
            return (X - p0) / p1.clamp_min(eps)
        if self.method == 'minmax':
            denom = (p1 - p0).clamp_min(eps)
            return (X - p0) / denom
        if self.method == 'log':
            return (torch.log(torch.clamp(X, min=eps)) - p0) / p1.clamp_min(eps)
        if self.method == 'log1p':
            return (torch.log1p(torch.clamp(X, min=0)) - p0) / p1.clamp_min(eps)
        return X

    def inverse(self, X: torch.Tensor) -> torch.Tensor:
        X = X.clone()
        assert X.ndim == 3 and X.shape[1] == self.channels
        eps = torch.as_tensor(self.min_std, dtype=X.dtype, device=X.device)
        p0 = self.p0.to(device=X.device, dtype=X.dtype).view(1, self.channels, 1)
        p1 = self.p1.to(device=X.device, dtype=X.dtype).view(1, self.channels, 1)
        if self.method in ('zscore', 'normal'):
            return X * p1 + p0
        if self.method == 'minmax':
            return X * (p1 - p0) + p0
        if self.method == 'log':
            Y = X * p1.clamp_min(eps) + p0
            return torch.exp(Y)
        if self.method == 'log1p':
            Y = X * p1.clamp_min(eps) + p0
            return torch.expm1(Y)
        return X

    def get_params_dict(self) -> Dict:
        if self.method in ('zscore', 'normal', 'log', 'log1p'):
            if self.per_channel:
                return dict(method=self.method, mean=self.p0.tolist(), std=self.p1.tolist())
            return dict(method=self.method, mean=float(self.p0.mean().item()), std=float(self.p1.mean().item()))
        if self.method == 'minmax':
            if self.per_channel:
                return dict(method=self.method, min=self.p0.tolist(), max=self.p1.tolist())
            return dict(method=self.method, min=float(self.p0.mean().item()), max=float(self.p1.mean().item()))
        return dict(method='none')

    # Convenience wrappers (no grad tracking)
    def normalize(self, X: Union[torch.Tensor, np.ndarray]) -> torch.Tensor:
        if isinstance(X, np.ndarray):
            X = torch.as_tensor(X, dtype=torch.float32)
        elif isinstance(X, torch.Tensor):
            X = X.detach().clone()
        else:
            raise TypeError('X must be Tensor or ndarray')
        assert X.ndim == 3
        return self.forward(X)

    def denormalize(self, X: Union[torch.Tensor, np.ndarray]) -> torch.Tensor:
        if isinstance(X, np.ndarray):
            X = torch.as_tensor(X, dtype=torch.float32)
        elif isinstance(X, torch.Tensor):
            X = X.detach().clone()
        else:
            raise TypeError('X must be Tensor or ndarray')
        assert X.ndim == 3
        return self.inverse(X)

class Dataset1dim(ABC):
    @abstractmethod
    def __init__(self, param_scaler: ParamScaler, data_scaler: SequenceScaler1D, is_label: bool = False,
                 param_names: List[str] = None, print_normalization=True):
        if not isinstance(param_scaler, ParamScaler):
            raise TypeError("scaler must be an instance of ParamScaler")
        if not isinstance(data_scaler, SequenceScaler1D):
            raise TypeError("data_scaler must be an instance of SequenceScaler1D")
        self.param_scaler = param_scaler
        self.data_scaler = data_scaler
        self.nfeature = self.param_scaler.nfeatures
        self.param_names = param_names
        self.is_label = is_label

        if print_normalization:
            # self.param_names が存在する場合は、特徴量名も表示する.特徴名の列数はそろえること

            params = self.param_scaler.get_params_dict()
            if self.param_names:
                str_max = max([len(name) for name in self.param_names])
                for i in range(self.nfeature):
                    param = params[str(i)]
                    if "mean" in param and "std" in param:
                        print(
                            f"feature {i} {self.param_names[i].rjust(str_max)}, {param['method']}, mean: {param['mean']:.4e} std: {param['std']:.4e}"
                        )
                    elif "min" in param and "max" in param:
                        print(
                            f"feature {i} {self.param_names[i].rjust(str_max)}, {param['method']}, min: {param['min']:.4e} max: {param['max']:.4e}"
                        )
                    elif "method" in param and param["method"] == "none":
                        print(f"feature {i} {self.param_names[i].rjust(str_max)}, {param['method']}")

            else:
                for i in range(self.nfeature):
                    print(f"feature {i} {params[str(i)]}")

    @abstractmethod
    def __getitem__(self, idx):
        pass

    @abstractmethod
    def __len__(self):
        pass

    def get_all_data(self):
        # 全データを返す
        # return self.data   for example
        pass

    def normalize(self, data):
        return self.param_scaler.normalize(data)

    def denormalize(self, data):
        if isinstance(data, list):
            return [self.param_scaler.denormalize(d.to("cpu")) for d in data]
        elif isinstance(data, torch.Tensor):
            data = data.to("cpu")
            return self.param_scaler.denormalize(data)

    

class Dataset1dim2(torch.utils.data.Dataset, ABC):
    def __init__(self, *,
                 param_scaler: Optional[ParamScaler] = None,
                 data_scaler: Optional[SequenceScaler1D] = None,
                 mode: str = 'precompute',
                 param_names: Optional[list[str]] = None,
                 dtype: torch.dtype = torch.float32):
        self.param_scaler = param_scaler
        self.data_scaler = data_scaler
        self.mode = mode
        self.dtype = dtype
        self.param_names = param_names

        self.seq_length = data_scaler.seq_length if data_scaler else 1
        self.seq_channels = data_scaler.channels if data_scaler else 1
        self.param_dim = param_scaler.nfeatures if param_scaler else 0
        self.label_dim = 0


    @property
    def has_params(self) -> bool:
        return self.param_dim > 0

    @property
    def has_labels(self) -> bool:
        return self.label_dim > 0
    
    @abstractmethod
    def __len__(self) -> int:
        ...

    @abstractmethod
    def _get_item_raw(self, idx: int) -> Any:
        """
        1サンプルを返す。返り値は (x), (x,params), (x,params,labels) か dict({'x', 'params', 'labels'})
        x は (C,L) もしくは (L,)（この場合は (1,L) に揃える）
        未使用の params/labels は None でも可（空テンソルに正規化される）
        """
        ...

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, params, labels = self._to_tuple3(self._get_item_raw(idx))
        return x.to(self.dtype), params.to(self.dtype), labels.to(self.dtype)

    def _to_tuple3(self, sample: Any) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # 受け口: tuple(1/2/3) or dict
        if isinstance(sample, dict):
            x = sample['x'] 
            params = sample.get('params', None)
            labels = sample.get('labels', None)
        elif isinstance(sample, tuple):
            if len(sample) == 3: x, params, labels = sample
            elif len(sample) == 2: x, params = sample; labels = None
            elif len(sample) == 1: x, = sample; params = labels = None
            else: raise TypeError('Unsupported tuple length from _get_item_raw')
        else:
            # 1要素相当として扱う
            x, params, labels = sample, None, None

        # x: (C,L) へ
        x = torch.as_tensor(x)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        assert x.ndim == 2, f'Expected x as (C,L), got {tuple(x.shape)}'

        # params/labels: 1次元 or 空(0,)
        def to_1d_or_empty(v):
            if v is None:
                return torch.empty(0, dtype=self.dtype)
            t = torch.as_tensor(v)
            return t.flatten()
        params = to_1d_or_empty(params)
        labels = to_1d_or_empty(labels)
        return x, params, labels

    def print_normalization(self) -> None:
        # Data (sequence) stats
        if self.data_scaler is not None:
            ds = self.data_scaler
            print('Data normalization:')
            method = ds.method
            if method in ('zscore', 'normal', 'log', 'log1p'):
                for c in range(ds.channels):
                    mu = float(ds.p0[c].item())
                    sd = float(ds.p1[c].item())
                    print(f'- ch {c:02d}: {method}, mean: {mu:.4e} std: {sd:.4e}')
            elif method == 'minmax':
                for c in range(ds.channels):
                    vmin = float(ds.p0[c].item())
                    vmax = float(ds.p1[c].item())
                    print(f'- ch {c:02d}: minmax, min: {vmin:.4e} max: {vmax:.4e}')
            else:
                print(f'- method: {method}')

        # Param stats
        if self.param_scaler is not None and self.param_dim > 0:
            ps = self.param_scaler.get_params_dict()
            print('Param normalization:')
            if self.param_names:
                pad = max(len(n) for n in self.param_names)
                for i in range(self.param_dim):
                    d = ps[str(i)]
                    name = self.param_names[i].rjust(pad)
                    if 'mean' in d and 'std' in d:
                        print(f'- {i:02d} {name}: {d["method"]}, mean: {d["mean"]:.4e} std: {d["std"]:.4e}')
                    elif 'min' in d and 'max' in d:
                        print(f'- {i:02d} {name}: {d["method"]}, min: {d["min"]:.4e} max: {d["max"]:.4e}')
                    else:
                        print(f'- {i:02d} {name}: {d["method"]}')
            else:
                for i in range(self.param_dim):
                    print(f'- {i:02d}: {ps[str(i)]}')
