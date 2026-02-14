import os
import pickle
import tempfile
import numpy as np
import torch

from training_1d.dataset_1d import CtsPklDataset


class _DummyCTS:
    def __init__(self, N=8, L=256, D=4):
        rng = np.random.default_rng(123)
        self.data = rng.standard_normal((N, L)).astype(np.float32)
        self.params = rng.standard_normal((N, D)).astype(np.float32)
        self.freqs = np.linspace(-3, 3, L, dtype=np.float32)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        pkl_path = os.path.join(tmp, 'dummy.pkl')
        with open(pkl_path, 'wb') as f:
            pickle.dump(_DummyCTS(), f)

        # x: global zscore, y: global zscore
        ds = CtsPklDataset(path=pkl_path, use_labels=True, normalize='zscore_global')
        x, y = ds[0]
        assert x.shape[0] == 1 and x.ndim == 2
        assert y.ndim == 1 and y.shape[0] == ds.params_np.shape[1]

        # x: per-sample zscore, y: None
        ds2 = CtsPklDataset(path=pkl_path, use_labels=True, normalize={'x': 'zscore_per_sample', 'y': None})
        x2, y2 = ds2[0]
        assert torch.isclose(x2.mean(), torch.tensor(0.), atol=1e-4)
        assert y2.shape[0] == ds2.params_np.shape[1]  # unchanged scale

        print('OK: dataset normalization modes')


if __name__ == '__main__':
    main()

