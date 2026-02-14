from dataclasses import dataclass
from typing import Any
import torch


@dataclass
class Interp1DOperator:
    """
    1次元の線形補間オペレータ．

    idx_left, idx_right:  各観測点 x_i を挟むグリッド点のインデックス (n_obs,)
    w_left, w_right:      それぞれの重み (n_obs,)
    """
    idx_left: torch.LongTensor   # (n_obs,)
    idx_right: torch.LongTensor  # (n_obs,)
    w_left: torch.Tensor         # (n_obs,)
    w_right: torch.Tensor        # (n_obs,)

    def __call__(self, F: torch.Tensor) -> torch.Tensor:
        """
        線形写像 y = A F を適用する．

        Parameters
        ----------
        F : torch.Tensor
            形状 (..., n_grid) のテンソル．
            末尾次元がグリッド方向．バッチ次元はいくつあってもよい．

        Returns
        -------
        y_hat : torch.Tensor
            形状 (..., n_obs) のテンソル．
        """
        # 末尾次元だけインデックスを抜き出す
        F_left = F[..., self.idx_left]   # (..., n_obs)
        F_right = F[..., self.idx_right] # (..., n_obs)

        # ブロードキャストで重み付き線形補間
        y_hat = self.w_left * F_left + self.w_right * F_right
        return y_hat


def _ensure_tensor(value: Any, *, device: torch.device | None) -> torch.Tensor:
    """Utility to move/cast inputs to tensors on the requested device."""
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value)
    if device is not None and value.device != device:
        value = value.to(device)
    return value


def build_interp1d_operator(
    X: torch.Tensor,
    x: torch.Tensor,
    device: torch.device | None = None,
) -> Interp1DOperator:
    """
    等間隔グリッド X 上の関数 F を，
    任意の観測点 x で線形補間して評価する写像 A を構成する．

    Parameters
    ----------
    X : torch.Tensor
        形状 (n_grid,) の 1 次元テンソル．
        単調増加な等間隔グリッドを仮定する．
    x : torch.Tensor
        形状 (n_obs,) の 1 次元テンソル．
        各要素が X.min() 以上 X.max() 以下であることを仮定する．

    Returns
    -------
    op : Interp1DOperator
        y = op(F) で，AF に相当する線形写像を適用できる．
    """
    X = _ensure_tensor(X, device=device)
    x = _ensure_tensor(x, device=device)

    if X.ndim != 1 or x.ndim != 1:
        raise ValueError("X と x はともに 1 次元テンソルである必要があります．")

    n_grid = X.shape[0]

    # 等間隔か一応チェック（厳密でなくある程度の許容誤差で）
    dx = (X[-1] - X[0]) / (n_grid - 1)
    X_lin = X[0] + dx * torch.arange(n_grid, device=device if device is not None else X.device, dtype=X.dtype)
    if not torch.allclose(X, X_lin, rtol=1e-5, atol=1e-7):
        raise ValueError("X は等間隔グリッドである必要があります．")

    # x が範囲内にあることを確認
    if (x < X[0]).any() or (x > X[-1]).any():
        raise ValueError("すべての x は X.min() 以上 X.max() 以下である必要があります．")

    # 各 x_i が属する区間 [X[j], X[j+1]] を searchsorted で求める
    # idx_right は (n_obs,) で，X[idx_right-1] <= x_i <= X[idx_right]
    idx_right = torch.searchsorted(X, x, right=True)

    # 境界処理（x == X[-1] のときに右端に行き過ぎないように）
    idx_right = idx_right.clamp(1, n_grid - 1)
    idx_left = idx_right - 1

    X_left = X[idx_left]   # (n_obs,)
    X_right = X[idx_right] # (n_obs,)

    # 線形補間の重み
    w_right = (x - X_left) / (X_right - X_left)
    w_left = 1.0 - w_right

    return Interp1DOperator(
        idx_left=idx_left.long(),
        idx_right=idx_right.long(),
        w_left=w_left,
        w_right=w_right,
    )


@dataclass
class AbelTransformOperator:
    """
    1次元アーベル変換を模した線形写像．

    入力: r 上の関数 F(r)
    出力: 接線半径 p に対する
          G(p) = 2 ∫_{r=p}^{r_max} F(r) * r / sqrt(r^2 - p^2) dr

    matrix: 形状 (n_tangent, n_radius) の変換行列
    """
    matrix: torch.Tensor  # (n_tangent, n_radius)
    r: torch.Tensor       # (n_radius,)
    p: torch.Tensor       # (n_tangent,)

    def __call__(self, F: torch.Tensor) -> torch.Tensor:
        """
        線形写像 y = A F を適用する．

        Parameters
        ----------
        F : torch.Tensor
            形状 (..., n_radius) のテンソル．
            末尾次元が半径方向．

        Returns
        -------
        G : torch.Tensor
            形状 (..., n_tangent) のテンソル．
        """
        return F @ self.matrix.T


def _validate_monotone_increasing(x: torch.Tensor, name: str) -> None:
    if x.ndim != 1:
        raise ValueError(f"{name} は 1 次元テンソルである必要があります．")
    if (x[1:] <= x[:-1]).any():
        raise ValueError(f"{name} は単調増加である必要があります．")


def _validate_1d(x: torch.Tensor, name: str) -> None:
    if x.ndim != 1:
        raise ValueError(f"{name} は 1 次元テンソルである必要があります．")


def build_abel_transform_operator(
    r: torch.Tensor,
    p: torch.Tensor,
    device: torch.device | None = None,
) -> AbelTransformOperator:
    """
    離散化した半径 r 上の関数 F(r) から，
    接線半径 p 上のアーベル変換を模した線形写像 A を構成する．

    Parameters
    ----------
    r : torch.Tensor
        形状 (n_radius,) の 1 次元テンソル．
        半径方向の離散化点 (単調増加, 非負)．
    p : torch.Tensor
        形状 (n_tangent,) の 1 次元テンソル．
        接線半径 (impact parameter)．0 以上 r.max() 以下を想定．
    device : torch.device | None
        出力行列のデバイス指定．

    Returns
    -------
    op : AbelTransformOperator
        G = op(F) で，アーベル変換を模した線形写像を適用できる．
    """
    r = _ensure_tensor(r, device=device)
    p = _ensure_tensor(p, device=device)
    if not torch.is_floating_point(r):
        r = r.to(torch.float32)
    if not torch.is_floating_point(p):
        p = p.to(torch.float32)

    _validate_monotone_increasing(r, "r")
    _validate_monotone_increasing(p, "p")

    if (r < 0).any():
        raise ValueError("r は非負である必要があります．")
    if (p < 0).any():
        raise ValueError("p は非負である必要があります．")
    if p.max() > r.max():
        raise ValueError("p は r.max() 以下である必要があります．")

    n_radius = r.shape[0]
    n_tangent = p.shape[0]
    matrix = torch.zeros((n_tangent, n_radius), device=r.device, dtype=r.dtype)

    for i in range(n_tangent):
        p_i = p[i]

        for j in range(n_radius - 1):
            r0 = r[j]
            r1 = r[j + 1]
            if (p_i >= r1).item():
                continue

            dr = r1 - r0
            if (dr <= 0).item():
                raise ValueError("r は単調増加である必要があります．")

            # 積分区間 [a, b]
            a = torch.maximum(p_i, r0)
            b = r1

            if (p_i <= 0).item():
                # p=0 のときは K(r,p)=2 なので厳密に積分できる
                dS = b - a
                dJ = 0.5 * (b * b - a * a)
            else:
                # S(r) = sqrt(r^2 - p^2), J(r) = 0.5*(r*S + p^2*log(r+S))
                Sa = torch.sqrt(torch.clamp(a * a - p_i * p_i, min=0))
                Sb = torch.sqrt(torch.clamp(b * b - p_i * p_i, min=0))
                log_a = torch.log(a + Sa)
                log_b = torch.log(b + Sb)
                Ja = 0.5 * (a * Sa + p_i * p_i * log_a)
                Jb = 0.5 * (b * Sb + p_i * p_i * log_b)
                dS = Sb - Sa
                dJ = Jb - Ja

            c0_fj = 1.0 + r0 / dr
            c1_fj = -1.0 / dr
            c0_fj1 = -r0 / dr
            c1_fj1 = 1.0 / dr

            w0 = 2.0 * (c0_fj * dS + c1_fj * dJ)
            w1 = 2.0 * (c0_fj1 * dS + c1_fj1 * dJ)

            matrix[i, j] += w0
            matrix[i, j + 1] += w1

    return AbelTransformOperator(matrix=matrix, r=r, p=p)
