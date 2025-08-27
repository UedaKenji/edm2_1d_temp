# networks_edm2.py 詳細解説

## 概要

`networks_edm2.py`は、EDM2論文の核心技術である改良されたU-Netアーキテクチャを実装しています。従来のEDMから大幅に進化した「Magnitude-Preserving Operations」と「Force Weight Normalization」を特徴とし、拡散モデルの訓練安定性と性能を革新的に改善しています。

## 核心技術：Magnitude-Preserving Operations

### 1. normalize() 関数 - 基礎的な正規化

```python
def normalize(x, dim=None, eps=1e-4):
    if dim is None:
        dim = list(range(1, x.ndim))  # デフォルト：バッチ次元以外全て
    norm = torch.linalg.vector_norm(x, dim=dim, keepdim=True, dtype=torch.float32)
    norm = torch.add(eps, norm, alpha=np.sqrt(norm.numel() / x.numel()))
    return x / norm.to(x.dtype)
```

**技術的ポイント**:
- **適応的ε調整**: `alpha=np.sqrt(norm.numel() / x.numel())` による動的な数値安定化
- **精度保持**: `dtype=torch.float32` で計算後、元の型に戻す
- **柔軟な次元指定**: バッチ次元を除く任意次元での正規化

### 2. mp_silu() - 大きさ保持SiLU活性化

```python
def mp_silu(x):
    return torch.nn.functional.silu(x) / 0.596
```

**数学的根拠**:
- SiLU(x) = x * sigmoid(x) の出力分散を補正
- 係数0.596は理論的に導出された最適値
- 信号の大きさ（RMS）を保持しながら非線形変換を実行

### 3. mp_sum() - 大きさ保持加算

```python
def mp_sum(a, b, t=0.5):
    return a.lerp(b, t) / np.sqrt((1 - t) ** 2 + t ** 2)
```

**設計思想**:
- `a.lerp(b, t)` = `a * (1-t) + b * t` の線形補間
- 分母 `np.sqrt((1 - t) ** 2 + t ** 2)` で信号の大きさを保持
- `t=0.5`時、分母は`√0.5 ≈ 0.707`となり、等重み加算を正規化

### 4. mp_cat() - 大きさ保持結合

```python
def mp_cat(a, b, dim=1, t=0.5):
    Na = a.shape[dim]  # aのチャンネル数
    Nb = b.shape[dim]  # bのチャンネル数
    C = np.sqrt((Na + Nb) / ((1 - t) ** 2 + t ** 2))  # 全体の正規化係数
    wa = C / np.sqrt(Na) * (1 - t)  # aの重み
    wb = C / np.sqrt(Nb) * t        # bの重み
    return torch.cat([wa * a, wb * b], dim=dim)
```

**高度な数学的設計**:
- チャンネル数の違いを考慮した重み付け
- 結合後の信号強度を結合前と同等に保持
- Skip connectionとmain pathの適切なバランス

## MPFourier クラス - フーリエ特徴量エンコーディング

```python
@persistence.persistent_class
class MPFourier(torch.nn.Module):
    def __init__(self, num_channels, bandwidth=1):
        super().__init__()
        self.register_buffer('freqs', 2 * np.pi * torch.randn(num_channels) * bandwidth)
        self.register_buffer('phases', 2 * np.pi * torch.rand(num_channels))

    def forward(self, x):
        y = x.to(torch.float32)
        y = y.ger(self.freqs.to(torch.float32))  # 外積でブロードキャスト
        y = y + self.phases.to(torch.float32)
        y = y.cos() * np.sqrt(2)  # √2で正規化
        return y.to(x.dtype)
```

**特徴**:
- **ランダム周波数**: ガウシアンノイズから生成された周波数
- **位相シフト**: 一様分布からの位相オフセット
- **正規化コサイン**: `* np.sqrt(2)` で分散を1に調整

## MPConv クラス - Force Weight Normalization

```python
@persistence.persistent_class
class MPConv(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel):
        super().__init__()
        self.out_channels = out_channels
        self.weight = torch.nn.Parameter(torch.randn(out_channels, in_channels, *kernel))

    def forward(self, x, gain=1):
        w = self.weight.to(torch.float32)
        
        # 革新的な二重正規化
        if self.training:
            with torch.no_grad():
                self.weight.copy_(normalize(w))  # 強制重み正規化
        w = normalize(w)  # 従来の重み正規化
        
        # Magnitude-preserving スケーリング
        w = w * (gain / np.sqrt(w[0].numel()))
        w = w.to(x.dtype)
        
        # 畳み込み実行
        if w.ndim == 2:
            return x @ w.t()  # 全結合層
        assert w.ndim == 4
        return torch.nn.functional.conv2d(x, w, padding=(w.shape[-1]//2,))
```

**Force Weight Normalizationの革新性**:
1. **訓練時**: `self.weight.copy_(normalize(w))` でパラメータ自体を正規化
2. **推論時**: `normalize(w)` で計算時正規化
3. **スケーリング**: `gain / np.sqrt(w[0].numel())` でfan-out正規化

## Block クラス - EDM2 U-Netの構成要素

```python
@persistence.persistent_class
class Block(torch.nn.Module):
    def __init__(self,
        in_channels, out_channels, emb_channels,
        flavor='enc',           # 'enc' または 'dec'
        resample_mode='keep',   # 'keep', 'up', 'down'
        attention=False,        # 自己注意機構
        res_balance=0.3,        # 残差分岐のバランス
        attn_balance=0.3,       # 注意分岐のバランス
        clip_act=256,          # 活性化クリッピング
    ):
```

### Block の内部構造

#### 1. メイン分岐処理
```python
def forward(self, x, emb):
    # リサンプリング
    x = resample(x, f=self.resample_filter, mode=self.resample_mode)
    
    # エンコーダー特有処理
    if self.flavor == 'enc':
        if self.conv_skip is not None:
            x = self.conv_skip(x)
        x = normalize(x, dim=1)  # Pixel normalization
```

#### 2. 残差分岐処理
```python
    # 残差計算
    y = self.conv_res0(mp_silu(x))
    
    # 埋め込み条件付け
    c = self.emb_linear(emb, gain=self.emb_gain) + 1
    y = mp_silu(y * c.unsqueeze(2).unsqueeze(3).to(y.dtype))
    
    # ドロップアウト
    if self.training and self.dropout != 0:
        y = torch.nn.functional.dropout(y, p=self.dropout)
    y = self.conv_res1(y)
    
    # 分岐結合
    x = mp_sum(x, y, t=self.res_balance)
```

#### 3. 自己注意メカニズム
```python
    if self.num_heads != 0:
        y = self.attn_qkv(x)
        y = y.reshape(y.shape[0], self.num_heads, -1, 3, y.shape[2] * y.shape[3])
        q, k, v = normalize(y, dim=2).unbind(3)  # Pixel norm & split
        
        # スケール済みドット積注意
        w = torch.einsum('nhcq,nhck->nhqk', q, k / np.sqrt(q.shape[2])).softmax(dim=3)
        y = torch.einsum('nhqk,nhck->nhcq', w, v)
        
        y = self.attn_proj(y.reshape(*x.shape))
        x = mp_sum(x, y, t=self.attn_balance)
```

**自己注意の特徴**:
- **Pixel Normalization**: クエリ・キー・バリューを正規化
- **効率的実装**: `torch.einsum` による高速計算
- **残差接続**: `mp_sum` でバランス調整

## UNet クラス - 完全なアーキテクチャ

### 初期化パラメータ
```python
@persistence.persistent_class
class UNet(torch.nn.Module):
    def __init__(self,
        img_resolution,                     # 画像解像度
        img_channels,                       # 画像チャンネル数
        label_dim,                          # クラスラベル次元
        model_channels=192,                 # ベースチャンネル数
        channel_mult=[1,2,3,4],            # 解像度別チャンネル倍率
        channel_mult_noise=None,            # ノイズ埋め込み倍率
        channel_mult_emb=None,              # 最終埋め込み倍率
        num_blocks=3,                       # 解像度あたりブロック数
        attn_resolutions=[16,8],            # 自己注意解像度
        label_balance=0.5,                  # ノイズ/クラス埋め込みバランス
        concat_balance=0.5,                 # スキップ接続バランス
    ):
```

### エンコーダー構築
```python
    # エンコーダー
    self.enc = torch.nn.ModuleDict()
    cout = img_channels + 1  # +1 for constant channel
    for level, channels in enumerate(cblock):
        res = img_resolution >> level
        if level == 0:
            # 最初の畳み込み
            self.enc[f'{res}x{res}_conv'] = MPConv(cout, channels, kernel=[3,3])
        else:
            # ダウンサンプリング
            self.enc[f'{res}x{res}_down'] = Block(cout, cout, cemb, 
                                                   flavor='enc', resample_mode='down')
        
        # 各解像度でのブロック
        for idx in range(num_blocks):
            self.enc[f'{res}x{res}_block{idx}'] = Block(
                cin, channels, cemb, flavor='enc', 
                attention=(res in attn_resolutions)
            )
```

### デコーダー構築
```python
    # デコーダー
    self.dec = torch.nn.ModuleDict()
    skips = [block.out_channels for block in self.enc.values()]
    
    for level, channels in reversed(list(enumerate(cblock))):
        res = img_resolution >> level
        if level == len(cblock) - 1:
            # 最深部
            self.dec[f'{res}x{res}_in0'] = Block(cout, cout, cemb, 
                                                flavor='dec', attention=True)
            self.dec[f'{res}x{res}_in1'] = Block(cout, cout, cemb, flavor='dec')
        else:
            # アップサンプリング
            self.dec[f'{res}x{res}_up'] = Block(cout, cout, cemb, 
                                               flavor='dec', resample_mode='up')
        
        # スキップ接続付きブロック
        for idx in range(num_blocks + 1):
            cin = cout + skips.pop()  # スキップ接続
            self.dec[f'{res}x{res}_block{idx}'] = Block(cin, channels, cemb, 
                                                       flavor='dec',
                                                       attention=(res in attn_resolutions))
```

### フォワードパス
```python
def forward(self, x, noise_labels, class_labels):
    # 埋め込み処理
    emb = self.emb_noise(self.emb_fourier(noise_labels))
    if self.emb_label is not None:
        emb = mp_sum(emb, self.emb_label(class_labels * np.sqrt(class_labels.shape[1])), 
                     t=self.label_balance)
    emb = mp_silu(emb)
    
    # 定数チャンネル追加
    x = torch.cat([x, torch.ones_like(x[:, :1])], dim=1)
    
    # エンコーダー
    skips = []
    for name, block in self.enc.items():
        x = block(x) if 'conv' in name else block(x, emb)
        skips.append(x)
    
    # デコーダー
    for name, block in self.dec.items():
        if 'block' in name:
            x = mp_cat(x, skips.pop(), t=self.concat_balance)
        x = block(x, emb)
    
    return self.out_conv(x, gain=self.out_gain)
```

## Precond クラス - 前処理システム

```python
@persistence.persistent_class
class Precond(torch.nn.Module):
    def __init__(self,
        img_resolution, img_channels, label_dim,
        use_fp16=True,              # FP16精度使用
        sigma_data=0.5,             # 訓練データ標準偏差
        logvar_channels=128,        # 不確実性推定次元
        **unet_kwargs,
    ):
        self.unet = UNet(img_resolution=img_resolution, img_channels=img_channels, 
                        label_dim=label_dim, **unet_kwargs)
        
        # 不確実性推定用
        self.logvar_fourier = MPFourier(logvar_channels)
        self.logvar_linear = MPConv(logvar_channels, 1, kernel=[])
```

### 前処理重み計算
```python
def forward(self, x, sigma, class_labels=None, force_fp32=False, return_logvar=False):
    x = x.to(torch.float32)
    sigma = sigma.to(torch.float32).reshape(-1, 1, 1, 1)
    
    # EDM前処理重み（論文Equation 7）
    c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
    c_out = sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2).sqrt()
    c_in = 1 / (self.sigma_data ** 2 + sigma ** 2).sqrt()
    c_noise = sigma.flatten().log() / 4
    
    # モデル実行
    x_in = (c_in * x).to(dtype)
    F_x = self.unet(x_in, c_noise, class_labels)
    D_x = c_skip * x + c_out * F_x.to(torch.float32)
    
    # 不確実性推定
    if return_logvar:
        logvar = self.logvar_linear(self.logvar_fourier(c_noise))
        return D_x, logvar
    return D_x
```

## 技術的革新点の総括

### 1. 数学的厳密性
- **信号保持**: 全ての操作で信号の大きさを理論的に保持
- **数値安定性**: 適応的な正規化とクリッピング
- **理論的裏付け**: 各係数は数学的に導出された最適値

### 2. 訓練安定性
- **Force Weight Normalization**: 二重正規化による確実な収束
- **勾配流**: Magnitude-preserving operationsによる健全な勾配伝播
- **条件付け**: 埋め込みベースの柔軟な条件制御

### 3. アーキテクチャ設計
- **階層的構造**: マルチスケール特徴処理
- **注意機構**: 効率的な自己注意実装
- **スキップ接続**: バランス調整可能な残差学習

### 4. 実装品質
- **永続化**: ソースコード込みの完全なシリアライゼーション
- **型安全性**: 適切なデータ型管理
- **メモリ効率**: 不要な中間テンソル作成の回避

この実装は、拡散モデル分野における理論的・実装的な革新を統合した、極めて高品質な深層学習アーキテクチャです。