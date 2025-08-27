# phema.py 詳細解説 - Post-hoc EMA の革新的実装

## 概要

`phema.py`は、EDM2論文の重要な技術革新である「Post-hoc EMA（事後指数移動平均）」を実装しています。従来のEMAの制約を克服し、訓練完了後に任意のEMAプロファイルを再構築できる革命的な手法です。

## 理論的背景：Power Function EMA

### 従来EMAの限界
```python
# 従来のEMA：訓練時に固定された減衰率
ema_param = beta * ema_param + (1 - beta) * current_param
```
**問題点**:
- 訓練開始時にEMA設定を決定する必要
- 異なる設定での比較には全訓練を再実行
- 最適なEMA設定の事前予測が困難

### Power Function EMAの数学的基盤

#### 1. 指数から標準偏差への変換
```python
def exp_to_std(exp):
    exp = np.float64(exp)
    std = np.sqrt((exp + 1) / (exp + 2) ** 2 / (exp + 3))
    return std
```
**数学的意味**:
- 冪関数EMAの指数パラメータを相対標準偏差に変換
- **Equation 123**: `std = √[(α+1) / (α+2)² / (α+3)]`
- より直感的な標準偏差による制御を可能にする

#### 2. 標準偏差から指数への変換（逆変換）
```python
def std_to_exp(std):
    std = np.float64(std)
    tmp = std.flatten() ** -2
    exp = [np.roots([1, 7, 16 - t, 12 - t]).real.max() for t in tmp]
    exp = np.float64(exp).reshape(std.shape)
    return exp
```
**Algorithm 2の実装**:
- 3次方程式 `α³ + 7α² + (16-1/σ²)α + (12-1/σ²) = 0` を解く
- `np.roots()` で数値的に解を求める
- 実数解の最大値を取得（物理的に意味のある解）

#### 3. 応答関数の構築
```python
def power_function_response(ofs, std, len, axis=0):
    ofs, std = np.broadcast_arrays(ofs, std)  # ブロードキャストで形状統一
    ofs = np.stack([np.float64(ofs)], axis=axis)
    exp = np.stack([std_to_exp(std)], axis=axis)
    
    s = [1] * exp.ndim
    s[axis] = -1
    t = np.arange(len).reshape(s)  # 時間軸の構築
    
    # Equation 121: 冪関数応答
    resp = np.where(t <= ofs, (t / ofs) ** exp, 0) / ofs * (exp + 1)
    resp = resp / np.sum(resp, axis=axis, keepdims=True)  # 正規化
    return resp
```

**応答関数の特性**:
- **有限サポート**: `t ≤ offset` の範囲のみで非零
- **冪関数形状**: `(t/offset)^α` の重み分布
- **正規化**: 重みの総和を1に調整

## 相関計算：EMAプロファイル間の内積

```python
def power_function_correlation(a_ofs, a_std, b_ofs, b_std):
    a_exp = std_to_exp(a_std)  # αa
    b_exp = std_to_exp(b_std)  # αb
    
    t_ratio = a_ofs / b_ofs  # オフセット比
    t_exp = np.where(a_ofs < b_ofs, b_exp, -a_exp)  # 条件分岐指数
    t_max = np.maximum(a_ofs, b_ofs)  # 最大オフセット
    
    # Equation 151: 解析的内積計算
    num = (a_exp + 1) * (b_exp + 1) * t_ratio ** t_exp
    den = (a_exp + b_exp + 1) * t_max
    return num / den
```

**高速計算の意義**:
- 数値積分を回避して解析的に計算
- O(1)の計算複雑度
- 高精度な内積値の提供

## PowerFunctionEMA クラス - 訓練時EMA追跡

```python
class PowerFunctionEMA:
    @torch.no_grad()
    def __init__(self, net, stds=[0.050, 0.100]):
        self.net = net  # 追跡対象ネットワーク
        self.stds = stds  # 標準偏差リスト
        self.emas = [copy.deepcopy(net) for _std in stds]  # EMA用コピー
```

### βの動的計算
```python
def power_function_beta(std, t_next, t_delta):
    """Equation 127: 動的β計算"""
    beta = (1 - t_delta / t_next) ** (std_to_exp(std) + 1)
    return beta
```

**数学的意味**:
- `t_next`: 次のステップでの総サンプル数
- `t_delta`: ステップあたりのサンプル数増加
- `(1 - Δt/t)^(α+1)`: 冪関数EMAの更新係数

### EMA更新メカニズム
```python
@torch.no_grad()
def update(self, cur_nimg, batch_size):
    for std, ema in zip(self.stds, self.emas):
        # 動的βの計算
        beta = power_function_beta(std=std, t_next=cur_nimg, t_delta=batch_size)
        
        # パラメータ更新
        for p_net, p_ema in zip(self.net.parameters(), ema.parameters()):
            p_ema.lerp_(p_net, 1 - beta)  # 線形補間による更新
```

**設計上の利点**:
- **適応的更新**: 訓練進行に応じてβが自動調整
- **複数追跡**: 異なる標準偏差のEMAを同時追跡
- **効率性**: 単一パスで複数EMAを更新

### バッファ同期機能
```python
@torch.no_grad()
def get(self):
    """EMAネットワークにバッファを同期"""
    for ema in self.emas:
        for p_net, p_ema in zip(self.net.buffers(), ema.buffers()):
            p_ema.copy_(p_net)  # BatchNorm統計量等を同期
    return [(ema, f'-{std:.3f}') for std, ema in zip(self.stds, self.emas)]
```

## Post-hoc再構築：solve_posthoc_coefficients

```python
def solve_posthoc_coefficients(in_ofs, in_std, out_ofs, out_std):
    """Algorithm 3: 線形連立方程式による係数解決"""
    in_ofs, in_std = np.broadcast_arrays(in_ofs, in_std)
    out_ofs, out_std = np.broadcast_arrays(out_ofs, out_std)
    
    # ベクトル化のためのreshape
    rv = lambda x: np.float64(x).reshape(-1, 1)
    cv = lambda x: np.float64(x).reshape(1, -1)
    
    # 相関行列の構築
    A = power_function_correlation(rv(in_ofs), rv(in_std), cv(in_ofs), cv(in_std))
    B = power_function_correlation(rv(in_ofs), rv(in_std), cv(out_ofs), cv(out_std))
    
    # 線形システム Ax = B を解決
    X = np.linalg.solve(A, B)
    X = X / np.sum(X, axis=0)  # 正規化
    return X
```

### アルゴリズムの数学的背景

#### 線形システムの構築
入力EMAプロファイル `{(ofs_i, std_i)}` から出力EMAプロファイル `{(ofs_j, std_j)}` への変換を考える:

```
出力[j] = Σ_i 係数[i,j] × 入力[i]
```

相関行列Aとターゲット行列Bを用いて:
```
A[i,k] = correlation(入力[i], 入力[k])
B[i,j] = correlation(入力[i], 出力[j])
```

線形システム `A × X = B` を解いて係数行列Xを取得。

#### 実装上の工夫
1. **数値安定性**: `np.linalg.solve()` で安定した求解
2. **正規化**: 係数の総和を1に調整（確率的解釈）
3. **ベクトル化**: 効率的な行列演算

## TraditionalEMA クラス - 従来手法との対比

```python
class TraditionalEMA:
    @torch.no_grad()
    def __init__(self, net, halflife_Mimg=float('inf'), rampup_ratio=0.09):
        self.net = net
        self.halflife_Mimg = halflife_Mimg  # 半減期（メガサンプル）
        self.rampup_ratio = rampup_ratio    # ランプアップ比率
        self.ema = copy.deepcopy(net)

    @torch.no_grad()
    def update(self, cur_nimg, batch_size):
        halflife_Mimg = self.halflife_Mimg
        
        # ランプアップ処理
        if self.rampup_ratio is not None:
            halflife_Mimg = min(halflife_Mimg, cur_nimg / 1e6 * self.rampup_ratio)
        
        # 従来の指数的減衰
        beta = 0.5 ** (batch_size / max(halflife_Mimg * 1e6, 1e-8))
        
        for p_net, p_ema in zip(self.net.parameters(), self.ema.parameters()):
            p_ema.lerp_(p_net, 1 - beta)
```

**従来手法の特徴**:
- **固定減衰**: 半減期ベースの単純な指数減衰
- **ランプアップ**: 初期段階での学習率調整
- **単一EMA**: 一つのEMAのみを追跡

## 技術的革新点と実用的意義

### 1. 数学的厳密性

**解析的計算**:
- 数値積分の回避による高精度計算
- 解析的相関関数による効率的処理
- 数学的に保証された収束性

**理論的基盤**:
- 冪関数の確率論的解釈
- 応答関数の直交性利用
- 線形代数による最適解

### 2. 計算効率性

**訓練時オーバーヘッド**:
```python
# 従来：N個の異なるEMA設定で N回訓練
for setting in ema_settings:
    train_model_with_ema(setting)  # 各設定で全訓練

# EDM2：1回の訓練で任意設定に対応
train_model_with_power_ema()
for setting in ema_settings:
    reconstruct_ema(setting)  # 高速再構築
```

**メモリ効率**:
- 必要最小限のEMA追跡
- オンデマンドの再構築
- 中間データの不要な保存回避

### 3. 実験効率の革命

**研究開発加速**:
```python
# 一度の訓練後、異なるEMA設定を瞬時に比較
settings = [0.01, 0.05, 0.10, 0.15, 0.20]
for std in settings:
    model = reconstruct_phema(snapshots, std=std)
    score = evaluate_model(model)
    print(f'std={std}: score={score}')
```

**ハイパーパラメータ最適化**:
- 訓練コストを固定してEMA探索
- グリッドサーチの実現可能性
- A/Bテストの効率化

### 4. 理論と実装の統合

**数学的保証**:
- 理論的に導出された最適係数
- 数値安定性の数学的担保
- アルゴリズムの収束保証

**実装品質**:
- 浮動小数点精度の適切な管理
- エラーハンドリングとバリデーション
- 状態の永続化とロード機能

## 使用例とベストプラクティス

### 基本的な使用パターン
```python
# 訓練時の設定
ema = PowerFunctionEMA(net, stds=[0.050, 0.100, 0.150])

# 訓練ループ内
for batch in dataloader:
    # 通常の訓練処理
    loss.backward()
    optimizer.step()
    
    # EMA更新
    ema.update(cur_nimg=current_samples, batch_size=batch.size(0))

# 事後再構築
target_stds = [0.025, 0.075, 0.125, 0.175]
coeffs = solve_posthoc_coefficients(
    in_ofs=training_offsets, in_std=training_stds,
    out_ofs=target_offsets, out_std=target_stds
)
```

### 実用的な最適化戦略
1. **粗い探索**: 広範囲のstd値で初期評価
2. **細かい調整**: 有望な範囲での詳細探索  
3. **最終検証**: 最適設定での最終評価

## 結論

phema.pyは、拡散モデル訓練における根本的な制約を解決する革新的実装です：

1. **理論的革新**: 冪関数EMAの数学的基盤
2. **実装品質**: 数値安定で効率的なアルゴリズム
3. **実用性**: 研究開発効率の劇的改善
4. **汎用性**: 拡散モデル以外への適用可能性

これにより、研究者は訓練コストを大幅に削減しながら、より徹底的なハイパーパラメータ探索が可能になります。