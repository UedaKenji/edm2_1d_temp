# training_loop.py 詳細解説 - EDM2 訓練システムの中枢

## 概要

`training_loop.py`は、EDM2の訓練プロセス全体を統合管理する中核システムです。不確実性ベースの損失関数、学習率スケジューリング、分散訓練、統計収集、チェックポイント管理を統合し、大規模な拡散モデル訓練を効率的に実行します。

## EDM2Loss クラス - 不確実性ベース損失関数

### 理論的背景：Equations 14, 15, 16, 21

```python
@persistence.persistent_class
class EDM2Loss:
    def __init__(self, P_mean=-0.4, P_std=1.0, sigma_data=0.5):
        self.P_mean = P_mean      # ノイズレベル分布の平均（対数空間）
        self.P_std = P_std        # ノイズレベル分布の標準偏差
        self.sigma_data = sigma_data  # 訓練データの期待標準偏差
```

### 損失計算の詳細メカニズム

```python
def __call__(self, net, images, labels=None):
    # 1. ランダムノイズレベル生成
    rnd_normal = torch.randn([images.shape[0], 1, 1, 1], device=images.device)
    sigma = (rnd_normal * self.P_std + self.P_mean).exp()  # 対数正規分布
    
    # 2. 重み係数計算（Equation 15）
    weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2
    
    # 3. ノイズ付与
    noise = torch.randn_like(images) * sigma
    
    # 4. モデル推論（不確実性も取得）
    denoised, logvar = net(images + noise, sigma, labels, return_logvar=True)
    
    # 5. 不確実性重み付き損失（Equations 16, 21）
    loss = (weight / logvar.exp()) * ((denoised - images) ** 2) + logvar
    return loss
```

### 数学的意義の詳細解析

#### ノイズレベル分布
```python
sigma = (rnd_normal * self.P_std + self.P_mean).exp()
# P_mean=-0.4, P_std=1.0 の場合:
# log(sigma) ~ N(-0.4, 1.0²)
# sigma の分布は対数正規分布となり、0.1～10程度の範囲をカバー
```

#### 重み係数の理論的根拠
```python
weight = (sigma² + sigma_data²) / (sigma × sigma_data)²
# = 1/sigma_data² × (sigma²/sigma_data² + 1) / (sigma/sigma_data)²
# = (SNR + 1) / SNR² （SNR = sigma_data²/sigma²）
```
**解釈**: 
- 低ノイズ（高SNR）: 大きな重み → 詳細構造の学習を重視
- 高ノイズ（低SNR）: 小さな重み → 大局的構造の学習に集中

#### 不確実性による適応的重み付け
```python
loss = (weight / logvar.exp()) * mse_loss + logvar
#    = weight × exp(-logvar) × mse + logvar
#    = weight × (1/variance) × mse + log(variance)
```
**効果**:
- **高確信時** (`logvar`小): MSE項が大きく寄与
- **不確実時** (`logvar`大): 正則化項が支配的

## 学習率スケジューリング

```python
def learning_rate_schedule(cur_nimg, batch_size, ref_lr=100e-4, ref_batches=70e3, rampup_Mimg=10):
    lr = ref_lr
    
    # 1. 逆平方根減衰
    if ref_batches > 0:
        lr /= np.sqrt(max(cur_nimg / (ref_batches * batch_size), 1))
    
    # 2. ランプアップ
    if rampup_Mimg > 0:
        lr *= min(cur_nimg / (rampup_Mimg * 1e6), 1)
    
    return lr
```

### スケジュール設計の戦略的意図

#### 逆平方根減衰
```python
lr_decay = 1 / √(samples / reference_samples)
# samples が reference_samples の4倍になると、学習率は1/2に減衰
```
**利点**:
- **収束保証**: 無限級数が収束する条件を満たす
- **適応的**: 訓練進行に応じて自然に減衰
- **理論的根拠**: SGDの収束理論に基づく

#### ランプアップ機構
```python
rampup_factor = min(current_samples / (10M), 1)
# 最初の10Mサンプルで線形増加
```
**目的**:
- **初期不安定性回避**: 大きな初期学習率による発散防止
- **EMA安定化**: PowerFunctionEMAの初期化期間確保
- **バッチノーム統計**: 統計量の安定化期間

## training_loop 関数 - メインの訓練制御

### 初期化フェーズ

```python
def training_loop(
    dataset_kwargs=dict(class_name='training.dataset.ImageFolderDataset', path=None),
    encoder_kwargs=dict(class_name='training.encoders.StabilityVAEEncoder'),
    network_kwargs=dict(class_name='training.networks_edm2.Precond'),
    loss_kwargs=dict(class_name='training.training_loop.EDM2Loss'),
    ema_kwargs=dict(class_name='training.phema.PowerFunctionEMA'),
    # ... その他の設定
):
```

#### 動的オブジェクト構築
```python
# データセット構築
dataset_obj = dnnlib.util.construct_class_by_name(**dataset_kwargs)
ref_image, ref_label = dataset_obj[0]

# エンコーダ初期化
encoder = dnnlib.util.construct_class_by_name(**encoder_kwargs)
ref_image = encoder.encode_latents(torch.as_tensor(ref_image).to(device).unsqueeze(0))

# ネットワーク構築（インターフェース情報を注入）
interface_kwargs = dict(
    img_resolution=ref_image.shape[-1], 
    img_channels=ref_image.shape[1], 
    label_dim=ref_label.shape[-1]
)
net = dnnlib.util.construct_class_by_name(**network_kwargs, **interface_kwargs)
```

### バッチサイズ管理とGradient Accumulation

```python
# バッチサイズ検証
batch_gpu_total = batch_size // dist.get_world_size()
if batch_gpu is None or batch_gpu > batch_gpu_total:
    batch_gpu = batch_gpu_total
num_accumulation_rounds = batch_gpu_total // batch_gpu

assert batch_size == batch_gpu * num_accumulation_rounds * dist.get_world_size()
```

**設計思想**:
- **メモリ制約対応**: GPUメモリ不足時の小バッチ分割
- **等価性保証**: 分割前後で同じ勾配更新
- **分散一貫性**: 全プロセス間での同期確保

### 訓練状態管理

```python
# 訓練状態の初期化
state = dnnlib.EasyDict(cur_nimg=0, total_elapsed_time=0)
ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[device])
loss_fn = dnnlib.util.construct_class_by_name(**loss_kwargs)
optimizer = dnnlib.util.construct_class_by_name(params=net.parameters(), **optimizer_kwargs)
ema = dnnlib.util.construct_class_by_name(net=net, **ema_kwargs) if ema_kwargs is not None else None

# チェックポイント管理
checkpoint = dist.CheckpointIO(state=state, net=net, loss_fn=loss_fn, optimizer=optimizer, ema=ema)
checkpoint.load_latest(run_dir)
```

## メインループ - 高度な制御ロジック

### 無限データサンプラー
```python
dataset_sampler = misc.InfiniteSampler(
    dataset=dataset_obj, 
    rank=dist.get_rank(), 
    num_replicas=dist.get_world_size(), 
    seed=seed, 
    start_idx=state.cur_nimg  # レジューム時の継続性確保
)
dataset_iterator = iter(dnnlib.util.construct_class_by_name(
    dataset=dataset_obj, 
    sampler=dataset_sampler, 
    batch_size=batch_gpu, 
    **data_loader_kwargs
))
```

### 包括的ステータス報告

```python
if status_nimg is not None and (done or state.cur_nimg % status_nimg == 0):
    cur_time = time.time()
    state.total_elapsed_time += cur_time - prev_status_time
    
    # システム資源監視
    cur_process = psutil.Process(os.getpid())
    cpu_memory_usage = sum(p.memory_info().rss for p in [cur_process] + cur_process.children(recursive=True))
    
    # 詳細ステータス表示
    dist.print0(' '.join([
        'Status:',
        'kimg',         f"{training_stats.report0('Progress/kimg', state.cur_nimg / 1e3):<9.1f}",
        'time',         f"{dnnlib.util.format_time(training_stats.report0('Timing/total_sec', state.total_elapsed_time)):<12s}",
        'sec/tick',     f"{training_stats.report0('Timing/sec_per_tick', cur_time - prev_status_time):<8.2f}",
        'sec/kimg',     f"{training_stats.report0('Timing/sec_per_kimg', cumulative_training_time / max(state.cur_nimg - prev_status_nimg, 1) * 1e3):<7.3f}",
        'maintenance',  f"{training_stats.report0('Timing/maintenance_sec', cur_time - prev_status_time - cumulative_training_time):<7.2f}",
        'cpumem',       f"{training_stats.report0('Resources/cpu_mem_gb', cpu_memory_usage / 2**30):<6.2f}",
        'gpumem',       f"{training_stats.report0('Resources/peak_gpu_mem_gb', torch.cuda.max_memory_allocated(device) / 2**30):<6.2f}",
        'reserved',     f"{training_stats.report0('Resources/peak_gpu_mem_reserved_gb', torch.cuda.max_memory_reserved(device) / 2**30):<6.2f}",
    ]))
```

### 高度なスナップショット保存

```python
if snapshot_nimg is not None and state.cur_nimg % snapshot_nimg == 0:
    # EMA取得（複数あり得る）
    ema_list = ema.get() if ema is not None else optimizer.get_ema(net) if hasattr(optimizer, 'get_ema') else net
    ema_list = ema_list if isinstance(ema_list, list) else [(ema_list, '')]
    
    for ema_net, ema_suffix in ema_list:
        # 包括的なデータ保存
        data = dnnlib.EasyDict(
            encoder=encoder,                    # エンコーダ情報
            dataset_kwargs=dataset_kwargs,      # データセット設定
            loss_fn=loss_fn                     # 損失関数
        )
        
        # EMAネットワークの最適化
        data.ema = copy.deepcopy(ema_net).cpu().eval().requires_grad_(False).to(torch.float16)
        
        fname = f'network-snapshot-{state.cur_nimg//1000:07d}{ema_suffix}.pkl'
        with open(os.path.join(run_dir, fname), 'wb') as f:
            pickle.dump(data, f)
```

**保存戦略の特徴**:
- **完全な情報**: モデル＋設定＋エンコーダ＋損失関数
- **メモリ最適化**: FP16変換でファイルサイズ削減
- **推論最適化**: `.eval()` モードで保存
- **複数EMA**: PowerFunctionEMAからの複数バリアント

### Gradient Accumulation による訓練

```python
# 勾配蓄積ループ
optimizer.zero_grad(set_to_none=True)
for round_idx in range(num_accumulation_rounds):
    with misc.ddp_sync(ddp, (round_idx == num_accumulation_rounds - 1)):
        images, labels = next(dataset_iterator)
        images = encoder.encode_latents(images.to(device))
        
        # 損失計算
        loss = loss_fn(net=ddp, images=images, labels=labels.to(device))
        training_stats.report('Loss/loss', loss)
        
        # スケール済み勾配蓄積
        loss.sum().mul(loss_scaling / batch_gpu_total).backward()
```

**高度な制御メカニズム**:
- **DDP同期**: 最後のroundのみで勾配同期（効率化）
- **統計報告**: 各バッチの損失を自動収集
- **勾配スケーリング**: 蓄積に対応した適切なスケーリング

### 数値安定性とオプティマイザ更新

```python
# 学習率更新
lr = dnnlib.util.call_func_by_name(cur_nimg=state.cur_nimg, batch_size=batch_size, **lr_kwargs)
training_stats.report('Loss/learning_rate', lr)
for g in optimizer.param_groups:
    g['lr'] = lr

# 数値安定化処理
if force_finite:
    for param in net.parameters():
        if param.grad is not None:
            torch.nan_to_num(param.grad, nan=0, posinf=0, neginf=0, out=param.grad)

# オプティマイザ実行
optimizer.step()

# EMAと状態更新
state.cur_nimg += batch_size
if ema is not None:
    ema.update(cur_nimg=state.cur_nimg, batch_size=batch_size)
```

## 高度な制御機能

### 適応的な実行制御

```python
# 進行状況とサスペンション制御
dist.update_progress(state.cur_nimg // 1000, stop_at_nimg // 1000)
if state.cur_nimg == stop_at_nimg and state.cur_nimg < total_nimg:
    dist.request_suspend()  # 中間停止要求
if dist.should_stop() or dist.should_suspend():
    done = True
```

### スライス実行機能
```python
# 部分実行のサポート
if slice_nimg is not None:
    granularity = checkpoint_nimg if checkpoint_nimg is not None else snapshot_nimg if snapshot_nimg is not None else batch_size
    slice_end_nimg = (state.cur_nimg + slice_nimg) // granularity * granularity
    stop_at_nimg = min(stop_at_nimg, slice_end_nimg)
```

**実用的価値**:
- **クラスタ実行**: タイムリミット環境での実行制御
- **実験管理**: 段階的な訓練実行
- **資源管理**: 計算資源の効率的利用

## 統計収集と監視システム

### JSON Lines形式での統計保存
```python
if stats_jsonl is None:
    stats_jsonl = open(os.path.join(run_dir, 'stats.jsonl'), 'at')

fmt = {'Progress/tick': '%.0f', 'Progress/kimg': '%.3f', 'timestamp': '%.3f'}
items = [(name, value.mean) for name, value in training_stats.default_collector.as_dict().items()]
items += [('timestamp', time.time())]
items = [f'"{name}": ' + (fmt.get(name, '%g') % value if np.isfinite(value) else 'NaN') 
         for name, value in items]
stats_jsonl.write('{' + ', '.join(items) + '}\n')
stats_jsonl.flush()
```

**設計利点**:
- **ストリーミング**: リアルタイムでの統計書き込み
- **解析対応**: 機械読み取り可能な形式
- **耐障害性**: プロセス停止時でも統計保持

## 技術的革新点の統合評価

### 1. 理論と実装の統合

**数学的厳密性**:
- 不確実性理論に基づく損失設計
- 収束保証のある学習率スケジュール
- 統計的に妥当な評価指標

**実装品質**:
- 数値安定性の確保
- エラーハンドリングの徹底
- 効率的なメモリ管理

### 2. 大規模計算への最適化

**分散処理**:
- DDP による効率的な勾配同期
- チェックポイントの分散対応
- 統計収集の分散集約

**メモリ効率**:
- Gradient accumulation による柔軟なバッチサイズ
- 適切なデータ型管理
- 不要な中間テンソルの回避

### 3. 研究開発支援

**実験管理**:
- 包括的な状態保存
- 詳細な統計監視
- 再現可能な実行環境

**デバッグ支援**:
- 詳細なプロファイリング情報
- 資源使用量の可視化
- エラー状況の詳細ログ

## 結論

training_loop.pyは、最先端の拡散モデル研究を支える高品質な訓練基盤です：

1. **理論的革新**: 不確実性ベースの損失と適応的学習率
2. **実装品質**: 数値安定で効率的な大規模訓練
3. **研究支援**: 包括的な実験管理とデバッグ機能
4. **拡張性**: モジュラー設計による柔軟な拡張

この統合システムにより、研究者は複雑な訓練ダイナミクスの詳細に煩わされることなく、本質的な研究課題に集中できます。