## 1D 拡散モデル学習ガイド（CTS スペクトル）

このドキュメントは、本リポジトリに追加した 1D EDM2 学習パイプラインを用いて、CTS（Collective Thomson Scattering）スペクトルの拡散モデル学習を行うための日本語ガイドです。

### 概要
- 対象データ: `dataset_cts/cts_dataset100k.pkl` などの CTS 用 Pickle データセット
- 入力形状: `[N, C=1, L]`（1D シーケンス、例: L=256）
- ネットワーク: `training_1d/networks_edm2_1d.py` の EDM2 1D U-Net（Precond）
- 学習ループ: `training_1d/training_loop_1d.py`（EMA/LR/チェックポイント等は 2D 版のエッセンスを踏襲）
- 実行 CLI: `train_edm2_1d.py`

### 前提条件
- Python 3.9+
- 依存ライブラリ（最低限）:
  - `pip install click Pillow psutil requests scipy tqdm diffusers==0.26.3 accelerate==0.27.2`
  - PyTorch 2.1+（CUDA は環境に合わせてインストール）
  - CTS の Pickle 読み込みに `pandas` が必要: `pip install pandas`
- 参考: `README.md` や Dockerfile を参照して環境を構築できます。

### データセット
- 例: `dataset_cts/create_dataset.ipynb` を用いて `cts_dataset100k.pkl` を作成
- 構造（`dataset_cts/cts_dataset.py` の `CTSdataset` インスタンス）:
  - `freqs`: `(L,)` GHz スケール（例: `np.linspace(-3,3,256)`）
  - `data`: `(N, L)` float32 スペクトル
  - `params`: `(N, 4)` float32（`[ne, Te, Ti, C6_ratio]`）
- 1D データセットローダ: `training_1d/dataset_1d.py` の `CtsPklDataset`
  - 返り値は `(x, y)` で、`x: (1, L)`、`y: (4,)`（`use_labels=True` の場合）
  - 正規化: 既定はデータ全体の Z スコア（`zscore_global`）。`zscore_per_sample` も選択可。

### 学習の実行
#### 無条件（スペクトルのみ）
```
python train_edm2_1d.py \
  --outdir=training-runs/cts-1d-exp \
  --data=dataset_cts/cts_dataset100k.pkl \
  --preset=edm2-1d-l256-s
```

#### パラメータ注入（スペクトル + θ 同時学習）
```
python train_edm2_1d.py \
  --outdir=training-runs/cts-1d-theta \
  --data=dataset_cts/cts_dataset100k.pkl \
  --preset=edm2-1d-l256-s \
  --theta \
  --theta-weight=1.0
```
- `--theta` を付けると `params`（`[ne, Te, Ti, C6_ratio]`）をネットに渡し、スペクトルと同時にパラメータも回帰します。
- `--theta-weight`: θ の MSE 項の重み（既定 1.0）。

#### マルチ GPU
```
torchrun --standalone --nproc_per_node=8 train_edm2_1d.py \
  --outdir=training-runs/cts-1d-exp \
  --data=dataset_cts/cts_dataset100k.pkl \
  --preset=edm2-1d-l256-s \
  --batch-gpu=64
```

### 主なオプション（抜粋）
- `--preset`: `edm2-1d-l256-(xs|s|m)` から選択（`channels`, `lr`, `dropout`, 学習時間の目安を設定）
- `--duration`, `--batch`, `--channels`, `--dropout`, `--P_mean`, `--P_std`, `--lr`, `--decay`
- `--batch-gpu`, `--fp16`, `--ls`, `--bench`, `--status`, `--snapshot`, `--checkpoint`, `--seed`
- `--theta`, `--theta-weight`

### 何が行われるか（学習ループの要点）
- 2D 版の `training/training_loop.py` と同じ流れを 1D に適合:
  - データセット読み込み → 参照サンプルで `seq_length` を自動推定
  - エンコーダ（1D は恒等）で潜在化
  - `Precond` ネット構築（1D U-Net、EDM2 前処理）
  - 損失: EDM2（不確実性を含む）＋（任意）θ MSE 項
  - 勾配蓄積 + DDP 同期の最終ラウンドのみ同期
  - LR スケジュール（平方根減衰＋ウォームアップ）
  - EMA（PowerFunctionEMA）更新
  - スナップショット（`.pkl`）/チェックポイント（`.pt`）保存、`stats.jsonl` ロギング

### ログ・スナップショット・再開
- 統計: `outdir/stats.jsonl` に tick ごとに追記
- スナップショット: `outdir/network-snapshot-XXXXXXX*.pkl`
  - `encoder`, `dataset_kwargs`, `loss_fn`, `ema` ネット（FP16, eval, CPU）を同梱
- チェックポイント: `outdir/training-state-XXXXXXX.pt`
- 再開: 同じコマンドで再実行すると最新チェックポイントから再開

### トラブルシューティング
- `pandas` ImportError: `pip install pandas`
- CUDA メモリ不足: `--batch-gpu` を減らす、`--dropout` を上げる、`--channels` を下げる
- データ形状の不一致: `cts_dataset.py` の `freqs` と `create_dataset.ipynb` の `np.linspace` を確認
- 学習が不安定: `--P_mean/-std`, `--lr/-decay`, `--theta-weight` の調整を検討

### 参考ファイル
- CLI: `train_edm2_1d.py`
- 学習ループ: `training_1d/training_loop_1d.py`
- ネットワーク: `training_1d/networks_edm2_1d.py`
- データセット: `training_1d/dataset_1d.py`
- EMA: `training/phema.py`
- 2D 学習ループ（参考）: `training/training_loop.py`

---

必要に応じて、推論用スクリプト（学習済みモデルから 1D スペクトル生成/θ 推定）や、評価ユーティリティの追加も可能です。

