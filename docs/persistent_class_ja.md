# torch_utils.persistence.persistent_class の使い方

このドキュメントは、`torch_utils/persistence.py` の `persistent_class` デコレータの目的と使い方を日本語で簡潔にまとめたものです。

## 概要
- クラス定義の「ソースコード」をオブジェクト状態と一緒に pickle に保存し、元のコードが無くなったり変更されても復元できるようにするためのデコレータ。
- 任意のクラスで利用可能（`torch.nn.Module` 以外でも可）。
- 生成時のコンストラクタ引数を `init_args` / `init_kwargs` に保存し、pickle にも含める（後述）。

## できること・制限
- 「装飾したクラスを含むモジュール全体のソース」を pickle に埋め込む。外部から `import` しているモジュールのソースは埋め込まれない。
- 復元時は埋め込まれたモジュールソースを `exec` して、そのモジュール内のクラスで再構築する。
- 同じモジュール内で依存するクラスがある場合は、それらも `@persistent_class` を付ける必要がある（未装飾だと復元時に参照できない）。

## 基本の使い方
```python
from torch_utils import persistence
import torch

@persistence.persistent_class
class MyLayer(torch.nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(out_ch, in_ch))

@persistence.persistent_class
class MyNet(torch.nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.l = MyLayer(in_ch, out_ch)
```

- これで `MyNet`/`MyLayer` のインスタンスを pickle すると、モジュールのソースも一緒に保存される。

## JIT 的（動的）適用
```python
cls = MyLayer
if need_persist:
    cls = persistence.persistent_class(cls)
layer = cls(16, 32)
```
- 実行時に必要に応じてデコレータ化することも可能。

## 保存 / 読み込み（pickle）
```python
import pickle

# 保存
net = MyNet(16, 32)
with open('model.pkl', 'wb') as f:
    pickle.dump(net, f)

# 読み込み（復元）
with open('model.pkl', 'rb') as f:
    net2 = pickle.load(f)
```
- 復元環境には、少なくとも `torch_utils.persistence` と、モジュールが `import` している外部依存が必要（それらのソースは埋め込まれないため）。

## 旧→新クラスへのアップグレード
古い pickle を読み込み、`init_args`/`init_kwargs` で最新クラスを再構築し、パラメータ/バッファをコピーする典型パターン。
```python
import pickle
from torch_utils import misc

with open('old.pkl', 'rb') as f:
    old_net = pickle.load(f)

new_net = MyNet(*old_net.init_args, **old_net.init_kwargs)
misc.copy_params_and_buffers(old_net, new_net, require_all=True)
```

## init_args / init_kwargs の記録
- 既定で、コンストラクタ引数はディープコピーされ `obj.init_args` / `obj.init_kwargs` に保存される（pickle にも含まれる）。
- インスタンス単位で無効化したい場合は、コンストラクタ内で `self._record_init_args = False` を設定する。

## import_hook での互換パッチ
復元時に埋め込みソースをパッチしたい場合はフックを登録できる。
```python
from torch_utils import persistence

@persistence.import_hook
def patch_on_load(meta):
    # meta: {type, version, module_src, class_name, state}
    if meta.class_name == 'MyNet':
        meta.module_src = meta.module_src.replace('old_api(', 'new_api(')
    return meta
```

## 注意点
- 装飾したクラスを含む「モジュール全体」が保存対象。モジュールのトップレベルで重い処理や副作用の強いコードは避ける。
- ノートブック等の強くインタラクティブな定義は `inspect.getsource` が失敗することがあるため、原則スクリプト/モジュールとして定義するのが安全。
- 外部依存の API 変更で復元に失敗する場合は、`import_hook` で `meta.module_src` を書き換える。

## このリポジトリでの主な適用例
- 2D モデル関連: `training/networks_edm2.py` の各クラス（例: `MPFourier`, `MPConv`, `Block` など）。
- 1D モデル関連: `training_1d/networks_edm2_1d.py` の各クラス（例: `MPFourier`, `MPConv` など）。
- 学習ループのロス: `training_1d/training_loop_1d.py:EDM2Loss`（`torch.nn.Module` でなくても可）。

## 参考
- 実装本体: `torch_utils/persistence.py`
- 便利関数: `torch_utils/misc.py` の `copy_params_and_buffers`

