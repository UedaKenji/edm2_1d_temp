from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import os
import sys
from astropy import units as u
from astropy import constants as const
import yaml
import cts
import json
from pathlib import Path
import cts_wo_astropy

freq_list0 = np.array(
    [
        500,
        900,
        1300,
        1500,
        1700,
        1800,
        1900,
        2000,
        2100,
        2200,
        2300,
        2400,
        2500,
        2600,
        2700,
        2800,
        2825,
        2875,
        2925,
        2975,
        3025,
        3075,
        3125,
        3175,
        3200,
        3300,
        3400,
        3500,
        3600,
        3700,
        3800,
        3900,
        4000,
        4100,
        4200,
        4300,
        4500,
        4700,
        5100,
        5500,
    ]
)

dir_path = Path(__file__).parent
freq_list0 = freq_list0 / 1000 - 3
# freq_listの解像度を二倍(freq_listは等間隔ではないので、その中間地を挿入する)
freq_list2 = np.unique(np.concatenate([freq_list0, (freq_list0[:-1] + freq_list0[1:]) / 2]))


with open(dir_path / "Dataset/default_setting.yaml", "r") as f:
    default_setting = yaml.safe_load(f)

with open(dir_path / "Dataset/default_setting_wo_astropy.yaml", "r") as f:
    default_setting_wo_astropy = yaml.safe_load(f)

def spectrum_param_wo_astropy(
    freq: np.ndarray = freq_list0,
    ne: float = 1,
    Te: float = 1,
    Ti: float = 1,
    C6_ratio: float = 0,
    setting: dict = default_setting_wo_astropy.copy()
): 
    """
    freq: Frequency in GHz
    ne: Electron density in 10^20m^-3
    Te: Electron temperature in keV
    Ti: Ion temperature in keV
    C6_ratio: Population ratio of C6 ions from 0 to 1
    """

    electron_dict = {}

    try:
        electron_dict = setting["electron"]
    except KeyError:
        electron_dict = setting["bulk_electron"]

    electron_dict["density"] = ne * 1e20  # Convert to m^-3
    electron_dict["temperature"] = Te * 1e3  # Convert to eV
    setting["bulk_ions"][0]["temperature"] = Ti * 1e3
    setting["bulk_ions"][1]["temperature"] = Ti * 1e3
    setting["bulk_ions"][1]["population_ratio"] = C6_ratio
    main = cts_wo_astropy.Spectrum.from_dict(setting)
    #main.config.print()
    #main.bulk_electron.print()
    #main.bulk_ions[0].print()
    #main.bulk_ions[1].print()

    spec = main.get_spectrum(omega=2 * np.pi * freq * 1e9)

    return spec
    


def spectrum_param(
    freq: np.ndarray = freq_list0,
    ne: float = 1,
    Te: float = 1,
    Ti: float = 1,
    C6_ratio: float = 0,
    setting: dict = default_setting.copy()
):
    """
    freq: Frequency in GHz
    ne: Electron density in 10^20m^-3
    Te: Electron temperature in keV
    Ti: Ion temperature in keV
    C6_ratio: Population ratio of C6 ions from 0 to 1
    """

    electron_dict = {}

    try:
        electron_dict = setting["electron"]
    except KeyError:
        electron_dict = setting["bulk_electron"]

    electron_dict["density"] = {"value": ne * 1e20, "unit": "m-3"}
    electron_dict["temperature"] = {"value": Te, "unit": "keV"}

    setting["bulk_ions"][0]["temperature"] = {"value": Ti, "unit": "keV"}
    setting["bulk_ions"][1]["temperature"] = {"value": Ti, "unit": "keV"}
    setting["bulk_ions"][1]["population_ratio"] = C6_ratio
    main = cts.Spectrum.from_dict(setting)
    #main.config.print()
    #main.bulk_electron.print()
    #main.bulk_ions[0].print()
    #main.bulk_ions[1].print()

    spec = main.get_spectrum(omega=2 * np.pi * freq * 1e9)

    return spec


def load_metadata(filepath, key):
    """ファイルから指定されたメタデータを読み込む"""
    with open(filepath, "r") as f:
        for line in f:
            if line.startswith(f"# meta:{key}="):
                json_str = line.strip().split("=", 1)[1]
                return json.loads(json_str)
    raise ValueError(f"Metadata key '{key}' not found in {filepath}")


def check_metadata(filepath, current_metadata):
    """既存ファイルとメタデータが一致するかチェック"""
    for key, val in current_metadata.items():
        existing = load_metadata(filepath, key)
        if existing != val:
            raise ValueError(f"Metadata mismatch for '{key}': {existing} != {val}")


def write_metadata_and_header(filepath, metadata_dict, columns):
    """メタデータとカラムを含むヘッダーを書き込む"""
    with open(filepath, "w") as f:
        for key, val in metadata_dict.items():
            f.write(f"# meta:{key}={json.dumps(val)}\n")
        f.write(",".join(columns) + "\n")


def append_data(filepath, data_rows):
    """データをCSVに追記"""
    df = pd.DataFrame(data_rows)
    df.to_csv(filepath, mode="a", header=False, index=False)


# csvファイル


if __name__ == "__main__":

    # 拡散モデルの学習用にランダムなパラメータに対するスペクトルの計算結果をCSVファイルに保存する.
    # メタデータには、共通のdefault_setting['probe]パラメータと、ランダムなパラメータの分布情報(一様分布や正規分布など)を記載する.
    # メタデータはcsvファイルのヘッダーとして保存する.
    # すでにcsvファイルが存在する場合は、メタデータが一致しているか確認し、一致しない場合はエラーを出力する.一致していれば、下の列に追加する.
    # freq は、GHz単位で、各値を列として保存する.
    # n回計算ごとに、スペクトルの値を行として保存する.

    file_path = dir_path / "Dataset/cts_training2.csv"

    freq_list = freq_list2.copy()

    ne_min, ne_max = 0.01, 2  # Electron density range in 10^20 m^-3
    Te_min, Te_max = 0.1, 10  # Electron temperature range in keV
    Ti_min, Ti_max = 0.1, 10  # Ion temperature range in keV
    C6_ratio_min, C6_ratio_max = 0.001, 0.1
    # メタデータの設定
    metadata0 = {
        "common": default_setting["probe"],
        "sampling": {
            "ne": {"dist": "LogUniform", "min": ne_min, "max": ne_max, "unit": "10^20 m^-3"},
            "Te": {"dist": "LogUniform", "min": Te_min, "max": Te_max, "unit": "keV"},
            "Ti": {"dist": "LogUniform", "min": Ti_min, "max": Ti_max, "unit": "keV"},
            "C6_ratio": {"dist": "LogUniform", "min": C6_ratio_min, "max": C6_ratio_max, "unit": ""},
        },
    }

    metadata1 = {
        "common": default_setting["probe"],
        "sampling": {
            "ne": {"dist": "LogUniform", "min": ne_min, "max": ne_max, "unit": "10^20 m^-3"},
            "Te": {"dist": "LogUniform", "min": Te_min, "max": Te_max, "unit": "keV"},
            "Ti": {"dist": "LogUniform", "min": Ti_min, "max": Ti_max, "unit": "keV"},
            "C6_ratio": {"dist": "LogUniform","min": C6_ratio_min,"max": C6_ratio_max, "unit": "" },
            "freq_list": {"values": np.round(freq_list, 5).tolist(), "unit": "GHz"}
        },
    }
    columns = ["ne", "Te", "Ti", "C6_ratio"] + [
        f"freq_{round(f,3)}(GHz)" for f in freq_list
    ]

    metadata = metadata1.copy()

    if not file_path.exists():
        # ファイルが存在しない場合は新規作成
        write_metadata_and_header(file_path, metadata, columns)
    else:
        check_metadata(file_path, metadata)

    # データの逐次追加 合計回数n_calc, バッチ数n_batch
    n_calc = 100000  # 計算回数
    n_batch = 100  # バッチ数
    for _ in range(n_calc // n_batch):
        rows = []
        for _ in range(n_batch):
            # ランダムなパラメータを生成

            if metadata["sampling"]["ne"]["dist"] == "LogUniform":
                ne = np.exp(np.random.uniform(np.log(ne_min), np.log(ne_max)))
            else:
                ne = np.random.uniform(ne_min, ne_max)
            if metadata["sampling"]["Te"]["dist"] == "LogUniform":
                Te = np.exp(np.random.uniform(np.log(Te_min), np.log(Te_max)))
            else:
                Te = np.random.uniform(Te_min, Te_max)
            if metadata["sampling"]["Ti"]["dist"] == "LogUniform":
                Ti = np.exp(np.random.uniform(np.log(Ti_min), np.log(Ti_max)))
            else:
                Ti = np.random.uniform(Ti_min, Ti_max)
            if metadata["sampling"]["C6_ratio"]["dist"] == "LogUniform":
                C6_ratio = np.exp(np.random.uniform(np.log(C6_ratio_min), np.log(C6_ratio_max)))
            else:
                C6_ratio = np.random.uniform(C6_ratio_min, C6_ratio_max)
            # スペクトルを計算
            spec = spectrum_param(ne=ne, Te=Te, Ti=Ti, C6_ratio=C6_ratio, freq=freq_list)
            # 行データを作成
            row = {columns[0]: ne, columns[1]: Te, columns[2]: Ti, columns[3]: C6_ratio}
            for i, f in enumerate(freq_list):
                row[columns[4 + i]] = spec[i].value
            # 行をリストに追加
            rows.append(row)
        append_data(file_path, rows)
    print(f"Data appended to {file_path} successfully.")
    print(f"Metadata: {json.dumps(metadata, indent=2)}")
    print(f"Columns: {columns}")
    print(f"Total rows appended: {n_calc}")
    print("Process completed successfully.")
