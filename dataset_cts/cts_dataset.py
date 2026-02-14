try:
    from . import cts_wo_astropy
except Exception:
    # Allow importing as a top-level module (e.g., `import cts_dataset` in notebooks)
    import cts_wo_astropy  # type: ignore
import numpy as np
from dataclasses import dataclass
import tqdm
from pathlib import Path
import pandas as pd
import yaml 
import torch
import sys as _sys

freq_list0 = np.array(
    [ 500, 900, 1300, 1500, 1700, 1800, 1900, 2000, 2100, 2200, 2300, 2400, 2500, 2600, 2700, 2800, 2825, 2875, 2925, 2975,
      3025, 3075, 3125, 3175, 3200, 3300, 3400, 3500, 3600, 3700, 3800, 3900, 4000, 4100, 4200, 4300, 4500, 4700, 5100, 5500,]
)

dir_path = Path(__file__).parent
freq_list1 = freq_list0 / 1000 - 3
# freq_listの解像度を二倍(freq_listは等間隔ではないので、その中間地を挿入する)
freq_list2 = np.unique(np.concatenate([freq_list1, (freq_list1[:-1] + freq_list1[1:]) / 2]))

freq_list2_l = np.zeros_like(freq_list2)
freq_list2_u = np.zeros_like(freq_list2)
freq_list2_l[0] = freq_list2[0] - (freq_list2[1] - freq_list2[0]) / 2
freq_list2_u[-1] = freq_list2[-1] + (freq_list2[-1] - freq_list2[-2]) / 2
freq_list2_l[1:] = (freq_list2[:-1] + freq_list2[1:]) / 2
freq_list2_u[:-1] = (freq_list2[:-1] + freq_list2[1:]) / 2

with open(dir_path / "default_setting_wo_astropy.yaml", "r") as f:
    cts_default_setting = yaml.safe_load(f)

# Ensure old pickles referring to top-level module name 'cts_dataset' can be imported.
_sys.modules.setdefault('cts_dataset', _sys.modules.get(__name__))

def truncated_log_normal_sampling(median, sigma, max=None, min=None, size=1):
    """
    Truncated log-normal distribution sampling
    """
    if max is None:
        max = np.inf
    if min is None:
        min = 0

    samples = []
    log_mu  =  np.log(median) 
    log_var = np.log(0.5 + 0.5* np.sqrt(1 + 4 * sigma**2/median**2))  # log variance from median and sigma
    while len(samples) < size:
        x = np.random.lognormal(log_mu, np.sqrt(log_var))
        if min < x < max:
            samples.append(x)
    return np.array(samples)


@dataclass
class SpectrumParameter:
    method: str
    param: dict

    def __post_init__(self):
        if self.method in ["normal", "Normal"]:
            self.method = "Normal"
            self.param = {
                "mean": self.param.get("mean", 0),
                "std": self.param.get("std", 1),
            }
        elif self.method in ["LogNormal", "lognormal"]:
            self.method = "LogNormal"
            self.param = {
                "median": self.param.get("median", 1),
                "sigma": self.param.get("sigma", 1),
                "min": self.param.get("min", None),
                "max": self.param.get("max", None),
            }

        elif self.method in ["uniform", "Uniform"]:
            self.method = "Uniform"
            self.param = {
                "min": self.param.get("min", 0),
                "max": self.param.get("max", 1),
            }
        elif self.method in ["loguniform", "LogUniform"]:
            self.method = "LogUniform"
            self.param = {
                "min": np.log(self.param.get("min", 1e-3)),
                "max": np.log(self.param.get("max", 1e3)),
            }
        else:
            raise ValueError(f"Unknown method: {self.method}")

    def __call__(self, size=1):
        if self.method == "Normal":
            return np.random.normal(self.param["mean"], self.param["std"], size)
        elif self.method == "LogNormal":
            return truncated_log_normal_sampling(median=self.param["median"],
                                                 sigma=self.param["sigma"],
                                                 min=self.param["min"],
                                                 max=self.param["max"],
                                                 size=size
                                                 )
        elif self.method == "Uniform":
            return np.random.uniform(self.param["min"], self.param["max"], size)
        elif self.method == "LogUniform":
            return np.exp(np.random.uniform(self.param["min"], self.param["max"], size))
        else:
            raise ValueError(f"Unknown method: {self.method}")



class CTSdataset:
    def __init__(self, ne_param: SpectrumParameter,
                 Te_param: SpectrumParameter,
                 Ti_param: SpectrumParameter,
                 C6_ratio_param: SpectrumParameter,
                 cts_setting: dict = cts_default_setting.copy()
                 ):
        self.ne_param = ne_param
        self.Te_param = Te_param
        self.Ti_param = Ti_param
        self.C6_ratio_param = C6_ratio_param
        self.cts_setting = cts_setting

    def create_data(self,freqs:np.ndarray = freq_list1, sample_size = 1000,
                    save_path:Path = None, tqdm_enabled:bool = True):
        self.freqs = freqs
        data = np.empty((sample_size, len(freqs)), dtype=np.float32)
        params = np.empty((sample_size, 4), dtype=np.float32)
        save_path = Path(save_path) if save_path else None
        setting = self.cts_setting
        
        for i in tqdm.tqdm(range(sample_size), disable=not tqdm_enabled):
            ne = self.ne_param()
            Te = self.Te_param()
            Ti = self.Ti_param()
            C6_ratio = self.C6_ratio_param()
                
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
            spec = main.get_spectrum(omega=2 * np.pi * freqs * 1e9)

            params[i,0] = ne
            params[i,1] = Te
            params[i,2] = Ti
            params[i,3] = C6_ratio
            data[i, :] = spec

        self.data = data
        self.params = params
        if save_path:
            self.save_model(save_path)
        return data
    
    def create_data_w_random_freq(self, freq_center = freq_list2, 
                                  sample_size=1000, save_path: Path = None, tqdm_enabled: bool = True):
        """
        Create data with random frequencies.
        """
        self.freq_center = freq_center

        freq_l = np.zeros_like(freq_center)
        freq_u = np.zeros_like(freq_center)
        freq_l[0] = freq_center[0] - (freq_center[1] - freq_center[0]) / 2
        freq_u[-1] = freq_center[-1] + (freq_center[-1] - freq_center[-2]) / 2
        freq_l[1:] = (freq_center[:-1] + freq_center[1:]) / 2
        freq_u[:-1] = (freq_center[:-1] + freq_center[1:]) / 2

        self.freqs_data = np.empty((sample_size, len(freq_center)), dtype=np.float32)
        data = np.empty((sample_size, 4 + len(self.freq_center)), dtype=np.float32)
        save_path = Path(save_path) if save_path else None
        setting = self.cts_setting
        
        for i in tqdm.tqdm(range(sample_size), disable=not tqdm_enabled):

            freqs = np.random.uniform(freq_l, freq_u)
            ne = self.ne_param()
            Te = self.Te_param()
            Ti = self.Ti_param()
            C6_ratio = self.C6_ratio_param()
                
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
            spec = main.get_spectrum(omega=2 * np.pi * freqs * 1e9)
            data[i, 0] = ne
            data[i, 1] = Te
            data[i, 2] = Ti
            data[i, 3] = C6_ratio
            data[i, 4:] = spec

            self.freqs_data[i] = freqs
        self.data = data
        if save_path:
            self.save_model(save_path)
        return data

    
    def save_model(self, save_path: Path):
        """
        Save the dataset to a CSV file.
        """
        if not isinstance(save_path, Path):
            save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        if not save_path.suffix:
            save_path = save_path.with_suffix('.pkl')
        print(f"Saving dataset to {save_path}")
        if not save_path.exists():
            save_path.touch()

        pd.to_pickle(self, save_path)

    @classmethod
    def load_model(cls, load_path: Path):
        """
        Load the dataset from a CSV file.
        """
        print(f"Loading dataset from {load_path}")
        if not isinstance(load_path, Path):
            load_path = Path(load_path)
        if not load_path.suffix:
            load_path = load_path.with_suffix('.pkl')
        if not load_path.exists():
            raise FileNotFoundError(f"File {load_path} does not exist.")
        # Load the data from the file
        return pd.read_pickle(load_path)
    
    def forward_func(self, freqs:np.ndarray = freq_list1, ne:float=1.0, Te:float=1.0, Ti:float=1.0, C6_ratio:float=0.5):
        setting = self.cts_setting.copy()
        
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
        print(setting)
        main = cts_wo_astropy.Spectrum.from_dict(setting)
        spec = main.get_spectrum(omega=2 * np.pi * freqs * 1e9)
        return spec

    def Sampling(self,freqs:np.ndarray = freq_list1, sample_size = 1000):
        data = np.empty((sample_size, 4+len(freqs)), dtype=np.float32)
        setting = self.cts_setting

        for i in range(sample_size):
            ne = self.ne_param()
            Te = self.Te_param()
            Ti = self.Ti_param()
            C6_ratio = self.C6_ratio_param()
                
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
            spec = main.get_spectrum(omega=2 * np.pi * freqs * 1e9)
            data[i, 0] = ne
            data[i, 1] = Te
            data[i, 2] = Ti
            data[i, 3] = C6_ratio
            data[i, 4:] = spec

        return data
    
    
