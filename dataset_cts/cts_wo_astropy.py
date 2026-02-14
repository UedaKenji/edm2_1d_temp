import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import wofz, iv
from dataclasses import dataclass
from typing import List, Union
import json
import yaml

pi2 = np.pi * 2 
_CONST_e_ = 1.602176634e-19
_CONST_M_e_ = 9.1093837015e-31
_CONST_M_p_ = 1.67262192369e-27
_CONST_M_n_ = 1.67492749804e-27
_CONST_C_ = 299792458.0
_CONST_eps0_ = 8.8541878128e-12
_CONST_K_B_ = 1.380649e-23
_CONST_mu_0_ = 4 * np.pi * 1e-7

r_e = _CONST_e_**2 / (_CONST_M_e_ * _CONST_C_**2) / (4 * np.pi * _CONST_eps0_)
_CLASSICAL_ELECTRON_RADIUS = r_e

_2PI_ = 2 * np.pi



@dataclass
class Config:
    beam_freq: float # Hz
    antenna_angle: float # degrees
    magfield_angle: float # degrees
    magnetic_field: float # Tesla

    def __post_init__(self):
        self.ki = (self.beam_freq / _CONST_C_) * _2PI_

        self.B = self.magnetic_field

        self.k = 2 * self.ki * np.sin(np.radians(self.antenna_angle) / 2)
        self.k_para = self.k * np.cos(np.radians(self.magfield_angle))
        self.k_perp = self.k * np.sin(np.radians(self.magfield_angle))
        self.Omega_ce = (_CONST_e_ * self.B / _CONST_M_e_)

    def print(
        self,
    ):
        print(f"Beam Frequency: {self.beam_freq}")
        print(f"Antenna Angle: {self.antenna_angle}")
        print(f"Magnetic Field Angle: {self.magfield_angle}")
        print(f"Magnetic Field: {self.magnetic_field}")
        print(f"Wave Vector (k): {self.k}")
        print(f"Parallel Wave Vector (k_para): {self.k_para}")
        print(f"Perpendicular Wave Vector (k_perp): {self.k_perp}")
        print(
            f"Electron Cyclotron Frequency (Omega_ce): {self.Omega_ce/_2PI_} Hz")


@dataclass
class BulkElectron:
    """Class to hold bulk electron parameters for a plasma."""

    density: float
    temperature: float

    def __post_init__(self):
        self.omega_pe = np.sqrt(
            (self.density * _CONST_e_**2) / (_CONST_M_e_ * _CONST_eps0_)
        )

        self.v_th = np.sqrt(2 * self.Te*_CONST_e_ / _CONST_M_e_)
        self.Debye = np.sqrt(_CONST_eps0_ * self.Te*_CONST_e_ / (self.ne * _CONST_e_**2))

    def print(self):
        print(f"Electron Density: {self.ne}")
        print(f"Electron Temperature: {self.Te}")
        print(f"Electron Plasma Frequency: {(self.omega_pe/_2PI_)}")
        print(f"Electron Thermal Velocity: {self.v_th}")
        print(f"Debye Length: {self.Debye}")

    @property
    def Te(self):
        return self.temperature

    @property
    def ne(self):
        return self.density

    @property
    def alpha(self):
        return self.salpeter

    def set_config(self, config: Config):
        self.Omega_ce = config.Omega_ce
        self.k = config.k
        self.salpeter = 1 / (self.k * self.Debye) 
        self.rho = self.v_th / self.Omega_ce / np.sqrt(2)

        self.k_perp_rho_sq = (config.k_perp * self.rho) ** 2
        self.k_para_v_th = abs(config.k_para) * self.v_th

        self.exp_iv, self.max_l = _compute_exp_iv(self.k_perp_rho_sq)

    def get_He(self, omega: np.ndarray):

        min_l2 = int((2 * omega.min() - omega.mean()) / self.k_para_v_th)
        max_l2 = int((2 * omega.max() - omega.mean()) / self.k_para_v_th)

        min_l = max(-self.max_l, min_l2)
        max_l = min(self.max_l, max_l2)

        res = 0

        if self.max_l == -1:
            k_v_th = self.k * self.v_th
            x = omega / k_v_th
            return self.alpha**2 * (1 + x * plasma_dispersion(x, order=0))

        else:
            for l in range(min_l, max_l + 1):

                x = (omega - l * self.Omega_ce) / self.k_para_v_th
                res += self.exp_iv[int(abs(l))] * (
                    1 + (omega / self.k_para_v_th) * plasma_dispersion(x, order=0)
                )

            return self.alpha**2 * res

    def get_fe(self, omega: np.ndarray):
        """Calculate the f function for the given frequency."""

        if self.max_l == -1:
            k_v_th = self.k * self.v_th
            print(omega / k_v_th)

            return 1 / np.sqrt(np.pi) / k_v_th * np.exp(-((omega / k_v_th) ** 2))

        else:
            min_l2 = int((2 * omega.min() - omega.mean()) / self.k_para_v_th)
            max_l2 = int((2 * omega.max() - omega.mean()) / self.k_para_v_th)
            min_l = max(-self.max_l, min_l2)
            max_l = min(self.max_l, max_l2)
            res = 0
            for l in range(min_l, max_l + 1):
                x = (omega - l * self.Omega_ce) / self.k_para_v_th
                res += self.exp_iv[int(abs(l))] * np.exp(-(x**2))

            return 1 / self.k_para_v_th / np.sqrt(np.pi) * res


@dataclass
class BulkIon:
    """Class to hold bulk ion parameters for a plasma."""

    density: float
    temperature: float
    charge_number: int
    mass_number: float
    name: str | None = None

    def __post_init__(self):
        self.mass = self.A * _CONST_M_p_  # kg
        self.omega_pi = np.sqrt(
            (self.density * (self.Z * _CONST_e_) ** 2) / (self.mass * _CONST_eps0_)
        )
        self.v_th = np.sqrt(2 * self.Ti * _CONST_e_ / self.mass)
        self.Debye = np.sqrt(
            _CONST_eps0_ * self.Ti*_CONST_e_ / (self.ni * (self.Z * _CONST_e_) ** 2)
        )

    def set_config(self, config: Config):
        # ion cyclotron frequency
        self.Omega_ci = (self.Z * _CONST_e_ * config.B / self.mass)
        self.k = config.k
        self._alpha = 1 / (self.k * self.Debye) 
        self.rho = self.v_th / self.Omega_ci / np.sqrt(2)
        self.k_perp_rho_sq = (config.k_perp * self.rho) ** 2
        self.k_para_v_th = abs(config.k_para) * self.v_th

        self.exp_iv, self.max_l = _compute_exp_iv(self.k_perp_rho_sq)

    def print(self):
        print(f"Ion Density: {self.ni}")
        print(f"Ion Temperature: {self.Ti}")
        print(f"Ion Plasma Frequency: {(self.omega_pi/_2PI_)}")
        print(f"Ion Thermal Velocity: {self.v_th}")
        print(f"Debye Length: {self.Debye}")
        print(f"Charge Number: {self.Z}")
        print(f"Mass Number: {self.A}")

    def get_Hi(self, omega: np.ndarray):

        min_l2 = int((2 * omega.min() - omega.mean()) / self.k_para_v_th)
        max_l2 = int((2 * omega.max() - omega.mean()) / self.k_para_v_th)

        min_l = max(-self.max_l, min_l2)
        max_l = min(self.max_l, max_l2)

        if self.max_l == -1:
            k_v_th = self.k * self.v_th
            x = omega / k_v_th
            return self.alpha**2 * (1 + x * plasma_dispersion(x, order=0))
        else:
            res = 0
            for l in range(min_l, max_l + 1):

                x = (omega - l * self.Omega_ci) / self.k_para_v_th
                res += self.exp_iv[int(abs(l))] * (
                    1 + (omega / self.k_para_v_th) * plasma_dispersion(x, order=0)
                )

            return self.alpha**2 * res

    def get_fi(self, omega: np.ndarray):
        """Calculate the f function for the given frequency."""

        if self.max_l == -1:
            k_v_th = self.k * self.v_th

            return 1 / np.sqrt(np.pi) / k_v_th * np.exp(-((omega / k_v_th) ** 2))

        else:
            min_l2 = int((2 * omega.min() - omega.mean()) / self.k_para_v_th)
            max_l2 = int((2 * omega.max() - omega.mean()) / self.k_para_v_th)
            min_l = max(-self.max_l, min_l2)
            max_l = min(self.max_l, max_l2)
            res = 0
            for l in range(min_l, max_l + 1):

                x = (omega - l * self.Omega_ci) / self.k_para_v_th
                res += self.exp_iv[int(abs(l))] * np.exp(-(x**2))

            return 1 / np.sqrt(np.pi) / self.k_para_v_th * res

    @property
    def Z(self):
        return self.charge_number

    @property
    def A(self):
        return self.mass_number

    @property
    def Ti(self):
        return self.temperature

    @property
    def ni(self):
        return self.density

    @property
    def alpha(self):
        return self._alpha


class Spectrum:
    def __init__(
        self,
        config: Config,
        bulk_electron: BulkElectron,
        bulk_ions: List[BulkIon] | BulkIon,
    ):
        self.config = config
        self.bulk_electron = bulk_electron

        if not isinstance(bulk_ions, list):
            bulk_ions = [bulk_ions]
        self.bulk_ions = bulk_ions

        self.bulk_electron.set_config(config)

        self.alpha = self.bulk_electron.alpha
        for ion in bulk_ions:
            ion.set_config(config)

    @classmethod
    def from_dict(cls, data: dict):


        config = Config(**data["probe"])
        try:
            bulk_electron = BulkElectron(**data["electron"])
        except KeyError:
            bulk_electron = BulkElectron(**data["bulk_electron"])

        ion_configs = data["bulk_ions"]

        sum_ = sum(
            [ion["charge_number"] * ion["population_ratio"] for ion in ion_configs]
        )

        bulk_ions = []
        for ion in ion_configs:
            ion["density"] = ion["population_ratio"] / sum_ * bulk_electron.density

            bulk_ion = BulkIon(
                density=ion["density"],
                temperature=ion["temperature"],
                charge_number=ion["charge_number"],
                mass_number=ion["mass_number"],
            )

            bulk_ions.append(bulk_ion)
        return cls(config, bulk_electron, bulk_ions)

    @classmethod
    def from_yaml(cls, yaml_file: str):
        with open(yaml_file, "r") as f:
            data = yaml.safe_load(f)

        return cls.from_dict(data)

    def get_spectrum(self, omega: np.ndarray) -> np.ndarray:
        """
        Calculate the spectrum for the given frequency.

        Parameters:
            omega (u.Quantity or np.ndarray): Frequency in rad/s.

        Returns:
            np.ndarray: Spectrum values.
        """
        # Calculate the spectrum using the bulk electron and ions
        fe = self.bulk_electron.get_fe(omega)
        He = self.bulk_electron.get_He(omega)

        fi_list = []
        Hi_list = []

        for ion in self.bulk_ions:
            fi = ion.get_fi(omega)
            Hi = ion.get_Hi(omega)
            fi_list.append(fi)
            Hi_list.append(Hi)

        self.omega_inp = omega
        self.fe = fe
        self.He = He
        self.fi_list = fi_list
        self.Hi_list = Hi_list

        self.eps_L = 1 + He + sum(Hi_list)

        self.Se = 2 * np.pi * abs(1 - He / self.eps_L) ** 2 * self.fe

        self.Si_list = []
        for i in range(len(self.bulk_ions)):
            fac = (
                self.bulk_ions[i].Z ** 2
                * self.bulk_ions[i].density
                / self.bulk_electron.density
            )

            Si = 2 * np.pi * abs(He / self.eps_L) ** 2 * fac * self.fi_list[i]
            self.Si_list.append(Si)

        self.S_sum = self.Se + sum(self.Si_list)

        return self.S_sum


def plasma_dispersion(z, order=0):
    """
    プラズマ分散関数 Z(z) およびその n 階微分を計算する関数

    定義:
       Z(z) = i * sqrt(pi) * w(z)a
       ここで w(z) は scipy.special.wofz によるファデーヴァ関数

    微分に関して:
       1階微分: Z'(z) = -2(1 + z * Z(z))
       n>=2 の場合:
            Z^(n)(z) = -2*(n-1)*Z^(n-2)(z) - 2*z*Z^(n-1)(z)

    パラメータ:
       z     : 複素数あるいは numpy 配列
       order : 微分の次数 (デフォルトは 0 で関数値そのものを返す)

    戻り値:
       Z(z) またはその order 階微分
    """
    # 基本のプラズマ分散関数値
    Z0 = 1j * np.sqrt(np.pi) * wofz(z)
    if order == 0:
        return Z0

    # 1階微分は解析式で計算
    if order == 1:
        return -2 * (1 + z * Z0)

    # 反復的なアプローチで2階以上の微分を計算
    # derivatives[0] = Z(z), derivatives[1] = Z'(z)
    derivatives = [Z0, -2 * (1 + z * Z0)]
    # 2階以降を逐次計算する
    for n in range(2, order + 1):
        # 再帰関係: Z^(n)(z) = -2*(n-1)*Z^(n-2)(z) - 2*z*Z^(n-1)(z)
        Zn = -2 * (n - 1) * derivatives[n - 2] - 2 * z * derivatives[n - 1]
        derivatives.append(Zn)
    return derivatives[order]


# ヘルパー関数: 修正ベッセル関数の繰り返し計算を共通化
def _compute_exp_iv(k_perp_rho_sq):
    """指定された k_perp_rho_sq に対して exp * I_v(i) 配列と max_l を計算する"""
    exp = np.exp(-k_perp_rho_sq)
    exp_iv = []
    sum_ = 0
    max_l = -1
    for i in range(100):
        val = exp * iv(i, k_perp_rho_sq)
        fac = 1 if i == 0 else 2
        sum_ += fac * val
        exp_iv.append(val)
        max_l = i
        if (1 - sum_) < 1e-5:
            break
    return exp_iv, max_l
