# %%
import os, glob, json, yaml

from training_1d import networks_edm2_1d
from training_1d import training_loop
import click
import numpy as np 
import matplotlib.pyplot as plt
import torch
import yaml
import dnnlib

from dataset_cts.cts_dataset import CTSdataset

from edm_generator_1d import load_precond,edm_sampler
from training_1d.networks_edm2_1d import Precond

# %%
from training_1d.dataset_1d import Dataset1dim,SequenceScaler1D,ParamScaler

from typing import Dict

class CtsDataset(Dataset1dim):

    def __init__(self, data_path: str = 'dataset_cts/cts_dataset100k.pkl',
                 data_method: str = 'zscore', per_channel: bool = True,
                 param_methods: Dict[int, str] = None):
        # Robust import to support older pickles that reference top-level module 'cts_dataset'
        from dataset_cts.cts_dataset import CTSdataset


        ds: CTSdataset = CTSdataset.load_model(data_path)
        data_np = ds.data  # (N, L)
        params_np = ds.params  # (N, D)

        # Data scaler for (N, C=1, L)
        N, L = data_np.shape[0], data_np.shape[1]
        data_3d = data_np.reshape(N, 1, L)
        data_scaler = SequenceScaler1D(channels=1, method=data_method, per_channel=per_channel)
        data_scaler.fit(data_3d)
        self.data = data_scaler.normalize(data_3d)  # Tensor (N,1,L)
        self.freqs = ds.freqs  # (L,)
        self._func =  ds.forward_func

        # Param scaler for (N, D)
        D = params_np.shape[1]
        param_scaler = ParamScaler(nfeatures=D, methods=param_methods or {})
        param_scaler.fit(params_np)
        self.params = param_scaler.normalize(params_np)  # Tensor (N,D)

        param_names = ["ne (1e20/m^3)", "Te (eV)", "Ti (eV)", "C6_ratio"][:D]
        super().__init__(param_scaler=param_scaler, data_scaler=data_scaler,
                         param_names=param_names, print_normalization=True)

    def __getitem__(self, idx):
        return self.data[idx], self.params[idx]

    def __len__(self):
        return len(self.data)
    
    def func(self, freqs, *params):

        params = np.array(params)
    
        return self._func(freqs, *params)


dataset = CtsDataset()

# %%
from edm_generator_1d import load_precond
from training_1d.networks_edm2_1d import Precond

device = 'cuda'

run_dir = "training-runs/test_w_attn/"
snaps = sorted(glob.glob(os.path.join(run_dir, 'network-snapshot-0058720-0.050.pkl')))
snaps = sorted(glob.glob(os.path.join(run_dir, 'network-snapshot-*.pkl')))
if not snaps:
    raise FileNotFoundError(f'No snapshots found in {run_dir}')
snapshot_pkl = snaps[-1]
print('Using snapshot:', snapshot_pkl)

net: Precond
net, snap = load_precond(snapshot_pkl, device=device, strict=False)
print('Loaded sigma_data:', float(getattr(net, 'sigma_data', 0)))

# %%
total_params = sum(p.numel() for p in net.parameters())
total_mb = total_params * 4 / (1024**2)  # FP32の場合
print(f"{total_params} params ({total_mb:.2f} MB)")

# %%

batch_size = 100
x_gen, theta_gen = edm_sampler(net=net, batch_size=batch_size, num_steps=10,device=device,sigma_min=0.002,sigma_max=40,rho=7,
    S_churn = 0.0,
    S_min = 0.05,
    S_max = 50.0,
    S_noise = 1.003
)
x_gen = x_gen.detach().cpu().numpy()
theta_gen = theta_gen.detach().cpu().numpy()


x_gen = dataset.data_scaler.denormalize(x_gen)
theta_gen = dataset.param_scaler.denormalize(theta_gen)


# %%
rho = 7
num_steps = 10
sigma_min=0.002
sigma_max=50

idx = np.arange(num_steps)

t_step = ( ( (sigma_max**(1/rho) + idx/(num_steps-1)*(sigma_min**(1/rho)-sigma_max**(1/rho)) )**rho ) )
plt.plot(t_step)

# %%
freq = dataset.freqs
for j in range(30):
    i = np.random.randint(0,batch_size)
    

    ne = theta_gen[i,0]
    Te = theta_gen[i,1]
    Ti = theta_gen[i,2]
    C6_ratio = theta_gen[i,3]

    #print(ne, Te, Ti, C6_ratio)

    #func = dataset.func(freq, *[ne, Te, Ti, C6_ratio])
    #plt.plot(freq,func,label='true',linestyle='dashed', color=f'C{j}')
    plt.plot(freq,x_gen[i,0,:],label='gen',linestyle='solid', color=f'C{j}')



#plt.legend()
plt.show()
pass 

# %%


i = np.random.randint(0,batch_size)

ne = theta_gen[i,0]
Te = theta_gen[i,1]
Ti = theta_gen[i,2]
C6_ratio = theta_gen[i,3]


print(ne, Te, Ti, C6_ratio)

func = dataset.func(freq, *[ne, Te, Ti, C6_ratio])

plt.plot(freq,func,label='true',linestyle='dashed', color=f'C{j}')
plt.plot(freq,x_gen[i,0,:],label='gen',linestyle='solid', color=f'C{j}')

# %%
batch_size = 10
x_trace, p_trace = edm_sampler(net=net, batch_size=batch_size, num_steps=10,device=device,sigma_min=0.002,sigma_max=80,rho=7,trace=True,
    S_churn = 40.0,
    S_min = 0.05,
    S_max = 50.0,
    S_noise = 1.003
)
x_gen = x_gen.detach().cpu().numpy()
theta_gen = theta_gen.detach().cpu().numpy()


x_gen = dataset.data_scaler.denormalize(x_gen)
theta_gen = dataset.param_scaler.denormalize(theta_gen)


x_gen_trace = [dataset.data_scaler.denormalize(x.cpu().numpy()) for x in x_trace]
p_gen_trace = [dataset.param_scaler.denormalize(p.cpu().numpy()) for p in p_trace]

# %%
from IPython.display import HTML
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np

# 例: x_gen_trace[frame][line_idx, channel, :]
num_lines = batch_size               # プロットしたい系列数
colors = plt.cm.viridis(np.linspace(0, 1, num_lines))

fig, ax = plt.subplots()
ax.set_xlim(-3, 3)
ax.set_ylim(-1e-10, 1e-9)

lines = [
    ax.plot([], [], lw=2, color=f'C{i}')[0] 
    for i in range(num_lines)
]

def init():
    for line in lines:
        line.set_data([], [])
    ax.legend()
    return tuple(lines)

def animate(i):
    x = dataset.freqs
    for line_idx, line in enumerate(lines):
        y = x_gen_trace[i][line_idx, 0, :]
        line.set_data(x, y)
    # 全ラインの上下をまとめて見て調整したい場合
    y_all = x_gen_trace[i][:num_lines, 0, :].reshape(-1)
    ax.set_ylim(y_all.min() * 0.9, y_all.max() * 1.1)
    return tuple(lines)

ani = animation.FuncAnimation(
    fig, animate, init_func=init,
    frames=len(x_gen_trace), interval=200, blit=True
)

plt.show()
HTML(ani.to_jshtml())

# %%
# x_gen_traceをgif animation ,HTMLで表示
from IPython.display import HTML
import matplotlib.animation as animation
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
line, = ax.plot([], [], lw=2)

def init():
    ax.set_xlim(-3,3)
    ax.set_ylim(-0.1e-10, 1e-9)
    line.set_data([], [])
    return (line,)

def animate(i):
    x = dataset.freqs

#　同時にプロットしたい場合
    y = x_gen_trace[i][0,0,:]
    line.set_data(x, y)
    line.set_label(f'Step {i}')
    ax.set_ylim(y.min()*0.9, y.max()*1.1)
    ax.legend()
    return (line,)

ani = animation.FuncAnimation(fig, animate, init_func=init, frames=len(x_gen_trace), interval=400, blit=True)
plt.show()

HTML(ani.to_jshtml())


