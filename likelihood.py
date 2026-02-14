
import os
import re
import warnings
import click
import tqdm
import pickle
import numpy as np
import torch
import PIL.Image
import dnnlib
from torch_utils import distributed as dist
import training_1d
from abc import ABC, abstractmethod



class Likelihood(ABC):
    def __init__(self, nn_model, device, y_sigma=None):
        self.nn_model = nn_model
        # self.measurement = measurement
        self.device = device
        # self.y_sigma = y_sigma

    def x_grad(self, x, sigma):
        x = x.to(self.device)
        x.requires_grad = True
        x_hat = self.x_hat(x, sigma)
        log_likelihood = self.log_likelihood(x_hat, sigma)
        x_grad = torch.autograd.grad(
            outputs=log_likelihood,
            inputs=x,
            grad_outputs=torch.ones_like(log_likelihood),
            create_graph=False,
        )[0]
        x = x.detach_()
        return x_grad

    def x_hat(self, x, sigma):
        x_hat = x - sigma * self.nn_model(x, sigma * torch.ones(x.shape[0], 1).to(self.device))

        return x_hat

    @abstractmethod
    def y_estimated_sigma_sq(self, sgima_t, **kwargs):
        pass

    @abstractmethod
    def log_likelihood(self, x_hat, sigma=None, **kwargs):
        pass




class EDMLikelihood(ABC):
    def __init__(self, model: edm_model, device, y_sigma=None):
        self.model = model
        # self.measurement = measurement
        self.device = model.device
        self.para
        # self.y_sigma = y_sigma

    def x_grad(self, x, sigma):
        x = x.to(self.device).detach().clone().requires_grad_(True)  # x = x.to(self.device)
        x_hat = self.x_hat(x, sigma)
        log_likelihood = self.log_likelihood(x_hat, sigma)
        x_grad = torch.autograd.grad(
            outputs=log_likelihood,
            inputs=x,
            grad_outputs=torch.ones_like(log_likelihood),
            create_graph=False,
        )[0]
        x = x.detach_()
        return x_grad

    def x_hat_and_grad(self, x, sigma):
        # x = x.to(self.device)
        x = x.to(self.device).detach().clone().requires_grad_(True)  # x = x.to(self.device)
        x_hat = self.x_hat(x, sigma)
        log_likelihood = self.log_likelihood(x_hat, sigma)
        x_grad = torch.autograd.grad(
            outputs=log_likelihood,
            inputs=x,
            grad_outputs=torch.ones_like(log_likelihood),
            create_graph=False,
        )[0]
        x = x.detach_()
        return x_hat, x_grad

    def x_hat(self, x, sigma):
        x_hat_ = self.model.Denoiser(x, sigma)

        return x_hat_

    @abstractmethod
    def sigma_f_sq(self, sigma_t, **kwargs):
        pass

    @abstractmethod
    def log_likelihood(self, x_hat, sigma=None, **kwargs):
        pass
