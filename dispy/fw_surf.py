# -*- coding: utf-8 -*-
# @Time : 2023/12/23 14:56
# @Author : haoran song
# @Site :
# @File : main.py
# @Software: PyCharm
# from arg_get import gen_init_model as gen1
import numpy as np

from . import _surf96_vectorAll_gpu as surf96_vector_all_gpu
import torch

ifunc_list = {
    "dunkin": {"love": 1, "rayleigh": 2},
    "fast-delta": {"love": 1, "rayleigh": 3},
}


def compute_vp_rho(beta, initial_method="Brocher"):
    """Compute Vp and density from Vs (km/s) using Brocher (2005) or near-surface Gardner (1974) relation."""
    method = str(initial_method or "").strip().lower()
    if method == "brocher":
        alpha = 0.9409 + 2.0947 * beta - 0.8206 * beta ** 2 + 0.2683 * beta ** 3 - 0.0251 * beta ** 4
        rho = 1.6612 * alpha - 0.4721 * alpha ** 2 + 0.0671 * alpha ** 3 - 0.0043 * alpha ** 4 + 0.000106 * alpha ** 5
    else:
        alpha = 1.73 * beta
        if torch.is_tensor(alpha):
            rho = 1.74 * torch.pow(torch.clamp(alpha, min=1e-4), 0.25)
        else:
            rho = 1.74 * np.power(np.maximum(alpha, 1e-4), 0.25)
    return alpha, rho


class FORWARD(torch.nn.Module):
    def __init__(self, Clist, d, a, b, rho, forward_para,
                 inv_object, initial_method, device="cpu"):
        super(FORWARD, self).__init__()
        self.llw = None
        self.d = d
        if inv_object == "vsandd":
            self.d = torch.nn.Parameter(self.d)
        wave = "rayleigh"
        algorithm = "dunkin"
        self.a = a
        self.rho = rho
        self.beta = torch.nn.Parameter(b)
        self.object = inv_object
        self.ifunc = ifunc_list[algorithm][wave]
        self.Clist = Clist
        self.device = device
        self.initial_method = initial_method
        self.para = forward_para
        # self.linear_layer = torch.nn.Linear(int(self.Clist.shape[-1]), int(self.Clist.shape[-1] / 1000))
        # self.gen = gen1()
        # self.gen.to(device)
        self.len = len

    def forward(self, c_list, t_list):
        self.llw = -1
        self.alpha, self.rho = compute_vp_rho(self.beta, self.initial_method)

        use_normc = bool(self.para.get("normalize_layers", True))
        F = surf96_vector_all_gpu.dltar_vector(
            c_list,
            t_list,
            self.d,
            self.alpha,
            self.beta,
            self.rho,
            self.ifunc,
            self.llw,
            device=c_list.device,
            normalize=use_normc,
        )
        temp_F = F
        loss_mode = str(self.para.get("loss_mode", "log1p_normc")).strip().lower()

        if loss_mode == "log1p_normc":
            det_scale = float(self.para.get("det_scale", 1.0e5))
            F_all = torch.mean(torch.log1p(det_scale * torch.abs(F)), dim=1)
            return F_all, temp_F

        if self.para.get("compress", True):
            if self.para.get("normalized", True):
                amp = torch.max(F, dim=1, keepdim=True).values - torch.min(F, dim=1, keepdim=True).values
                F = F / torch.clamp(amp, min=1e-6)
                if self.para.get("compress_method") == "log":
                    F = torch.log(torch.abs(F) + 1)
                elif self.para.get("compress_method") == "exp":
                    F = 1e-1 ** torch.abs(F) - 1
            else:
                F = 1e-1 ** torch.abs(F) - 1
        F_all = torch.mean(torch.abs(F), dim=1)
        return F_all, temp_F
