# inv Author: LiuFeng(USTC)
# rewrite by ...
# @Time : 2024/6/11 10:11
# @Author : haoran song : shr0928@mail.ustc.edu.cn
# @File : SDI.py
import time
import matplotlib.pyplot as plt
import numpy as np
import torch

# import utillis_new_test_1
from ._surf96_vectorAll_gpu import dltar_vector as _dltar_vector_fast
from ._surf96_vector_gpu import dltar4_vector
from .gsurf96 import surf96
from .model_init import monte_carlo_sampling
# from utils import *
from .utillis_new_gpu import *
from scipy.interpolate import interp2d
from tqdm import tqdm
from .fw_surf import FORWARD, compute_vp_rho


def extract_values_from_nested(data):
    """
    递归函数，用于从嵌套的列表和字典中提取所有值，同时保留列表的维度。

    参数:
        data (list or dict): 嵌套的列表或字典结构。

    返回:
        list: 包含所有值的嵌套列表，保持原始维度。
    """
    if isinstance(data, dict):  # 如果当前数据是字典
        # 提取字典中的所有值，返回一个列表
        return [extract_values_from_nested(v) for v in data.values()]
    elif isinstance(data, list):  # 如果当前数据是列表
        # 递归处理列表中的每个元素，保持列表结构
        return [extract_values_from_nested(item) for item in data]
    else:
        # 如果是其他类型，直接返回该值
        return data


velocity_model = np.array([
    [10.0, 7.00, 3.50, 2.00],
    [10.0, 6.80, 3.40, 2.00],
    [10.0, 7.00, 3.50, 2.00],
    [10.0, 7.60, 3.80, 2.00],
    [10.0, 8.40, 4.20, 2.00],
    [10.0, 9.00, 4.50, 2.00],
    [10.0, 9.40, 4.70, 2.00],
    [10.0, 9.60, 4.80, 2.00],
    [10.0, 9.50, 4.75, 2.00],
])


def model_pre(obs, dd, model_num, ):
    f_list = obs[:, 0]
    v_list = obs[:, 1]
    t = 1 / f_list
    phase_vel_max = v_list.max() * 0.9
    tmax = t.max()
    dmax = tmax * v_list.max()


def _extract_cf_arrays(target):
    """Extract clean sorted (c_mps, f_hz) 1D float64 arrays from DISpy GUI target."""
    c_raw = None
    f_raw = None
    if isinstance(target, (list, tuple)) and len(target) == 2:
        c_try = np.asarray(target[0], dtype=np.float64)
        f_try = np.asarray(target[1], dtype=np.float64)
        if c_try.ndim == 1 and f_try.ndim == 1 and not (c_try.size == 2 and f_try.size == 2):
            c_raw = c_try.reshape(-1)
            f_raw = f_try.reshape(-1)

    if c_raw is None or f_raw is None:
        arr = np.asarray(target, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
            raise ValueError(f"Unsupported AD target shape: {arr.shape}")
        if arr.shape[0] == 2 and arr.shape[1] != 2:
            c_raw = arr[0].reshape(-1)
            f_raw = arr[1].reshape(-1)
        elif arr.shape[1] == 2 and arr.shape[0] != 2:
            c_raw = arr[:, 0].reshape(-1)
            f_raw = arr[:, 1].reshape(-1)
        elif arr.shape[0] <= arr.shape[1]:
            c_raw = arr[0].reshape(-1)
            f_raw = arr[1].reshape(-1)
        else:
            c_raw = arr[:, 0].reshape(-1)
            f_raw = arr[:, 1].reshape(-1)

    n = min(c_raw.size, f_raw.size)
    c_raw = c_raw[:n]
    f_raw = f_raw[:n]
    valid = np.isfinite(c_raw) & np.isfinite(f_raw) & (c_raw > 1.0) & (f_raw > 1.0e-4)
    if not np.any(valid):
        raise ValueError("Target dispersion curve has no finite positive (c, f) samples.")
    c_raw = c_raw[valid]
    f_raw = f_raw[valid]
    order = np.argsort(f_raw)
    return c_raw[order], f_raw[order]


def _resample_logf_cf(c_mps, f_hz, n_points=24):
    """Resample monotonic frequency dispersion picks onto log-spaced frequencies."""
    c_mps = np.asarray(c_mps, dtype=np.float64)
    f_hz = np.asarray(f_hz, dtype=np.float64)
    uniq_f, inv_idx = np.unique(f_hz, return_inverse=True)
    if uniq_f.size != f_hz.size:
        c_avg = np.zeros_like(uniq_f)
        np.add.at(c_avg, inv_idx, c_mps)
        counts = np.bincount(inv_idx)
        f_hz = uniq_f
        c_mps = c_avg / np.maximum(counts, 1)

    if f_hz.size <= 1:
        f_new = np.full(int(n_points), float(f_hz[0]), dtype=np.float64)
        c_new = np.full(int(n_points), float(c_mps[0]), dtype=np.float64)
        return c_new, f_new

    f_min = max(float(np.min(f_hz)), 1.0e-4)
    f_max = max(float(np.max(f_hz)), f_min * 1.0001)
    f_new = np.geomspace(f_min, f_max, int(n_points))
    c_new = np.interp(f_new, f_hz, c_mps)
    return c_new, f_new


def _verify_candidates_surf96(
    vs_cands_kms,
    h_km,
    f_obs,
    c_obs_mps,
    initial_method="Brocher",
    top_k=16,
    smooth_tie_weight=0.05,
):
    """Lightweight fundamental-mode forward verification using gsurf96 on top-K AD candidates."""
    cands = np.asarray(vs_cands_kms, dtype=np.float64)
    if cands.ndim == 1:
        cands = cands[None, :]
    h_raw = np.maximum(np.asarray(h_km, dtype=np.float64), 1.0e-4)
    if h_raw.ndim > 2:
        raise ValueError(f"Unsupported thickness array shape: {h_raw.shape}")
    f_arr = np.maximum(np.asarray(f_obs, dtype=np.float64).reshape(-1), 1.0e-4)
    c_ref = np.asarray(c_obs_mps, dtype=np.float64).reshape(-1)
    if f_arr.size == 0 or cands.shape[0] == 0:
        return 0, float("inf")

    t_obs = 1.0 / f_arr
    ord_t = np.argsort(t_obs)
    inv_t = np.argsort(ord_t)
    t_sorted = np.ascontiguousarray(t_obs[ord_t], dtype=np.float64)
    method = str(initial_method or "").strip().lower()

    best_idx = 0
    best_rmse = float("inf")
    best_obj = float("inf")
    tie_w = float(smooth_tie_weight)
    limit = min(int(top_k), cands.shape[0])
    for idx in range(limit):
        vs_k = np.ascontiguousarray(np.maximum(cands[idx], 0.05), dtype=np.float64)
        h_k = (
            np.ascontiguousarray(h_raw[idx].reshape(-1), dtype=np.float64)
            if h_raw.ndim == 2
            else np.ascontiguousarray(h_raw.reshape(-1), dtype=np.float64)
        )
        if method == "brocher":
            vp_k = 0.9409 + 2.0947 * vs_k - 0.8206 * vs_k ** 2 + 0.2683 * vs_k ** 3 - 0.0251 * vs_k ** 4
            rho_k = 1.6612 * vp_k - 0.4721 * vp_k ** 2 + 0.0671 * vp_k ** 3 - 0.0043 * vp_k ** 4 + 0.000106 * vp_k ** 5
        else:
            vp_k = 1.73 * vs_k
            rho_k = 1.74 * np.power(np.maximum(vp_k, 1e-4), 0.25)
        try:
            c_pred = surf96(
                t_sorted,
                h_k,
                np.ascontiguousarray(vp_k, dtype=np.float64),
                vs_k,
                np.ascontiguousarray(rho_k, dtype=np.float64),
                mode=0,
                itype=0,
            )
            c_pred_mps = np.asarray(c_pred, dtype=np.float64).reshape(-1)[inv_t] * 1000.0
            if np.all(np.isfinite(c_pred_mps)) and np.all(c_pred_mps > 0.0):
                rmse = float(np.sqrt(np.mean((c_pred_mps - c_ref) ** 2)))
                curv_rms = (
                    float(np.sqrt(np.mean(np.diff(vs_k * 1000.0, n=2) ** 2)))
                    if (vs_k.size >= 3 and tie_w > 0.0)
                    else 0.0
                )
                obj = rmse + tie_w * curv_rms
                if obj < best_obj:
                    best_obj = obj
                    best_rmse = rmse
                    best_idx = idx
        except Exception:
            continue
    return best_idx, best_rmse


def _project_vs_layers(beta_tensor, lb_t, ub_t, inv_object):
    """Clamp Vs within explicit [lb_t, ub_t] while enforcing adjacent-layer stability bounds."""
    beta_tensor.copy_(torch.nan_to_num(beta_tensor, nan=0.0, posinf=0.0, neginf=0.0).clamp_(min=lb_t, max=ub_t))
    if beta_tensor.shape[1] > 1:
        max_rel_drop = 0.16 if str(inv_object).lower() == "vs" else 0.12
        rise_cap = 1.35 if str(inv_object).lower() == "vs" else 1.28
        for j in range(1, beta_tensor.shape[1]):
            prev = beta_tensor[:, j - 1]
            floor = torch.clamp(prev * (1.0 - max_rel_drop), min=lb_t[:, j], max=ub_t[:, j])
            ceil = torch.clamp(prev * rise_cap, min=floor, max=ub_t[:, j])
            beta_tensor[:, j] = torch.clamp(beta_tensor[:, j], min=floor, max=ceil)


def _get_param(para, key, default):
    if isinstance(para, dict):
        return para.get(key, default)
    return getattr(para, key, default)


def _compute_reg_loss(beta, d=None, inv_object="vs", smooth_weight=0.015, mono_weight=0.02):
    """Soft-monotonicity and Tikhonov second-difference curvature regularization."""
    if beta.shape[1] >= 2 and float(mono_weight) > 0.0:
        dvs = beta[:, 1:] - beta[:, :-1]
        mono_viol = torch.relu(-dvs - 0.008)
        reg = float(mono_weight) * torch.mean((mono_viol / 0.02) ** 2, dim=1)
    else:
        reg = torch.zeros(beta.shape[0], dtype=beta.dtype, device=beta.device)
    if beta.shape[1] >= 3 and float(smooth_weight) > 0.0:
        curv = beta[:, 2:] - 2.0 * beta[:, 1:-1] + beta[:, :-2]
        reg = reg + float(smooth_weight) * torch.mean((curv / 0.05) ** 2, dim=1)
    if d is not None and str(inv_object).lower() == "vsandd" and d.shape[1] > 1:
        d_scale = torch.clamp(d[:, :-1].abs(), min=1.0e-3)
        reg = reg + 0.006 * torch.mean(((d[:, 1:] - d[:, :-1]) / d_scale) ** 2, dim=1)
    return reg


class grad_cal():
    def __init__(self,
                 inv_para,
                 target,
                 AK135_data=[],
                 device=torch.device("cuda" if torch.cuda.is_available() else 'cpu')
                 ):
        self.task_id = None
        self.inv_object = None
        self.beta = None
        self.rho = None
        self.alpha = None
        self.beta1 = None
        self.d = None
        self.init_model = None
        self.device = torch.device(device) if not isinstance(device, torch.device) else device

        c_mps, f_hz = _extract_cf_arrays(target)
        self.c_obs_mps = c_mps
        self.f_obs_hz = f_hz
        self.t_list = torch.tensor(1.0 / f_hz, dtype=torch.float32)
        self.c_list = torch.tensor(c_mps / 1000.0, dtype=torch.float32)

        self.lr = float(_get_param(inv_para, "lr", 0.015))
        self.es = float(_get_param(inv_para, "es", 1e-7))
        self.vsrange = _get_param(inv_para, "vsrange", [0.65, 1.55])
        self.initial_method = _get_param(inv_para, "inittal_method", "Brocher")

        self.inv_para = inv_para
        self.target = target
        self.AK135_data = AK135_data

        self.inv_model = {
            "vs": [],
            "vp": [],
            "rho": [],
            "thick": []
        }
        self.forward_para = {
            'compress': True,
            'normalized': True,
            'compress_method': [],
            'normalize_layers': True,
            'loss_mode': 'log1p_normc',
            'det_scale': 1.0e5,
        }

    def _layer_bounds(self, layer_definitions, model_num):
        vs_min = []
        vs_max = []
        d_min = []
        d_max = []
        for layer in layer_definitions:
            vs_min.append(float(layer["vs"][0]) / 1000.0)
            vs_max.append(float(layer["vs"][1]) / 1000.0)
            d_min.append(float(layer["d"][0]))
            d_max.append(float(layer["d"][1]))
        vs_min = torch.tensor(vs_min, dtype=torch.float32, device=self.device).unsqueeze(0).repeat(model_num, 1)
        vs_max = torch.tensor(vs_max, dtype=torch.float32, device=self.device).unsqueeze(0).repeat(model_num, 1)
        d_min = torch.tensor(d_min, dtype=torch.float32, device=self.device).unsqueeze(0).repeat(model_num, 1)
        d_max = torch.tensor(d_max, dtype=torch.float32, device=self.device).unsqueeze(0).repeat(model_num, 1)
        return vs_min, vs_max, d_min, d_max

    def _stabilize_initial_models(self, d, beta, rho, lower_b=None, upper_b=None):
        d_np = d.detach().cpu().numpy().copy()
        beta_np = beta.detach().cpu().numpy().copy()
        rho_np = rho.detach().cpu().numpy().copy()
        lower_np = lower_b.detach().cpu().numpy() if lower_b is not None else None
        upper_np = upper_b.detach().cpu().numpy() if upper_b is not None else None

        for i in range(beta_np.shape[0]):
            if beta_np.shape[1] > 2:
                beta_np[i, 1:-1] = 0.25 * beta_np[i, :-2] + 0.50 * beta_np[i, 1:-1] + 0.25 * beta_np[i, 2:]
                d_np[i, 1:-1] = 0.20 * d_np[i, :-2] + 0.60 * d_np[i, 1:-1] + 0.20 * d_np[i, 2:]
            for j in range(1, beta_np.shape[1]):
                prev = beta_np[i, j - 1]
                floor = prev * 0.90
                ceil = prev * 1.45
                beta_np[i, j] = np.clip(beta_np[i, j], floor, ceil)
                d_np[i, j] = max(d_np[i, j], d_np[i, j - 1] * 0.65)
            if lower_np is not None and upper_np is not None:
                beta_np[i] = np.clip(beta_np[i], lower_np[i], upper_np[i])
            rho_np[i] = np.clip(rho_np[i], 1.6, 3.0)

        d_t = torch.tensor(d_np, dtype=d.dtype, device=self.device)
        beta_t = torch.tensor(beta_np, dtype=beta.dtype, device=self.device)
        rho_t = torch.tensor(rho_np, dtype=rho.dtype, device=self.device)
        return d_t, beta_t, rho_t

    def _regularization(self, beta, d=None):
        eps = 1e-6
        rel_scale = torch.clamp(beta[:, :-1].abs(), min=eps)
        smooth_penalty = torch.mean(((beta[:, 1:] - beta[:, :-1]) / rel_scale) ** 2)
        max_rel_drop = 0.18 if self.inv_object == "vs" else 0.14
        trend_floor = beta[:, :-1] * (1.0 - max_rel_drop)
        trend_penalty = torch.mean(torch.relu(trend_floor - beta[:, 1:]) ** 2)
        if beta.shape[1] > 2:
            curvature_scale = torch.clamp(beta[:, 1:-1].abs(), min=eps)
            curvature_penalty = torch.mean(((beta[:, 2:] - 2 * beta[:, 1:-1] + beta[:, :-2]) / curvature_scale) ** 2)
        else:
            curvature_penalty = beta.new_tensor(0.0)
        reg = 0.018 * smooth_penalty + 0.018 * trend_penalty + 0.012 * curvature_penalty
        if d is not None and d.shape[1] > 1:
            d_scale = torch.clamp(d[:, :-1].abs(), min=1e-3)
            depth_smooth = torch.mean(((d[:, 1:] - d[:, :-1]) / d_scale) ** 2)
            reg = reg + 0.006 * depth_smooth
        return reg

    def _project_parameters(self, model, lower_b, upper_b, layer_mindepth=None, layer_maxdepth=None):
        with torch.no_grad():
            _project_vs_layers(model.beta.data, lower_b, upper_b, self.inv_object)
            if self.inv_object == "vsandd" and hasattr(model, "d"):
                model.d.data = torch.nan_to_num(model.d.data, nan=0.0, posinf=0.0, neginf=0.0)
                model.d.data.clip_(min=layer_mindepth, max=layer_maxdepth)
                if model.d.data.shape[1] > 1:
                    for j in range(1, model.d.data.shape[1]):
                        prev_d = model.d.data[:, j - 1]
                        floor_d = torch.maximum(layer_mindepth[:, j], prev_d * 0.60)
                        ceil_d = torch.minimum(layer_maxdepth[:, j], prev_d * 1.80)
                        model.d.data[:, j] = torch.maximum(model.d.data[:, j], floor_d)
                        model.d.data[:, j] = torch.minimum(model.d.data[:, j], ceil_d)

    def _sanitize_gradients(self, model):
        for para in model.parameters():
            if para.grad is None:
                continue
            para.grad.data = torch.nan_to_num(para.grad.data, nan=0.0, posinf=0.0, neginf=0.0)

    def opt(self, calculator):
        if self.inv_para.optimizer == "Adam":
            return torch.optim.Adam(calculator.parameters(), lr=self.lr, betas=(0.9, 0.98))
        elif self.inv_para.optimizer == "AdamW":
            return torch.optim.AdamW(calculator.parameters(), lr=self.lr, weight_decay=1e-4, betas=(0.9, 0.98))
        elif self.inv_para.optimizer == "SGD":
            return torch.optim.SGD(calculator.parameters(), lr=self.lr, momentum=0.85, nesterov=True)
        else:
            raise NameError("The input optimizer {} can not find in Pytorch".format(self.inv_para.optimizer))

    def inv_pro(self, layer_definitions, callback_plotdata, callback_plotdata1, callback_plotdata2, task_id):
        # =========================
        # 1. Monte Carlo 初始化模型
        # =========================
        self.task_id = task_id

        models = monte_carlo_sampling(
            layer_params=layer_definitions,
            n_models=self.inv_para.model_num,
        )

        init_model = np.asarray(extract_values_from_nested(models))
        self.init_model = init_model

        # 物性参数（numpy → tensor）
        d = numpy2tensor(init_model[:, :, 0])
        beta = numpy2tensor(init_model[:, :, 1]) / 1000
        rho = numpy2tensor(init_model[:, :, 2])

        # 约定：alpha = beta
        alpha = beta

        # 保存原始参数
        self.d, self.beta, self.alpha, self.rho = d, beta, alpha, rho
        self.beta1 = beta  # 若仅作备份，可考虑删除

        # =========================
        # 2. device 转移
        # =========================
        d, alpha, beta, rho = [x.to(self.device) for x in (d, alpha, beta, rho)]

        c_list = torch.tile(self.c_list.to(self.device),
                            (self.inv_para.model_num, 1))
        t_list = torch.tile(self.t_list.to(self.device),
                            (self.inv_para.model_num, 1))

        # =========================
        # 3. Forward 模型 & 优化器
        # =========================
        self.inv_object = self.inv_para.inv_object

        model = FORWARD(
            c_list, d, alpha, beta, rho,
            self.forward_para,
            self.inv_object,
            self.initial_method,
            device=self.device
        ).to(self.device)

        optim = self.opt(model)

        iter_max = int(self.inv_para.iter_max)
        model_num = self.inv_para.model_num

        # =========================
        # 4. 反演边界条件
        # =========================
        layer_min, layer_max, layer_mindepth, layer_maxdepth = self._layer_bounds(layer_definitions, model_num)
        layer_max = torch.maximum(layer_max, layer_min)
        beta_ref = beta.to(self.device)
        lower_b = torch.clamp(float(self.vsrange[0]) * beta_ref, min=layer_min, max=layer_max)
        upper_b = torch.clamp(float(self.vsrange[1]) * beta_ref, min=lower_b, max=layer_max)
        layer_mindepth = torch.maximum(layer_mindepth, torch.ones_like(layer_mindepth) * 1e-3)

        # =========================
        # 5. 结果缓存
        # =========================
        iter_vs = torch.zeros(
            iter_max, model_num, beta.shape[-1],
            device=self.device
        )

        iter_thick = torch.zeros(
            iter_max, model_num, d.shape[-1],
            device=self.device
        )

        loss_list = torch.full(
            (iter_max, model_num), 10.0,
            device=self.device
        )
        # iter_max = tqdm(range(iter_max))
        for index in range(iter_max):
            loss, DISP = model(c_list, t_list)
            optim.zero_grad()
            loss.backward(torch.ones_like(loss), retain_graph=True)
            if self.inv_object == "vsandd":
                for k, para in model.named_parameters():
                    # constrain the velocity
                    if k == 'beta':
                        para.data.clip_(min=lower_b, max=upper_b)
                        # last layer > second from the bottom
                        para.data[:,-1].clip_(min=(para.data[:,-2]).detach())
                        if self.device == "cpu":
                            iter_vs[index] = para.data.detach()
                        else:
                            iter_vs[index] = para.data.cpu().detach()
                    # constrain the depth
                    elif k == 'd':
                        with torch.no_grad():
                            para.data.clip_(min=layer_mindepth,
                                            max=layer_maxdepth)
                            # para.data[:, -1].clip_(min=(para.data[:, -2]).detach())
                            if self.device == "cpu":
                                iter_thick[index] = para.data.detach()
                            else:
                                iter_thick[index] = para.data.cpu().detach()
            else:
                for name, para in model.named_parameters():
                    if name == 'beta':
                        iter_thick[index] = d
                        para.grad.data = para.grad.data
                        if torch.isnan(para.data).any():
                            nan_mask = torch.isnan(para.data)
                            para.data[nan_mask] = self.beta1.to(self.device)[nan_mask]

                        para.data.clip_(min=lower_b, max=upper_b)
                        # last layer > second from the bottom
                        # para.data[0].clip_(min=lower_b)
                        # para.data[-1].clip_(min=(para.data[-2]).detach())
                        para.data[:, -1].clip_(min=(para.data[:, -2]).detach())
                        if self.device == "cpu":
                            iter_vs[index] = para.data.detach()
                        else:
                            iter_vs[index] = para.data.cpu().detach()
                    else:
                        continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)
            optim.step()
            scheduler.step()
            loss_list[index] = loss.detach()
            min_loss = torch.min(loss_list[loss_list>0])
            # print('min_loss:')
            # print(min_loss)
            flat_index = torch.argmin(loss_list).item()
            # 将一维索引转换为二维坐标
            row = flat_index // loss_list.shape[1]  # 行坐标
            col = flat_index % loss_list.shape[1]  # 列坐标
            callback_plotdata2(np.array(iter_thick[row, col].cpu()), self.task_id)
            callback_plotdata(np.array(iter_vs[row, col].cpu()), self.task_id)
            if self.device == 'cpu':
                callback_plotdata1(self.task_id)
            else:
                callback_plotdata1(self.task_id)
            # if self.device == "cpu":
            #     iter_max.set_description(
            #         "Iter:{}\n"
            #         "lr:{}\n"
            #         "loss sum:{:.4}\n".format(index, scheduler.get_last_lr(), np.min(loss.detach().numpy())))
            # else:
            #     iter_max.set_description(
            #         "Iter:{}\n"
            #         "lr:{}\n"
            #         "loss sum:{:.4}\n".format(index, scheduler.get_last_lr(), np.min(loss.cpu().detach().numpy())))

            # callback
            # if (index > 0 and loss_list[index].min() - loss_list[index - 1].min() < self.es) or torch.isnan(loss_list[index].min()) and np.sum(loss.cpu().detach().numpy()) < 0.1:
            #     print('inv stopped \niter:%d \nloss:%f' % (index, loss_list[index].min()))
            #     break
        if self.device == "cpu":
            loss_list = list2numpy(loss_list)
            iter_vs = list2numpy(iter_vs)
            iter_thick = list2numpy(iter_thick)
        else:
            loss_list = loss_list.cpu().detach().numpy()
            iter_vs = iter_vs.cpu().detach().numpy()
            iter_thick = iter_thick.cpu().detach().numpy()

        best_num = np.argmin(loss_list, axis=0)
        if self.inv_object == "vsandd":
            inv_thick = iter_thick[best_num]
        else:
            inv_thick = list2numpy(self.init_model[:, 0])
        inv_vs = iter_vs[best_num]
        inv_vp = 0.9409 + 2.0947 * self.beta - 0.8206 * self.beta ** 2 + 0.2683 * self.beta ** 3 - 0.0251 * self.beta ** 4
        inv_rho = 1.6612 * self.alpha - 0.4721 * self.alpha ** 2 + 0.0671 * self.alpha ** 3 - 0.0043 * self.alpha ** 4 + 0.000106 * self.alpha ** 5
        self.inv_model = {
            "thick": inv_thick.tolist(),
            "vp": inv_vp.tolist(),
            "vs": inv_vs.tolist(),
            "rho": inv_rho.tolist()
        }
        self.inv_process = {
            "iter_vs": iter_vs.tolist(),
            "iter_thick": iter_thick.tolist(),
            "loss": loss_list.tolist()
        }

    def plot(self, example_ch):
        plt.figure()
        inv_res = self.inv_model
        inv_pro = self.inv_process
        loss = inv_pro['loss']
        v1 = inv_res['vs']
        v2 = inv_pro['iter_vs'][-1]

        dep = self.d
        plt.rcParams['xtick.bottom'] = plt.rcParams['xtick.labelbottom'] = True
        plt.rcParams['xtick.top'] = plt.rcParams['xtick.labeltop'] = False
        plt.figure(figsize=(5, 10))
        for k in range(int(len(v1) / 20)):
            if k == 0:
                plt.step(v1[k * 20:(k + 1) * 20], dep[k * 20:(k + 1) * 20],
                         color='r', linewidth=3, zorder=2)
            plt.step(v1[k * 20:(k + 1) * 20], dep[k * 20:(k + 1) * 20], zorder=1)
        plt.gca().invert_yaxis()
        plt.title('Inv_result_%d' % example_ch)
        plt.xlabel('Vs(m/s)')
        plt.ylabel('Depth(m)')
        plt.show()
        plt.figure()
        plt.plot(loss, color='black')
        plt.xlabel('Iters')
        plt.ylabel('Loss')
        plt.title('Iteration_%d' % example_ch)
        plt.show()


def _grad_cal_inv_pro_stable(
    self,
    layer_definitions,
    callback_plotdata,
    callback_plotdata1,
    callback_plotdata2,
    task_id,
    stop_check=None,
    callback_interval_s=0.5,
    callback_every=15,
    verify_with_surf96=True,
):
    self.task_id = task_id
    model_num = max(1, int(_get_param(self.inv_para, "model_num", 64)))
    iter_max = max(1, int(_get_param(self.inv_para, "iter_max", 100)))
    self.inv_object = str(_get_param(self.inv_para, "inv_object", "vs")).strip().lower()
    smooth_weight = float(_get_param(self.inv_para, "smooth_weight", 0.015))
    mono_weight = float(_get_param(self.inv_para, "mono_weight", 0.02))

    models = monte_carlo_sampling(
        layer_params=layer_definitions,
        n_models=model_num,
    )
    init_model = np.asarray(extract_values_from_nested(models), dtype=np.float64)
    self.init_model = init_model

    d_np_init = np.maximum(init_model[:, :, 0], 1.0e-4)
    beta_np_init = np.maximum(init_model[:, :, 1] / 1000.0, 0.05)
    rho_np_init = init_model[:, :, 2]

    def _run_on_device(run_device):
        d_cpu = torch.tensor(d_np_init, dtype=torch.float32)
        beta_cpu = torch.tensor(beta_np_init, dtype=torch.float32)
        rho_cpu = torch.tensor(rho_np_init, dtype=torch.float32)

        d_dev = d_cpu.to(run_device)
        beta_dev = beta_cpu.to(run_device)
        rho_dev = rho_cpu.to(run_device)

        c_list = self.c_list.to(run_device).unsqueeze(0).repeat(model_num, 1)
        t_list = self.t_list.to(run_device).unsqueeze(0).repeat(model_num, 1)

        layer_min, layer_max, layer_mindepth, layer_maxdepth = self._layer_bounds(layer_definitions, model_num)
        layer_min = layer_min.to(run_device)
        layer_max = torch.maximum(layer_max.to(run_device), layer_min)
        layer_mindepth = torch.maximum(layer_mindepth.to(run_device), torch.ones_like(d_dev) * 1.0e-3)
        layer_maxdepth = layer_maxdepth.to(run_device)

        lower_b = torch.clamp(float(self.vsrange[0]) * beta_dev, min=layer_min, max=layer_max)
        upper_b = torch.clamp(float(self.vsrange[1]) * beta_dev, min=lower_b, max=layer_max)

        # Prevent shallow surface layer from slipping into higher-mode roots
        if self.inv_object == "vs" and lower_b.shape[1] >= 1:
            surf_floor = 0.85 * float(np.min(self.c_obs_mps)) / 1000.0
            surf_cap = torch.minimum(torch.maximum(upper_b[:, 0] * 0.98, lower_b[:, 0]), upper_b[:, 0])
            lower_b[:, 0] = torch.clamp(
                torch.maximum(lower_b[:, 0], torch.full_like(lower_b[:, 0], surf_floor)),
                min=layer_min[:, 0],
                max=surf_cap,
            )

        orig_dev = self.device
        self.device = run_device
        try:
            d_stab, beta_stab, rho_stab = self._stabilize_initial_models(d_dev, beta_dev, rho_dev, lower_b, upper_b)
        finally:
            self.device = orig_dev

        alpha_stab, rho_stab = compute_vp_rho(beta_stab, self.initial_method)
        model = FORWARD(
            c_list,
            d_stab,
            alpha_stab,
            beta_stab,
            rho_stab,
            self.forward_para,
            self.inv_object,
            self.initial_method,
            device=run_device,
        ).to(run_device)
        model.d.data.copy_(d_stab)
        model.beta.data.copy_(beta_stab)

        optim = self.opt(model)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optim,
            T_max=iter_max,
            eta_min=max(float(self.lr) * 0.1, 1.0e-4),
        )

        # Keep GPU-resident tracking without forcing per-iteration .cpu()/.item() sync
        loss_hist = torch.full((iter_max, model_num), 10.0, device=run_device)
        best_vs_per_model = beta_stab.detach().clone()
        best_thick_per_model = d_stab.detach().clone()
        best_loss_per_model = torch.full((model_num,), float("inf"), device=run_device)

        last_cb_time = 0.0
        ran_steps = 0

        for index in range(iter_max):
            if stop_check is not None and stop_check():
                break

            optim.zero_grad(set_to_none=True)
            data_loss, _ = model(c_list, t_list)
            d_curr = model.d if self.inv_object == "vsandd" else None
            reg = _compute_reg_loss(model.beta, d_curr, self.inv_object, smooth_weight=smooth_weight, mono_weight=mono_weight)
            total_loss_vec = data_loss + reg
            total_loss = torch.mean(total_loss_vec)

            if not torch.isfinite(total_loss):
                break

            with torch.no_grad():
                cur_vs = model.beta.detach()
                cur_d = model.d.detach() if self.inv_object == "vsandd" else d_stab
                cur_loss = total_loss_vec.detach()
                improved_mask = cur_loss < best_loss_per_model
                best_loss_per_model = torch.where(improved_mask, cur_loss, best_loss_per_model)
                best_vs_per_model = torch.where(improved_mask.unsqueeze(-1), cur_vs, best_vs_per_model)
                best_thick_per_model = torch.where(improved_mask.unsqueeze(-1), cur_d, best_thick_per_model)
                loss_hist[index] = cur_loss

            total_loss.backward()
            self._sanitize_gradients(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
            optim.step()
            scheduler.step()
            self._project_parameters(model, lower_b, upper_b, layer_mindepth, layer_maxdepth)

            ran_steps = index + 1
            now = time.perf_counter()
            should_emit = (index == 0) or (
                (index + 1) % max(1, int(callback_every)) == 0
                and (now - last_cb_time) >= float(callback_interval_s)
            )
            if should_emit and index < iter_max - 1:
                best_i = int(torch.argmin(best_loss_per_model).item())
                if self.inv_object == "vsandd" and callback_plotdata2 is not None:
                    callback_plotdata2(best_thick_per_model[best_i].detach().cpu().numpy(), self.task_id)
                if callback_plotdata is not None:
                    callback_plotdata(best_vs_per_model[best_i].detach().cpu().numpy(), self.task_id)
                if callback_plotdata1 is not None:
                    callback_plotdata1(self.task_id)
                last_cb_time = now

        if ran_steps > 0:
            with torch.no_grad():
                final_data_loss, _ = model(c_list, t_list)
                final_d_curr = model.d if self.inv_object == "vsandd" else None
                final_reg = _compute_reg_loss(model.beta, final_d_curr, self.inv_object, smooth_weight=smooth_weight, mono_weight=mono_weight)
                final_loss = (final_data_loss + final_reg).detach()
                final_vs = model.beta.detach()
                final_d = model.d.detach() if self.inv_object == "vsandd" else d_stab
                final_imp = torch.isfinite(final_loss) & (final_loss < best_loss_per_model)
                best_loss_per_model = torch.where(final_imp, final_loss, best_loss_per_model)
                best_vs_per_model = torch.where(final_imp.unsqueeze(-1), final_vs, best_vs_per_model)
                best_thick_per_model = torch.where(final_imp.unsqueeze(-1), final_d, best_thick_per_model)

        if run_device.type == "cuda":
            torch.cuda.synchronize(run_device)

        losses_np = best_loss_per_model.detach().cpu().numpy()
        vs_np = best_vs_per_model.detach().cpu().numpy()
        thick_np = best_thick_per_model.detach().cpu().numpy()
        loss_hist_np = loss_hist[: max(ran_steps, 1)].detach().cpu().numpy()

        return losses_np, vs_np, thick_np, loss_hist_np, d_stab.detach().cpu(), beta_stab.detach().cpu()

    try:
        try:
            losses_np, vs_np, thick_np, loss_hist_np, d_init_t, beta_init_t = _run_on_device(self.device)
        except RuntimeError as exc:
            if self.device.type == "cuda" and "out of memory" in str(exc).lower():
                torch.cuda.empty_cache()
                cpu_dev = torch.device("cpu")
                losses_np, vs_np, thick_np, loss_hist_np, d_init_t, beta_init_t = _run_on_device(cpu_dev)
            else:
                raise
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    order = np.argsort(np.where(np.isfinite(losses_np), losses_np, np.inf))
    best_rel_idx = 0
    if verify_with_surf96 and self.inv_object == "vs" and order.size > 0:
        cand_order = order[: min(16, order.size)]
        cand_vs = vs_np[cand_order]
        cand_h = thick_np[cand_order]
        best_rel_idx, _ = _verify_candidates_surf96(
            cand_vs,
            cand_h,
            self.f_obs_hz,
            self.c_obs_mps,
            initial_method=self.initial_method,
            top_k=16,
            smooth_tie_weight=(0.05 if smooth_weight > 0.0 else 0.0),
        )
    best_idx = int(order[best_rel_idx]) if order.size > 0 else 0

    if self.inv_object == "vsandd" and callback_plotdata2 is not None:
        callback_plotdata2(thick_np[best_idx], self.task_id)
    if callback_plotdata is not None:
        callback_plotdata(vs_np[best_idx], self.task_id)
    if callback_plotdata1 is not None:
        callback_plotdata1(self.task_id)

    final_vs_tensor = torch.tensor(vs_np, dtype=torch.float32)
    inv_vp, inv_rho = compute_vp_rho(final_vs_tensor, self.initial_method)

    self.d = d_init_t
    self.beta = beta_init_t
    self.alpha = compute_vp_rho(beta_init_t, self.initial_method)[0]
    self.rho = compute_vp_rho(beta_init_t, self.initial_method)[1]

    self.inv_model = {
        "thick": thick_np.tolist(),
        "vp": inv_vp.numpy().tolist(),
        "vs": vs_np.tolist(),
        "rho": inv_rho.numpy().tolist(),
        "best_idx": best_idx,
        "best_vs": vs_np[best_idx].tolist(),
        "best_thick": thick_np[best_idx].tolist(),
    }
    self.inv_process = {
        "iter_vs": [vs_np.tolist()],
        "iter_thick": [thick_np.tolist()],
        "loss": loss_hist_np.tolist(),
        "best_loss": losses_np.tolist(),
    }


grad_cal.inv_pro = _grad_cal_inv_pro_stable


def invert_subarrays_ad_batch(
    inv_para,
    targets_list,
    layer_defs_list,
    task_ids=None,
    device=None,
    max_batch_models=2048,
    n_freq=24,
    callback_plotdata=None,
    callback_plotdata1=None,
    callback_plotdata2=None,
    progress_callback=None,
    finished_callback=None,
    stop_check=None,
    callback_interval_s=0.5,
):
    """Simultaneously invert multiple subarrays x M MC models in batched GPU/CPU tensor chunks.

    Designed for responsiveness and stability:
    - Automatically sizes subarray chunks by `max_batch_models` and free VRAM.
    - Retries on halved chunk or CPU if CUDA hits out-of-memory.
    - Respects `stop_check()` between iterations/chunks and throttles UI callbacks.
    """
    n_tasks = len(targets_list)
    if n_tasks == 0:
        return {}

    if task_ids is None:
        task_ids = list(range(n_tasks))

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif not isinstance(device, torch.device):
        device = torch.device(device)

    model_num = max(1, int(_get_param(inv_para, "model_num", 64)))
    iter_max = max(1, int(_get_param(inv_para, "iter_max", 100)))
    lr = float(_get_param(inv_para, "lr", 0.015))
    vsrange = _get_param(inv_para, "vsrange", [0.65, 1.55])
    initial_method = _get_param(inv_para, "inittal_method", "Brocher")
    inv_object = str(_get_param(inv_para, "inv_object", "vs")).strip().lower()
    opt_name = str(_get_param(inv_para, "optimizer", "Adam")).strip()
    smooth_weight = float(_get_param(inv_para, "smooth_weight", 0.015))
    mono_weight = float(_get_param(inv_para, "mono_weight", 0.02))
    det_scale = 1.0e5

    # Group by identical layer count (nearly always all subarrays fall in 1 group)
    groups = {}
    for pos in range(n_tasks):
        n_lay = len(layer_defs_list[pos])
        groups.setdefault(n_lay, []).append(pos)

    results = {}
    completed_count = 0
    last_prog_ts = 0.0

    def _run_chunk(chunk_positions, n_lay, run_device):
        k_sub = len(chunk_positions)
        B = k_sub * model_num
        f_obs_list = []
        c_obs_list = []
        c_res_arr = np.zeros((k_sub, n_freq), dtype=np.float32)
        f_res_arr = np.zeros((k_sub, n_freq), dtype=np.float32)
        beta0_np = np.zeros((B, n_lay), dtype=np.float32)
        d0_np = np.zeros((B, n_lay), dtype=np.float32)
        lb_vs_np = np.zeros((B, n_lay), dtype=np.float32)
        ub_vs_np = np.zeros((B, n_lay), dtype=np.float32)
        lb_d_np = np.zeros((B, n_lay), dtype=np.float32)
        ub_d_np = np.zeros((B, n_lay), dtype=np.float32)

        for local_i, pos in enumerate(chunk_positions):
            c_mps, f_hz = _extract_cf_arrays(targets_list[pos])
            f_obs_list.append(f_hz)
            c_obs_list.append(c_mps)
            c_r, f_r = _resample_logf_cf(c_mps, f_hz, n_points=n_freq)
            c_res_arr[local_i] = (c_r / 1000.0).astype(np.float32)
            f_res_arr[local_i] = f_r.astype(np.float32)

            ld = layer_defs_list[pos]
            mc = np.asarray(
                extract_values_from_nested(monte_carlo_sampling(layer_params=ld, n_models=model_num)),
                dtype=np.float64,
            )
            d_mc = np.maximum(mc[:, :, 0], 1.0e-4)
            vs_mc = np.maximum(mc[:, :, 1] / 1000.0, 0.05)

            vs_min_l = np.array([max(float(l["vs"][0]) / 1000.0, 0.02) for l in ld], dtype=np.float64)
            vs_max_l = np.array([max(float(l["vs"][1]) / 1000.0, vs_min_l[j]) for j, l in enumerate(ld)], dtype=np.float64)
            d_min_l = np.array([max(float(l["d"][0]), 1.0e-3) for l in ld], dtype=np.float64)
            d_max_l = np.array([max(float(l["d"][1]), d_min_l[j]) for j, l in enumerate(ld)], dtype=np.float64)

            lb_m = np.clip(float(vsrange[0]) * vs_mc, vs_min_l[None, :], vs_max_l[None, :])
            ub_m = np.clip(float(vsrange[1]) * vs_mc, lb_m, vs_max_l[None, :])
            if inv_object == "vs" and n_lay >= 1:
                surf_floor = 0.85 * float(np.min(c_mps)) / 1000.0
                surf_cap = np.minimum(np.maximum(ub_m[:, 0] * 0.98, lb_m[:, 0]), ub_m[:, 0])
                lb_m[:, 0] = np.clip(np.maximum(lb_m[:, 0], surf_floor), vs_min_l[0], surf_cap)

            # Stabilize initial models gently against strong non-physical drops
            if n_lay > 2:
                vs_mc[:, 1:-1] = 0.25 * vs_mc[:, :-2] + 0.50 * vs_mc[:, 1:-1] + 0.25 * vs_mc[:, 2:]
            for j in range(1, n_lay):
                vs_mc[:, j] = np.clip(vs_mc[:, j], vs_mc[:, j - 1] * 0.90, vs_mc[:, j - 1] * 1.45)
            vs_mc = np.clip(vs_mc, lb_m, ub_m)

            sl = slice(local_i * model_num, (local_i + 1) * model_num)
            beta0_np[sl] = vs_mc.astype(np.float32)
            d0_np[sl] = d_mc.astype(np.float32)
            lb_vs_np[sl] = lb_m.astype(np.float32)
            ub_vs_np[sl] = ub_m.astype(np.float32)
            lb_d_np[sl] = d_min_l[None, :].astype(np.float32)
            ub_d_np[sl] = d_max_l[None, :].astype(np.float32)

        c_b = torch.tensor(np.repeat(c_res_arr, model_num, axis=0), dtype=torch.float32, device=run_device)
        t_b = torch.tensor(np.repeat(1.0 / np.maximum(f_res_arr, 1e-4), model_num, axis=0), dtype=torch.float32, device=run_device)
        d_b = torch.tensor(d0_np, dtype=torch.float32, device=run_device)
        lb_vs_t = torch.tensor(lb_vs_np, dtype=torch.float32, device=run_device)
        ub_vs_t = torch.tensor(ub_vs_np, dtype=torch.float32, device=run_device)
        lb_d_t = torch.tensor(lb_d_np, dtype=torch.float32, device=run_device)
        ub_d_t = torch.tensor(ub_d_np, dtype=torch.float32, device=run_device)

        beta = torch.nn.Parameter(torch.tensor(beta0_np, dtype=torch.float32, device=run_device))
        params = [beta]
        if inv_object == "vsandd":
            d_param = torch.nn.Parameter(d_b.clone())
            params.append(d_param)
        else:
            d_param = d_b

        if opt_name == "AdamW":
            optim = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4, betas=(0.9, 0.98))
        elif opt_name == "SGD":
            optim = torch.optim.SGD(params, lr=lr, momentum=0.85, nesterov=True)
        else:
            optim = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.98))

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optim,
            T_max=iter_max,
            eta_min=max(lr * 0.1, 1.0e-4),
        )

        best_loss = torch.full((B,), float("inf"), device=run_device)
        best_vs = beta.detach().clone()
        best_d = d_param.detach().clone()
        ran_steps = 0

        for index in range(iter_max):
            if stop_check is not None and stop_check():
                break
            optim.zero_grad(set_to_none=True)
            alpha_p, rho_p = compute_vp_rho(beta, initial_method)
            F = _dltar_vector_fast(c_b, t_b, d_param, alpha_p, beta, rho_p, 2, -1, device=run_device, normalize=True)
            dloss = torch.mean(torch.log1p(det_scale * torch.abs(F)), dim=1)
            reg = _compute_reg_loss(
                beta, d_param if inv_object == "vsandd" else None, inv_object,
                smooth_weight=smooth_weight, mono_weight=mono_weight
            )
            total_vec = dloss + reg
            total = torch.mean(total_vec)
            if not torch.isfinite(total):
                break

            with torch.no_grad():
                cur_loss = total_vec.detach()
                imp = cur_loss < best_loss
                best_loss = torch.where(imp, cur_loss, best_loss)
                best_vs = torch.where(imp.unsqueeze(-1), beta.detach(), best_vs)
                best_d = torch.where(imp.unsqueeze(-1), d_param.detach(), best_d)

            total.backward()
            for p_item in params:
                if p_item.grad is not None:
                    p_item.grad.data = torch.nan_to_num(p_item.grad.data, nan=0.0, posinf=0.0, neginf=0.0)
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.5)
            optim.step()
            scheduler.step()

            with torch.no_grad():
                _project_vs_layers(beta.data, lb_vs_t, ub_vs_t, inv_object)
                if inv_object == "vsandd":
                    d_param.data = torch.nan_to_num(d_param.data, nan=0.0, posinf=0.0, neginf=0.0).clamp_(lb_d_t, ub_d_t)

            ran_steps = index + 1

        if ran_steps > 0:
            with torch.no_grad():
                alpha_p, rho_p = compute_vp_rho(beta, initial_method)
                F = _dltar_vector_fast(c_b, t_b, d_param, alpha_p, beta, rho_p, 2, -1, device=run_device, normalize=True)
                dloss = torch.mean(torch.log1p(det_scale * torch.abs(F)), dim=1)
                reg = _compute_reg_loss(
                    beta, d_param if inv_object == "vsandd" else None, inv_object,
                    smooth_weight=smooth_weight, mono_weight=mono_weight
                )
                final_loss = (dloss + reg).detach()
                final_imp = torch.isfinite(final_loss) & (final_loss < best_loss)
                best_loss = torch.where(final_imp, final_loss, best_loss)
                best_vs = torch.where(final_imp.unsqueeze(-1), beta.detach(), best_vs)
                best_d = torch.where(final_imp.unsqueeze(-1), d_param.detach(), best_d)

        if run_device.type == "cuda":
            torch.cuda.synchronize(run_device)

        scores_mat = best_loss.view(k_sub, model_num).detach().cpu().numpy()
        vs_mat = best_vs.view(k_sub, model_num, n_lay).detach().cpu().numpy()
        d_mat = best_d.view(k_sub, model_num, n_lay).detach().cpu().numpy()

        chunk_res = {}
        for local_i, pos in enumerate(chunk_positions):
            tid = task_ids[pos]
            s_row = np.where(np.isfinite(scores_mat[local_i]), scores_mat[local_i], np.inf)
            order = np.argsort(s_row)
            rel_idx = 0
            if inv_object == "vs" and order.size > 0:
                cand_order = order[: min(16, order.size)]
                cands = vs_mat[local_i, cand_order]
                cand_h = d_mat[local_i, cand_order]
                rel_idx, _ = _verify_candidates_surf96(
                    cands,
                    cand_h,
                    f_obs_list[local_i],
                    c_obs_list[local_i],
                    initial_method=initial_method,
                    top_k=16,
                    smooth_tie_weight=(0.05 if smooth_weight > 0.0 else 0.0),
                )
            b_idx = int(order[rel_idx])
            chunk_res[pos] = {
                "task_id": tid,
                "vs": vs_mat[local_i, b_idx],
                "thick": d_mat[local_i, b_idx],
                "loss": float(s_row[b_idx]),
            }
        return chunk_res

    for n_lay, pos_list in groups.items():
        if stop_check is not None and stop_check():
            break

        eff_max_models = max(model_num, int(max_batch_models))
        if device.type == "cuda":
            try:
                free_bytes, _ = torch.cuda.mem_get_info(device)
                if free_bytes < 1.5 * (1024 ** 3):
                    eff_max_models = min(eff_max_models, max(model_num, 512))
            except Exception:
                pass
        sub_per_chunk = max(1, eff_max_models // model_num)

        idx_cursor = 0
        while idx_cursor < len(pos_list):
            if stop_check is not None and stop_check():
                break
            chunk = pos_list[idx_cursor : idx_cursor + sub_per_chunk]
            run_dev = device
            chunk_out = None
            while chunk_out is None:
                try:
                    chunk_out = _run_chunk(chunk, n_lay, run_dev)
                except RuntimeError as exc:
                    if run_dev.type == "cuda" and "out of memory" in str(exc).lower():
                        torch.cuda.empty_cache()
                        if len(chunk) > 1:
                            sub_per_chunk = max(1, len(chunk) // 2)
                            chunk = pos_list[idx_cursor : idx_cursor + sub_per_chunk]
                        else:
                            run_dev = torch.device("cpu")
                    else:
                        raise
                finally:
                    if run_dev.type == "cuda":
                        torch.cuda.empty_cache()

            for pos in chunk:
                item = chunk_out[pos]
                results[pos] = item
                tid = item["task_id"]
                if inv_object == "vsandd" and callback_plotdata2 is not None:
                    callback_plotdata2(item["thick"], tid)
                if callback_plotdata is not None:
                    callback_plotdata(item["vs"], tid)
                if callback_plotdata1 is not None:
                    callback_plotdata1(tid)
                if finished_callback is not None:
                    finished_callback(tid)
                completed_count += 1
                now = time.perf_counter()
                if progress_callback is not None and ((now - last_prog_ts) >= float(callback_interval_s) or completed_count == n_tasks):
                    progress_callback(tid)
                    last_prog_ts = now

            idx_cursor += len(chunk)

    return results


def Forward_t(self):
    alpha = numpy2tensor(list2numpy(velocity_model[:, 1])).to('cpu')
    d = velocity_model[:, 0]
    beta = velocity_model[:, 2]
    rho = velocity_model[:, 3]
    t = np.logspace(0.0, 3.0, 100)
    result = [[t[i] for i in range(100)] for num in range(100, 1001)]
    ttt = np.array(result)
    result = [[i for i in range(100, 1001)] for num in range(1, 101)]
    tt = np.array(result)
    ttt = ttt.reshape(100 * 901)
    ttt.sort()
    tt = tt / 100
    tt = tt / 2
    tt = tt / 2 + 3
    tt = tt.reshape(90100)
    d = np.expand_dims(d, axis=0)
    rho = np.expand_dims(rho, axis=0)
    tt = np.expand_dims(tt, axis=0)
    ttt = np.expand_dims(ttt, axis=0)
    A = dltar4_vector(tt, ttt, d, alpha, beta, rho, llw=0, device="cpu")
    A1 = A.reshape(100, 901)
    A1 = np.array(A1)
    A1[A1 < 0] = -1
    A1[A1 > 0] = 1
    vel_tick = np.arange(A1.shape[1]) * 0.0025 + 2.75
    Period_tick = np.arange(A1.shape[0])
    Period_tick_int = np.linspace(0, Period_tick[-1] - 0.01, 1801)
    vel_tick_int = np.linspace(vel_tick[0], vel_tick[-1] - 0.01, 1801)
    func = interp2d(Period_tick, vel_tick, A1.transpose(), kind='cubic')
    A11 = func(Period_tick_int, vel_tick_int)
    plt.pcolormesh(Period_tick_int, vel_tick_int, A11, cmap='jet')
    plt.ylabel('Phase Vel(km/s)')
    plt.xlabel('Period(s)')
    plt.title('DispCurve')
    plt.show()
