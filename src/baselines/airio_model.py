"""AirIO model construction and training-set IMU normalization."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "airio_3d_recovery"))
import common
import data
import trainer

BASE = common.CANDIDATES[1]


def fit_scaling():
    total = np.zeros(6)
    square = np.zeros(6)
    count = 0
    sources = []
    for path in common.c.split_paths()['train']:
        r = common.c.load_runtime(path)
        vals = np.column_stack([r['acc'], r['gyro']]).astype(float)
        total += vals.sum(0)
        square += (vals ** 2).sum(0)
        count += len(vals)
        sources.append(str(path))
    mean = total / count
    scale = np.sqrt(square / count - mean**2)
    assert np.isfinite(scale).all() and min(scale) > 1e-5
    return dict(samples=count, sources=sources, mean=mean.tolist(), scale=scale.tolist())


def tilt_vector(r):
    # Shortest rotation that takes the body gravity direction back to world up.
    theta = r.norm(dim=-1, keepdim=True)
    up = torch.zeros_like(r)
    up[..., 2] = 1
    cross = torch.linalg.cross(r, up)
    body_up = up - cross * torch.sinc(theta / torch.pi) + torch.linalg.cross(r, cross) * (.5 * torch.sinc(theta / (2 * torch.pi)).square())
    axis = torch.linalg.cross(body_up, up)
    sine = axis.norm(dim=-1, keepdim=True)
    return axis * (torch.atan2(sine, body_up[..., 2:3]) / sine.clamp_min(1e-12))


def moving_average(a):
    x = a.transpose(1, 2)
    return F.avg_pool1d(F.pad(x, (19, 0), mode='replicate'), 20, stride=1).transpose(1, 2)


def make_model(spec, seed, device):
    net = common.model(spec, seed, device)
    mode = spec['arm']
    if mode == 'imu_scaling':
        net.register_buffer('imu_mean', torch.tensor(spec['mean'], device=device))
        net.register_buffer('imu_scale', torch.tensor(spec['scale'], device=device))
        def hook(module, args):
            d, r = args
            x = (torch.cat([d['acc'], d['gyro']], -1) - module.imu_mean) / module.imu_scale
            return dict(acc=x[..., :3], gyro=x[..., 3:]), r
        net.register_forward_pre_hook(hook)
    elif mode == 'causal_average':
        net.register_forward_pre_hook(lambda m, args: ({k: moving_average(v) for k,v in args[0].items()}, args[1]))
    elif mode == 'tilt_only':
        net.register_forward_pre_hook(lambda m, args: (args[0], tilt_vector(args[1])))
    elif mode == 'encoder_dropout':
        for m in net.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = 0.
    return net
