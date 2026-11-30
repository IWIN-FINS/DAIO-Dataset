"""Evaluate a DAIO-family or ablation checkpoint on one DAIO Dataset test record."""
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset_index import test_path


def evaluate(checkpoint, number, device, target, config):
    from rovio_ablation.config import load_config
    torch.set_num_threads(4)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if load_config(config)["model"]["modalities"] != ckpt["config"]["model"].get("modalities", ["rpm", "accel_xy", "gyro_z", "depth"]):
        raise ValueError("The experiment modalities must match the checkpoint.")
    cfg=ckpt['config']
    if 'modalities' in cfg['model']:
        from rovio_ablation.model import build_model
        from rovio_ablation.data import V20WindowDataset
        keys=cfg['model']['modalities']
    else:
        from rovio_training.model import build_model
        from rovio_training.data import V20WindowDataset
        keys=('rpm','accel_xy','gyro_z','depth')
    dataset=V20WindowDataset([test_path(number)],cfg,ckpt['normalizer'])
    model=build_model(cfg).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    rows=[]
    with torch.inference_mode():
        for batch in DataLoader(dataset,batch_size=128,shuffle=False):
            means,log_std=model(*(batch[key].to(device) for key in keys))
            rows.append(np.column_stack([batch['time'].numpy(),means.cpu().numpy(),log_std.exp().cpu().numpy(),batch['target'].numpy()]))
    target.parent.mkdir(parents=True,exist_ok=True)
    np.savetxt(target,np.vstack(rows),delimiter=',',fmt='%.17g',comments='',
               header='time_s,vx,vy,yaw_rate,std_vx,std_vy,std_yaw_rate,gt_vx,gt_vy,gt_yaw_rate')
    print(f'{len(dataset)} network samples -> {target}')
