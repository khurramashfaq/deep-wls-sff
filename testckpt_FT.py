import os
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader
from datareader.FT import FT
from utils.metric_utils import compute_sample_metrics, save_metrics_to_csv
from model.ED3D import ED3D
from config import get_config

def test_from_checkpoint(cfg, ckpt_path):

    test_loader = DataLoader(FT(cfg.data_path, 'test'), batch_size=1, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=2)

    model = ED3D(cfg)
    model.load_state_dict(torch.load(ckpt_path, map_location=cfg.device), strict=True)
    model = model.to(cfg.device)
    model.eval()

    all_metrics = []
    output_dir = f'Results_ckpt/{cfg.experiment_name}'
    os.makedirs(output_dir, exist_ok=True)

    with torch.no_grad():
        for i, (focal_stack, _, depth_gt) in tqdm(enumerate(test_loader), total=len(test_loader)):
            focal_stack = focal_stack.to(cfg.device)
            depth_gt = depth_gt.to(cfg.device)

            depth_map, _ = model(focal_stack)

            metrics = compute_sample_metrics(depth_map, depth_gt)
            all_metrics.extend(metrics)

            plt.imsave(f'{output_dir}/depth_computed_{i}.png', depth_map.squeeze().cpu().numpy(), cmap='viridis')

    save_metrics_to_csv(all_metrics, output_dir, cfg.experiment_name)


if __name__ == '__main__':
    cfg = get_config('FT')
    cfg.experiment_name = 'test_FT'
    ckpt_path = './checkpoint/ckpt_FT.pth'
    test_from_checkpoint(cfg, ckpt_path)