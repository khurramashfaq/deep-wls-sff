import os
import torch
from tqdm import tqdm
import logging
import matplotlib.pyplot as plt
from datareader.FT import FT
from torch.utils.data import DataLoader
from loss.Loss_MSE import Loss_MSE
from utils.metric_utils import compute_sample_metrics, save_metrics_to_csv
from model.ED3D import ED3D
from config import get_config
from model.FVML_Box import FVML_Box
from loss.WLS3D_Loss import WLS3D_Loss

torch.backends.cudnn.benchmark = True

def train_and_test_model(cfg):

    experiment_dir = f'test_results/{cfg.experiment_name}'
    os.makedirs(experiment_dir, exist_ok=True)

    loss_log = os.path.join(experiment_dir, f"Loss_{cfg.experiment_name}.csv")
    with open(loss_log, 'w') as f:
        f.write("Epoch,MeanLoss,LossMSE,LossWLS3D\n")

    log_file_path = os.path.join(experiment_dir, f"Log_{cfg.experiment_name}.log")
    logging.getLogger().handlers = []
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file_path, mode="w"),
            logging.StreamHandler()
        ])

    train_loader = DataLoader(FT(cfg.data_path, 'train', crop_size=cfg.crop_size), batch_size=cfg.batch_size, shuffle=True, num_workers=8, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    test_loader = DataLoader(FT(cfg.data_path, 'test'), batch_size=1, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=2)

    WLS3D_loss = WLS3D_Loss()

    model = ED3D(cfg)

    logging.info(f"Model Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    if cfg.restore_ckpt:
        checkpoint = torch.load(cfg.restore_ckpt, map_location=cfg.device)
        model.load_state_dict(checkpoint, strict=True)
        logging.info(f"Done loading checkpoint")

    model = model.to(cfg.device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, eps=1e-8)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cfg.lr, steps_per_epoch=len(train_loader), epochs=cfg.epochs, pct_start=0.05, cycle_momentum=False, anneal_strategy="linear")

    best_loss = float('inf')

    for epoch in range(cfg.epochs):
        model.train()
        running_loss = running_loss1 = running_loss2 =  0.0
        pbar = tqdm(enumerate(train_loader), desc=f'Epoch {epoch + 1}/{cfg.epochs}', total=len(train_loader))
        for batch_idx, (focal_stack, _, depth_gt) in pbar:
            optimizer.zero_grad(set_to_none=True)

            focal_stack = focal_stack.to(cfg.device, non_blocking=True)
            depth_gt = depth_gt.to(cfg.device, non_blocking=True)

            fs_grey = (0.2989 * focal_stack[:, :, 0:1] + 0.5870 * focal_stack[:, :, 1:2] + 0.1140 * focal_stack[:, :,2:3]).detach()

            fvml = FVML_Box(focal_stack).detach()
            depth, fv_model = model(focal_stack)

            loss_mse = 0.5 * Loss_MSE(depth, depth_gt)
            loss_wls3d = 0.5 * (WLS3D_loss(fv_model, fvml, fs_grey, sigma_intensity=0.5, lambda_wls=1.0))

            loss = loss_mse + loss_wls3d

            running_loss += loss.item()
            running_loss1 += loss_mse.item()
            running_loss2 += loss_wls3d.item()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            pbar.set_postfix({
                'MeanLoss': f'{running_loss / (batch_idx + 1):.4f}',
                'LossMSE': f'{running_loss1 / (batch_idx + 1):.4f}',
                'LossWLS3D': f'{running_loss2 / (batch_idx + 1):.4f}',
            })

        m_loss, m_l1, m_l2 = running_loss / len(train_loader), running_loss1 / len(train_loader), running_loss2 / len(train_loader)

        with open(loss_log, 'a') as f:
             f.write(f"{epoch + 1},{m_loss:.6f},{m_l1:.6f},{m_l2:.6f}\n")
        grad_norms = [param.grad.norm(2).item() for param in model.parameters() if param.grad is not None]

        logging.info( "Epoch %d, LR: %.6f, MaxGradNorm: %.5f, MeanLoss: %.5f, LossMSE: %.5f, LossWLS3D: %.5f", epoch + 1,optimizer.param_groups[0]['lr'], max(grad_norms), m_loss, m_l1, m_l2)

        if epoch % (10) == 0:
            logging.info(f"Saving depth maps for epoch {epoch}")
            save_test_depths(model, test_loader, epoch, cfg)
            output_dir = f'test_results/{cfg.experiment_name}/Ep_{epoch}'
            last_epoch_model_path = f'{output_dir}/{cfg.experiment_name}_Ep_{epoch}.pth'
            torch.save(model.state_dict(), last_epoch_model_path)

        if m_loss < best_loss:
            best_loss = m_loss
            best_model_path = f'{experiment_dir}/{cfg.experiment_name}_best_model.pth'
            torch.save(model.state_dict(), best_model_path)

        if epoch+1 == cfg.epochs:
            logging.info(f"Saving depth maps for best model")
            model.load_state_dict(torch.load(best_model_path, map_location=cfg.device))
            save_test_depths(model, test_loader, 'best', cfg)


def save_test_depths(model, test_loader, epoch, cfg):
    model.eval()
    all_metrics = []
    output_dir = f'test_results/{cfg.experiment_name}/Ep_{epoch}'
    os.makedirs(output_dir, exist_ok=True)
    with torch.no_grad():
        for i, (focal_stack, _, depth_gt) in enumerate(test_loader):
            focal_stack = focal_stack.to(cfg.device)
            depth_gt = depth_gt.to(cfg.device)

            depth_map, _ = model(focal_stack)

            metrics = compute_sample_metrics(depth_map, depth_gt)
            all_metrics.extend(metrics)

            plt.imsave(f'{output_dir}/depth_computed_{i}.png', depth_map.squeeze().cpu().numpy(), cmap='viridis')

        save_metrics_to_csv(all_metrics, output_dir, cfg.experiment_name)



if __name__ == '__main__':
    config_args = get_config('FT')
    config_args.experiment_name = input("Enter name for this experiment: ")
    train_and_test_model(config_args)
