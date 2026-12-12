import torch
import torch.nn as nn

def Loss_MSE(pred_depth, gt_depth):

    eps = 1e-8

    pred_depth = torch.nan_to_num(pred_depth, nan=eps,posinf=eps, neginf=-eps)
    gt_depth   = torch.nan_to_num(gt_depth,   nan=eps,posinf=eps, neginf=-eps)


    return nn.functional.mse_loss(pred_depth, gt_depth)



