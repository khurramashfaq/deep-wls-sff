import torch
import torch.nn.functional as F
import torch.nn as nn

def zscore_per_sample(x, eps=1e-7):
    mean = x.mean(dim=(1, 2, 3, 4), keepdim=True)
    std = x.std(dim=(1, 2, 3, 4), keepdim=True)
    return (x - mean) / (std + eps)


class WLS3D_Loss(nn.Module):
    def __init__(self):
        super().__init__()
        self.consistency = nn.MSELoss()
        self.smoothness = smoothness_loss()


    def forward(self, comp_vol, target_vol, guidance_vol, sigma_intensity, lambda_wls):

        z_comp_vol = zscore_per_sample(comp_vol)
        z_target_vol = zscore_per_sample(target_vol)
        z_guidance_vol = zscore_per_sample(guidance_vol)

        loss1 = self.consistency(z_comp_vol, z_target_vol)
        loss2 = self.smoothness(z_comp_vol, z_guidance_vol, sigma_intensity)

        return loss1 + lambda_wls * loss2



class smoothness_loss(nn.Module):
    def __init__(self):
        super().__init__()

    def compute_guidance_weight(self, guidance_vol,sigma_intensity):
        g = guidance_vol.permute(0, 2, 1, 3, 4)
        B, C, S, H, W = g.shape


        pad_s = F.pad(g, (0, 0, 0, 0, 1, 1), mode='replicate')
        neigh_s = pad_s[:, :, 2:S + 2, :, :]


        pad_h = F.pad(g, (0, 0, 1, 1, 0, 0), mode='replicate')
        neigh_h = pad_h[:, :, :, 2:H + 2, :]


        pad_w = F.pad(g, (1, 1, 0, 0, 0, 0), mode='replicate')
        neigh_w = pad_w[:, :, :, :, 2:W + 2]

        iw_s = torch.exp(- (g - neigh_s).pow(2) / (2 * sigma_intensity ** 2))
        iw_h = torch.exp(- (g - neigh_h).pow(2) / (2 * sigma_intensity ** 2))
        iw_w = torch.exp(- (g - neigh_w).pow(2) / (2 * sigma_intensity ** 2))


        gw = torch.stack([iw_s, iw_h, iw_w], dim=1)

        return gw.permute(0, 1, 3, 2, 4, 5)

    def compute_difference(self, comp_vol):

        v = comp_vol.permute(0, 2, 1, 3, 4)


        pad_s = F.pad(v, (0, 0, 0, 0, 0, 1), mode='replicate')
        neigh_s = pad_s[:, :, 1:, :, :]

        pad_h = F.pad(v, (0, 0, 0, 1, 0, 0), mode='replicate')
        neigh_h = pad_h[:, :, :, 1:, :]

        pad_w = F.pad(v, (0, 1, 0, 0, 0, 0), mode='replicate')
        neigh_w = pad_w[:, :, :, :, 1:]


        w_s = (v - neigh_s).square()
        w_h = (v - neigh_h).square()
        w_w = (v - neigh_w).square()


        dw = torch.stack([w_s, w_h, w_w], dim=1)

        return dw.permute(0, 1, 3, 2, 4, 5)



    def forward(self, comp_vol, guidance_vol,sigma_intensity):
        gw = self.compute_guidance_weight(guidance_vol, sigma_intensity)
        dw = self.compute_difference(comp_vol)
        return (dw * gw).mean()

