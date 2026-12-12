import torch.utils.data
from model.model_utils.submodule import *
from model.model_utils.featExactor2 import FeatExactor

# Parts of the code are adapted from Deep Depth from Focus with Differential Focus Volume (CVPR 2022): https://github.com/fuy34/DFV

class ED3D(nn.Module):
    """Encoder Decoder 3D"""
    def __init__(self, args):
        super(ED3D, self).__init__()

        self.args = args
        self.feature_extraction = FeatExactor(pretrained=True)

        self.decoder3 = decoderBlock(2, 32, 32, stride=(1, 1, 1), up=False, nstride=1)
        self.decoder4 = decoderBlock(2, 64, 32,  up=True)
        self.decoder5 = decoderBlock(2, 128, 64, up=True, pool=True)
        self.decoder6 = decoderBlock(2, 128, 128, up=True, pool=True)

        self.depth_enhancement_module = Depth_Enhancement_Module()


    def forward(self, stack):

        B, S, C, H, W = stack.shape

        mean_image = stack.mean(dim=1)

        input_stack = stack.reshape(B * S, C, H, W)

        conv4, conv3, conv2, conv1  = self.feature_extraction(input_stack)

        vol4, vol3, vol2, vol1  = conv4.reshape(B, S, -1, H // 32, W // 32).permute(0, 2, 1, 3, 4), \
                                 conv3.reshape(B, S, -1, H // 16, W // 16).permute(0, 2, 1, 3, 4),\
                                 conv2.reshape(B, S, -1, H // 8, W // 8).permute(0, 2, 1, 3, 4),\
                                 conv1.reshape(B, S, -1, H // 4, W // 4).permute(0, 2, 1, 3, 4)

        feat6_2x, cost6 = self.decoder6(vol4)
        feat5 = torch.cat((feat6_2x, vol3), dim=1)
        feat5_2x, cost5 = self.decoder5(feat5)
        feat4 = torch.cat((feat5_2x, vol2), dim=1)

        feat4_2x, cost4 = self.decoder4(feat4)
        feat3 = torch.cat((feat4_2x, vol1), dim=1)
        _, cost3 = self.decoder3(feat3)

        fv1 = F.interpolate((cost3).unsqueeze(1), [S, H, W], mode='trilinear').squeeze(1)
        fv2 = F.interpolate((cost4).unsqueeze(1), [S, H, W], mode='trilinear').squeeze(1)
        fv3 = F.interpolate((cost5).unsqueeze(1), [S, H, W], mode='trilinear').squeeze(1)
        fv4 = F.interpolate((cost6).unsqueeze(1), [S, H, W], mode='trilinear').squeeze(1)

        fv_fused = fv1 + fv2 + fv3 + fv4
        prob = F.softmax(fv_fused, dim=1)

        if self.args.d_layers.dim() == 1:
            d = self.args.d_layers.view(1, S, 1, 1).to(device=fv1.device, dtype=fv1.dtype)
        elif self.args.d_layers.dim() == 2:
            d = self.args.d_layers.view(B, S, 1, 1).to(device=fv1.device, dtype=fv1.dtype)

        depth_map = (prob * d).sum(dim=1, keepdim=True)
        enhanced_depth = self.depth_enhancement_module(mean_image,depth_map)

        return enhanced_depth,fv_fused.unsqueeze(2)


class Depth_Enhancement_Module(nn.Module):
    def __init__(self):
        super().__init__()

        self.first_layer = nn.Conv2d(2, 64, kernel_size=3, stride=1, padding=1)

        layers = []
        for _ in range(10):
            layers.extend((nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1), nn.LeakyReLU(0.1)))

        self.feature_block = nn.Sequential(*layers)
        self.final_layer = nn.Conv2d(64, 2, kernel_size=3, stride=1, padding=1)


    def forward(self, rgb, depth):

        gray = 0.2989 * rgb[:, 0:1, :, :] + 0.5870 * rgb[:, 1:2, :, :] + 0.1140 * rgb[:, 2:3, :, :]

        combined = torch.cat((gray, depth), dim=1)
        param = F.leaky_relu(self.first_layer(combined), 0.1)
        residual = param
        param = self.feature_block(param)
        param = param + residual
        param = self.final_layer(param)

        alpha, beta = param[:, :1, :, :], param[:, 1:, :, :]
        delta_depth = alpha * gray + beta
        enhanced_depth = depth + delta_depth
        return enhanced_depth



