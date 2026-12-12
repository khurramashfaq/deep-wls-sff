import torch
import torch.nn.functional as F

def FVML_Box(focal_stack):
    grayscale_weights = torch.tensor([0.2989, 0.5870, 0.1140], dtype=torch.float32, device=focal_stack.device)
    h1 = torch.tensor([[0.,0.,0.],[0.5,-1.,0.5],[0.,0.,0.]], dtype=torch.float32, device=focal_stack.device)[None,None]
    h2 = torch.tensor([[0.,0.5,0.],[0.,-1.,0.],[0.,0.5,0.]], dtype=torch.float32, device=focal_stack.device)[None,None]

    box_kernel = torch.ones((1, 1, 5, 5), dtype=torch.float32, device=focal_stack.device) / 25.0

    B, S, C, H, W = focal_stack.shape
    fv = torch.zeros((B, S, 1, H, W), dtype=torch.float32, device=focal_stack.device)

    for s in range(S):
        img = focal_stack[:, s]
        img_gray = (img * grayscale_weights[None,:,None,None]).sum(1, keepdim=True)
        Ixx = F.conv2d(img_gray, h1, padding=1)
        Iyy = F.conv2d(img_gray, h2, padding=1)
        focus= (Ixx.abs() + Iyy.abs())

        fv_smooth = F.conv2d(focus, box_kernel, padding=2)
        fv[:, s, 0] = fv_smooth.squeeze(1)


    return fv
