"""PSNR loss, identical to the official NAFNet implementation.

Official: basicsr/models/losses/losses.py :: PSNRLoss
    loss = loss_weight * (10 / ln(10)) * mean_i log( mean_{c,h,w} (pred - gt)^2 + 1e-8 )
Pred / gt are expected in [0, 1].
"""

import math
import torch
import torch.nn as nn


class PSNRLoss(nn.Module):
    def __init__(self, loss_weight=1.0):
        super().__init__()
        self.loss_weight = loss_weight
        self.scale = 10.0 / math.log(10.0)

    def forward(self, pred, target):
        assert pred.dim() == 4 and pred.shape == target.shape
        mse = ((pred - target) ** 2).mean(dim=(1, 2, 3))
        return self.loss_weight * self.scale * torch.log(mse + 1e-8).mean()
