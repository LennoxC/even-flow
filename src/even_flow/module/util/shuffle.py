import torch
import torch.nn as nn
import torch.nn.functional as F

class SpaceToDepth(nn.Module):          # works on 4D or 5D (B,C,T,H,W)
    def __init__(self, factor):
        super().__init__(); self.f = factor
    def forward(self, x):
        if x.dim() == 5:
            return F.pixel_unshuffle(x.transpose(1, 2), self.f).transpose(1, 2).contiguous()
        return F.pixel_unshuffle(x, self.f)

class DepthToSpace(nn.Module):
    def __init__(self, factor):
        super().__init__(); self.f = factor
    def forward(self, x):
        if x.dim() == 5:
            return F.pixel_shuffle(x.transpose(1, 2), self.f).transpose(1, 2).contiguous()
        return F.pixel_shuffle(x, self.f)