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

class FrameWise(torch.nn.Module):
    def __init__(self, module, **kwargs):
        super().__init__()
        self.module = module

        # flag to indicate that the module takes a time embedding as an additional input, e.g. for attention layers
        if "takes_time_emb" in kwargs and kwargs["takes_time_emb"]:
            self.takes_time_emb = True

    def forward(self, x, *args):                                   # (B, C, T, H, W)
        # args are other inputs to the module, e.g. time embeddings to the attention layer
        B, C, T, H, W = x.shape
        y = self.module(x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W), *args)
        return y.reshape(B, T, *y.shape[1:]).permute(0, 2, 1, 3, 4)

class FixedBlur(torch.nn.Module):
    def forward(self, x):
        B, C, T, H, W = x.shape
        y = x.reshape(B, C * T, H, W)
        y = F.pad(y, (1, 1, 1, 1), mode="reflect")
        y = (y[..., :-2] + 2 * y[..., 1:-1] + y[..., 2:]) * 0.25
        y = (y[..., :-2, :] + 2 * y[..., 1:-1, :] + y[..., 2:, :]) * 0.25
        return y.reshape(B, C, T, H, W)