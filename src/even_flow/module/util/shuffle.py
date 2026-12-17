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
    def __init__(self, module, takes_time_emb=False):
        super().__init__()
        self.module = module
        self.takes_time_emb = takes_time_emb

    def forward(self, x, *args, **kwargs):
        # x: (B, C, T, H, W)
        B, C, T, H, W = x.shape
        x = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        if self.takes_time_emb and len(args) > 0:
            emb = args[0]

            if emb.shape[0] == B:
                emb = emb.repeat_interleave(T, dim=0)
            elif emb.shape[0] == 1:
                emb = emb.expand(B * T, *emb.shape[1:])
            elif emb.shape[0] != B * T:
                raise ValueError(
                    f"Unexpected embedding batch size {emb.shape[0]}; "
                    f"expected 1, {B}, or {B*T}"
                )

            args = (emb, *args[1:])

        y = self.module(x, *args, **kwargs)

        return y.reshape(B, T, *y.shape[1:]).permute(0, 2, 1, 3, 4)

class FixedBlur(torch.nn.Module):
    def forward(self, x):
        B, C, T, H, W = x.shape
        y = x.reshape(B, C * T, H, W)
        y = F.pad(y, (1, 1, 1, 1), mode="reflect")
        y = (y[..., :-2] + 2 * y[..., 1:-1] + y[..., 2:]) * 0.25
        y = (y[..., :-2, :] + 2 * y[..., 1:-1, :] + y[..., 2:, :]) * 0.25
        return y.reshape(B, C, T, H, W)