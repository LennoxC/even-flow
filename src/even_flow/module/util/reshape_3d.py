import torch.nn as nn


class Reshape3D(nn.Module):
    """
    Convert between a temporal 3D tensor [B, C, T, H, W] and a flattened 2D tensor [B, C*T, H, W].

    - downsample=True:  [B, C, T, H, W] -> [B, C*T, H, W]   (channel index = c*T + t)
    - downsample=False: [B, C*T, H, W]  -> [B, C, T, H, W]  (exact inverse of the above)

    In the upsample direction, if the channel count is not divisible by n_timesteps the input is
    treated as a static (non-temporal) tensor [B, C, H, W] and broadcast across time to
    [B, C, T, H, W] (e.g. for appending static skips to a temporal tensor).
    """
    def __init__(self, downsample: bool, n_timesteps: int):
        """
        Args:
            downsample (bool): If True, go from 3d to 2d. If False, go from 2d to 3d.
            n_timesteps (int): The number of time steps to reshape the tensor to/from.
        """
        super().__init__()
        self.n_timesteps = n_timesteps
        self.downsample = downsample

    def forward(self, x):
        T = self.n_timesteps
        if self.downsample:
            if x.dim() == 4:  # [C, T, H, W] -> add batch dim
                x = x.unsqueeze(0)
            B, C, Tx, H, W = x.shape
            assert Tx == T, f"Reshape3D expected T={T}, got T={Tx}. Check that earlier layers don't change the time axis."
            return x.reshape(B, C * T, H, W)

        if x.dim() == 3:  # [C, H, W] -> add batch dim
            x = x.unsqueeze(0)
        B, C, H, W = x.shape
        if C % T == 0:
            # temporal tensor that was flattened: split channels back into (C/T, T)
            return x.reshape(B, C // T, T, H, W)
        # static tensor: broadcast across time
        return x.unsqueeze(2).expand(B, C, T, H, W)