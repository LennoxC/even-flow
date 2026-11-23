from dataclasses import dataclass

@dataclass(kw_only=True)
class Reshape3DConfig:
    """
    Configuration for a 3D reshaping module. This converts to/from a 3D tensor [B, T, C, W, H] to a 2D tensor [B, T*C, W, H] by reshaping the channel dimension into the temporal dimension.
    """
    downsample: bool = True  # If True, go from 3d to 2d. If False, go from 2d to 3d.
    n_timesteps: int = None  # the number of time steps to reshape the tensor into. Can be None if n_timesteps is specified in the model config.