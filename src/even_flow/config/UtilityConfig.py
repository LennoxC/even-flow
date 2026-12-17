from dataclasses import dataclass
from typing import Any, Optional

@dataclass(kw_only=True)
class Reshape3DConfig:
    """
    Configuration for a 3D reshaping module. This converts to/from a 3D tensor [B, T, C, W, H] to a 2D tensor [B, T*C, W, H] by reshaping the channel dimension into the temporal dimension.
    """
    downsample: bool = True  # If True, go from 3d to 2d. If False, go from 2d to 3d.
    n_timesteps: int = None  # the number of time steps to reshape the tensor into. Can be None if n_timesteps is specified in the model config.

@dataclass(kw_only=True)
class SpaceToDepthConfig:
    """
    Configuration for a space-to-depth module. This converts a 4D tensor [B, C, H, W] to a 4D tensor [B, C*(factor**2), H/factor, W/factor] by rearranging blocks of spatial data into the channel dimension.
    """
    factor: int = 2  # the factor by which to downsample the spatial dimensions and increase the channel dimension. Must be >= 1.

@dataclass(kw_only=True)
class DepthToSpaceConfig:
    """
    Configuration for a depth-to-space module. This converts a 4D tensor [B, C*(factor**2), H, W] to a 4D tensor [B, C, H*factor, W*factor] by rearranging blocks of channel data into the spatial dimensions.
    """
    factor: int = 2  # the factor by which to upsample the spatial dimensions and decrease the channel dimension. Must be >= 1.

@dataclass(kw_only=True)
class FrameWiseConfig:
    """
    The layer within will be applied to each frame of a 5D tensor.
    """
    layer: Any                       # a config for a 2D layer, e.g. PatchAttentionLayerConfig(dim=2, ...)
    takes_time_emb: Optional[Any] = False  # if True, the layer takes a time embedding as an additional input, e.g. for attention layers              

@dataclass(kw_only=True)
class FixedBlurConfig:
    pass