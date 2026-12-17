from even_flow.module.util.shuffle import FrameWise
import torch
from abc import ABC, abstractmethod
from even_flow.config import ResNetLayerConfig
from even_flow.module.conv.ConvLayer import UpsampleConvLayer, DownsampleConvLayer, ConvLayer
from even_flow.module.activation.ActivationLayer import ActivationLayer
from even_flow.module.activation.ChannelwiseActivation import ChannelwiseActivation
from even_flow.module.conv.ResNetLayer import ResNetLayer
from even_flow.module.patch_attention.PatchAttentionBlock import PatchAttentionLayer
from even_flow.module.util import Reshape3D, SpaceToDepth, DepthToSpace, FixedBlur
from even_flow.config import UpsampleConvLayerConfig, DownsampleConvLayerConfig, ConvLayerConfig, UpsampleConvLayerConfig, ActivationLayerConfig, ChannelwiseActivationLayerConfig, PatchAttentionLayerConfig, Reshape3DConfig, SpaceToDepthConfig, DepthToSpaceConfig, DiTLayerConfig, FrameWiseConfig, FixedBlurConfig
from even_flow.module.dit.DiTLayer import DiTLayer
from dataclasses import replace

class ModelBase(torch.nn.Module):
    """
    Base class for all models. Provides common functionality for all models.
    """
    def __init__(self):
        super().__init__()

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())
        
    def count_trainable_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _build_layer(self, layer_config):
        """
        Converts from config files into actual layer objects.
        """

        if isinstance(layer_config, ActivationLayerConfig):
            return ActivationLayer(activation=layer_config.activation)

        if isinstance(layer_config, ChannelwiseActivationLayerConfig):
            return ChannelwiseActivation(activations=layer_config.activations, dim=layer_config.dim)

        if isinstance(layer_config, FixedBlurConfig):
            return FixedBlur()

        if isinstance(layer_config, DiTLayerConfig):
            cond_dim = None
            if layer_config.time_conditioned:
                cond_dim = layer_config.cond_dim
                if cond_dim is None:
                    if getattr(self, "config", None) is not None:
                        cond_dim = getattr(getattr(self.config, "time_encoding", None), "time_encoding_dim", None)
                    else:
                        cond_dim = None
                if cond_dim is None:
                    raise ValueError("DiTLayerConfig is time_conditioned but no cond_dim was given and the model "
                                    "config has no time_encoding. Set time_conditioned=False for models without time.")
            return DiTLayer(
                dim=layer_config.dim, channels=layer_config.channels, hidden_size=layer_config.hidden_size,
                depth=layer_config.depth, num_heads=layer_config.num_heads, patch_size=layer_config.patch_size,
                mlp_ratio=layer_config.mlp_ratio, dropout=layer_config.dropout,
                cond_dim=cond_dim, zero_init=layer_config.zero_init,
                pos_embed=getattr(layer_config, "pos_embed", "sincos"),
                pos_max_period=getattr(layer_config, "pos_max_period", 10000.0),
                rope_theta=getattr(layer_config, "rope_theta", 100.0)
            )

        # global vs layer specific activation and norm
        # activation
        if isinstance(layer_config, ResNetLayerConfig) and layer_config.activation is not None:
            activation = layer_config.activation
        elif hasattr(self, "config") and hasattr(self.config, "activation") and self.config.activation is not None:
            activation = self.config.activation
        else:
            activation = "ReLU"  # default activation if not specified

        if hasattr(self, "config") and hasattr(self.config, "n_timesteps") and self.config.n_timesteps is not None:
            n_timesteps = self.config.n_timesteps

        # norm
        #if isinstance(layer_config, ResNetLayerConfig) and layer_config.norm is not None:
        #    norm = layer_config.norm
        if layer_config is not None and hasattr(layer_config, "norm") and layer_config.norm is not None:
            norm = layer_config.norm
        elif hasattr(self, "config") and hasattr(self.config, "norm") and self.config.norm is not None:
            norm = self.config.norm
        else:
            norm = "None"  # default to no norm if not specified

        if isinstance(layer_config, ResNetLayerConfig):
            res_cond_dim = None
            if getattr(layer_config, "time_conditioned", False):
                res_cond_dim = getattr(layer_config, "cond_dim", None) or getattr(
                    getattr(self.config, "time_encoding", None), "time_encoding_dim", None)
                if res_cond_dim is None:
                    raise ValueError("ResNetLayerConfig.time_conditioned needs cond_dim or config.time_encoding.")
            return ResNetLayer(
                dim=layer_config.dim,
                in_channels=layer_config.in_channels,
                out_channels=layer_config.out_channels,
                kernel_size=layer_config.kernel_size if hasattr(layer_config, 'kernel_size') else 3,
                norm=norm,
                separable=layer_config.separable if hasattr(layer_config, 'separable') else False,
                sampling=layer_config.sampling if hasattr(layer_config, 'sampling') else None,
                sample_factor=layer_config.sample_factor if hasattr(layer_config, 'sample_factor') else 2,
                upsample_method=layer_config.upsample_method if hasattr(layer_config, 'upsample_method') else "nearest",
                downsample_method=layer_config.downsample_method if hasattr(layer_config, 'downsample_method') else "strided",
                receives_skip=layer_config.receives_skip if hasattr(layer_config, 'receives_skip') else False,
                emit_skip=layer_config.emit_skip if hasattr(layer_config, 'emit_skip') else False,
                activation=activation,
                cond_dim=res_cond_dim,
                pad_mode=layer_config.pad_mode if hasattr(layer_config, 'pad_mode') else "reflect",
                **{k: v for k, v in layer_config.__dict__.items()
                if k not in ['dim', 'in_channels', 'out_channels', 'kernel_size', 'norm', 'separable', 'sampling',
                                'sample_factor', 'upsample_method', 'downsample_method', 'activation',
                                'emit_skip', 'receives_skip', 'time_conditioned', 'cond_dim', 'pad_mode', 'icnr_factor']}
            )

        if isinstance(layer_config, UpsampleConvLayerConfig):
            return UpsampleConvLayer(
                dim=layer_config.dim,
                in_channels=layer_config.in_channels,
                out_channels=layer_config.out_channels,
                kernel_size=layer_config.kernel_size if hasattr(layer_config, 'kernel_size') else 3,
                norm=norm,
                separable=layer_config.separable if hasattr(layer_config, 'separable') else False,
                pad_mode=layer_config.pad_mode,
                upsample_method=layer_config.upsample_method if hasattr(layer_config, 'upsample_method') else "nearest",
                sample_factor=layer_config.sample_factor if hasattr(layer_config, 'sample_factor') else 2,
                **{k: v for k, v in layer_config.__dict__.items() if k not in ['dim', 'in_channels', 'out_channels', 'kernel_size', 'norm', 'separable', 'upsample_method', 'sample_factor', 'emit_skip', 'receives_skip', 'pad_mode', 'icnr_factor']}
            )

        if isinstance(layer_config, DownsampleConvLayerConfig):
            return DownsampleConvLayer(
                dim=layer_config.dim,
                in_channels=layer_config.in_channels,
                out_channels=layer_config.out_channels,
                kernel_size=layer_config.kernel_size if hasattr(layer_config, 'kernel_size') else 3,
                norm=norm,
                separable=layer_config.separable if hasattr(layer_config, 'separable') else False,
                pad_mode=layer_config.pad_mode,
                downsample_method=layer_config.downsample_method if hasattr(layer_config, 'downsample_method') else "strided",
                sample_factor=layer_config.sample_factor if hasattr(layer_config, 'sample_factor') else 2,
                **{k: v for k, v in layer_config.__dict__.items() if k not in ['dim', 'in_channels', 'out_channels', 'kernel_size', 'norm', 'separable', 'downsample_method', 'sample_factor', 'emit_skip', 'receives_skip', 'pad_mode', 'icnr_factor']}
            )

        if isinstance(layer_config, ConvLayerConfig):
            return ConvLayer(
                icnr_factor=layer_config.icnr_factor if hasattr(layer_config, 'icnr_factor') else None,
                dim=layer_config.dim,
                in_channels=layer_config.in_channels,
                out_channels=layer_config.out_channels,
                kernel_size=layer_config.kernel_size if hasattr(layer_config, 'kernel_size') else 3,
                norm=norm,
                separable=layer_config.separable if hasattr(layer_config, 'separable') else False,
                pad_mode=layer_config.pad_mode,
                **{k: v for k, v in layer_config.__dict__.items() if k not in ['dim', 'in_channels', 'out_channels', 'kernel_size', 'norm', 'separable', 'emit_skip', 'receives_skip', 'pad_mode', 'icnr_factor']}
            )

        if isinstance(layer_config, PatchAttentionLayerConfig):
            return PatchAttentionLayer(
                dim=layer_config.dim,
                channels=layer_config.channels,
                num_heads=layer_config.num_heads if hasattr(layer_config, 'num_heads') else 4,
                patch_size=layer_config.patch_size if hasattr(layer_config, 'patch_size') else 1,
                norm=layer_config.norm if hasattr(layer_config, 'norm') else "group",
                dropout=layer_config.dropout if hasattr(layer_config, 'dropout') else 0.0,
                unpatch_mode=layer_config.unpatch_mode if hasattr(layer_config, 'unpatch_mode') else "transpose",
                unpatch_depthwise=layer_config.unpatch_depthwise if hasattr(layer_config, 'unpatch_depthwise') else False,
                **{k: v for k, v in layer_config.__dict__.items() if k not in ['dim', 'channels', 'num_heads', 'patch_size', 'norm', 'dropout', 'emit_skip', 'receives_skip', 'unpatch_mode', 'unpatch_depthwise']}
            )

        if isinstance(layer_config, Reshape3DConfig):
            if layer_config.n_timesteps is not None:
                return Reshape3D(downsample=layer_config.downsample, n_timesteps=layer_config.n_timesteps)
            elif n_timesteps is not None:
                return Reshape3D(downsample=layer_config.downsample, n_timesteps=n_timesteps)
            else:
                raise ValueError("Reshape3DConfig requires n_timesteps to be specified either in the layer config or in the model config.")

        if isinstance(layer_config, SpaceToDepthConfig):
            return SpaceToDepth(factor=layer_config.factor)

        if isinstance(layer_config, DepthToSpaceConfig):
            return DepthToSpace(factor=layer_config.factor)

        if isinstance(layer_config, FrameWiseConfig):
            inner_layer = self._build_layer(layer_config.layer)
            if getattr(layer_config, "takes_time_emb", False):
                return FrameWise(inner_layer, takes_time_emb=True)
            else:
                return FrameWise(inner_layer)

        raise ValueError(f"Unknown layer config type: {layer_config}")
        return None
    
    

class UModelBase(ModelBase):
    """
    Base class for U-shaped models. I.e. models that have an encoder-decoder structure.
    """
    def __init__(self):
        super().__init__()

    @abstractmethod
    def _build_encoder(self):
        pass

    @abstractmethod
    def _build_decoder(self):
        pass

    def calculate_latent_dimensionality(self):
        """
        Calculate the dimensionality of the latent space based on the encoder output.
        This is useful for determining the size of the latent space for the flow model.
        """
        # create a dummy input tensor with the same shape as the input data
        dummy_input = torch.randn(1, *self.config.input_dim)
        encoded = self.encode(dummy_input)
        if isinstance(encoded, tuple):
            mean, log_var = encoded
        else:
            mean = encoded
            log_var = None
        
        return torch.prod(torch.tensor(mean.shape[1:])).item()  # exclude batch dimension

    def find_latent_dim_shape(self):
        """
        Find the shape of the latent space based on the encoder output.
        This is useful for determining the shape of the latent space for the flow model.
        """
        # create a dummy input tensor with the same shape as the input data
        dummy_input = torch.randn(1, *self.config.input_dim)
        encoded = self.encode(dummy_input)
        if isinstance(encoded, tuple):
            mean, log_var = encoded
        else:
            mean = encoded
            log_var = None
        return mean.shape[1:]  # exclude batch dimension

    def calculate_input_dimensionality(self):
        """
        Calculate the number of elements in the input tensor based on the input dimensions specified in the config.
        """
        return torch.prod(torch.tensor(self.config.input_dim)).item()  # exclude batch dimension

    def calculate_percentage_reduction(self):
        """
        Calculate the percentage reduction in dimensionality from the input to the latent space.
        This is useful for determining how much information is being compressed by the encoder.
        """
        input_dimensionality = self.calculate_input_dimensionality()
        latent_dimensionality = self.calculate_latent_dimensionality()
        return (1 - (latent_dimensionality / input_dimensionality)) * 100

    def _convert_to_decoder_layer(self, layer_config):
        """
        Convert an encoder layer config to a decoder layer config.
        - For ConvLayerConfig, flip the in_channels and out_channels (handled by the convert_to_decoder_layer method).
        - For DownsampleConvLayerConfig, convert to UpsampleConvLayerConfig and flip the in_channels and out_channels (handled by the convert_to_decoder_layer method).
        - For ResNetLayerConfig, convert to the corresponding decoder layer config using the convert_to_decoder_layer method (handled by the convert_to_decoder_layer method).
        """
        if isinstance(layer_config, ConvLayerConfig):
            return layer_config.convert_to_decoder_layer()
        elif isinstance(layer_config, DownsampleConvLayerConfig):
            return layer_config.convert_to_decoder_layer()
        elif isinstance(layer_config, ResNetLayerConfig):
            return layer_config.convert_to_decoder_layer()
        elif isinstance(layer_config, Reshape3DConfig):
            return replace(layer_config, downsample=not layer_config.downsample)

        else:
            # skip other layer types (e.g., ActivationLayerConfig) as they don't need to be converted
            return layer_config