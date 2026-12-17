from __future__ import annotations
from dataclasses import dataclass

from even_flow.config.ConfigBase import ModelBaseConfig
from even_flow.config.ActivationLayerConfig import ChannelwiseActivationLayerConfig
from dataclasses import replace

@dataclass(kw_only=True)
class VariationalAutoencoderConfig(ModelBaseConfig):
    """
    Base configuration for a variational autoencoder. This class is intended to be subclassed for specific types of VAEs, such as convolutional VAEs or fully connected VAEs.
    
    Attributes:
        input_dim: tuple[int, int, int] - the dimensions of the input data (channels, height, width)
        output_dim: tuple[int, int, int] - the dimensions of the output data (channels, height, width). If None, output dims will be the same as input dims.
        activation: str - the default activation function to use if activation attributes are not specified in the layer configs (layer activations always override this default).
    """
    input_dim: tuple[int, int, int] # input dims [channels, height, width]
    output_dim: tuple[int, int, int] = None # output dims [channels, height, width]. If None, output dims will be the same as input dims

    channelwise_activation: ChannelwiseActivationLayerConfig = None # configuration for channelwise activation layer. If None, no channelwise activation layer will be used.
    activation: str = "GELU" # activation function
    n_timesteps: int = None # if using a temporal model, the number of timesteps should be passed here. This will be passed to the Reshape3D layer if used.
    use_checkpoint: bool = True
    checkpoint_group_size: int = 4

@dataclass
class ConvolutionalVariationalAutoencoderConfig(VariationalAutoencoderConfig):
    """
    Configuration for a convolutional variational autoencoder. This class extends the base VariationalAutoencoderConfig with additional attributes specific to convolutional VAEs.

    Attributes:
        encoder_layers: list[DownsampleConvLayerConfig | ConvLayerConfig | ResNetLayerConfig | ActivationLayerConfig | PatchAttentionLayerConfig] - a list of layer configurations for the encoder
        probabilistic_layer: ProbabilisticLayerConfig - the configuration for the probabilistic layer (latent moments)
        decoder_layers: list[UpsampleConvLayerConfig | ConvLayerConfig | ResNetLayerConfig | ActivationLayerConfig | PatchAttentionLayerConfig] - a list of layer configurations for the decoder. If None, the decoder will be the reverse of the encoder with nearest upsampling.
        static_dim: tuple[int, int, int] - the dimensions of the static input data (channels, height, width). If None, no static encoder will be used.
        static_layers: list[DownsampleConvLayerConfig | ConvLayerConfig | ResNetLayerConfig | ActivationLayerConfig | PatchAttentionLayerConfig] - a list of layer configurations for the static encoder. If None, no static encoder will be used.
        norm: str - the normalization method to use (e.g. "group", "batch", or None). This is the default normalization method to use if norm attributes are not specified in the layer configs (layer norms always override this default).
    """
    encoder_layers: list[DownsampleConvLayerConfig | ConvLayerConfig | ResNetLayerConfig | ActivationLayerConfig | PatchAttentionLayerConfig] # list of layer configurations
    probabilistic_layer: ProbabilisticLayerConfig # configuration for the probabilistic layer (latent moments)
    decoder_layers: list[UpsampleConvLayerConfig | ConvLayerConfig | ResNetLayerConfig | ActivationLayerConfig | PatchAttentionLayerConfig] = None # list of layer configurations. If None, decoder will be the reverse of the encoder with nearest upsampling
    static_dim: tuple[int, int, int] = None # input dims for the static encoder [channels, height, width]. If None, no static encoder will be used.
    static_layers: list[DownsampleConvLayerConfig | ConvLayerConfig | ResNetLayerConfig | ActivationLayerConfig | PatchAttentionLayerConfig] = None # list of layer configurations for the static encoder. If None, no static encoder will be used.
    norm: str = "group"

        # ------------------------------------------------------------------ validation
    @staticmethod
    def _advance_channels(layer, channels: int) -> int:
        """Return the channel count after `layer`. Raises on shape-changing layers it can't handle.
        Class names are used instead of isinstance to avoid circular imports."""
        name = layer.__class__.__name__

        if name == "SpaceToDepthConfig":          # (C, H, W) -> (C*f^2, H/f, W/f)
            return channels * layer.factor ** 2

        if name == "DepthToSpaceConfig":          # (C, H, W) -> (C/f^2, H*f, W*f)
            f2 = layer.factor ** 2
            if channels % f2:
                raise ValueError(
                    f"DepthToSpace(factor={layer.factor}) needs a channel count divisible by {f2}, got {channels}."
                )
            return channels // f2

        if name == "FrameWiseConfig":             # wraps a 2D layer; time is folded into batch
            inner = layer.layer
            if hasattr(inner, "in_channels"):
                if inner.in_channels != channels:
                    raise ValueError(
                        f"FrameWise layer {inner} declares in_channels={inner.in_channels}, "
                        f"but will receive {channels} channels."
                    )
                return inner.out_channels
            inner_c = getattr(inner, "channels", None)   # e.g. PatchAttentionLayerConfig
            if inner_c is not None and inner_c != channels:
                raise ValueError(
                    f"FrameWise layer {inner} declares channels={inner_c}, but will receive {channels} channels."
                )
            return channels

        return channels  # caller handles layers with in/out channels and Reshape3D

    def _walk_layers(self, layers, channels: int, label: str, skip_channels=None) -> int:
        """Walk a layer list, validating declared in_channels. Returns the final channel count.
        skip_channels: list of static-skip channel counts in consumption order (decoder only)."""
        skip_idx = 0
        for layer in layers:
            name = layer.__class__.__name__

            if name == "Reshape3DConfig":
                T = layer.n_timesteps if layer.n_timesteps is not None else getattr(self, "n_timesteps", None)
                if T is None:
                    raise ValueError("Reshape3DConfig has no n_timesteps, and the model config does not define one.")
                if layer.downsample:
                    channels *= T                       # [B, C, T, H, W] -> [B, C*T, H, W]
                elif channels % T == 0:
                    channels //= T                      # [B, C*T, H, W] -> [B, C, T, H, W]
                # else: static tensor broadcast across T, channel count unchanged
                continue

            if not hasattr(layer, "in_channels"):
                # activations, attention, SpaceToDepth, DepthToSpace, FrameWise, ...
                channels = self._advance_channels(layer, channels)
                if name == "PatchAttentionLayerConfig" and getattr(layer, "channels", channels) != channels:
                    raise ValueError(
                        f"{label} layer {layer} declares channels={layer.channels}, "
                        f"but will receive {channels} channels."
                    )
                continue

            expected_in = channels
            skip_note = ""
            if skip_channels is not None and getattr(layer, "receives_skip", False):
                expected_in += skip_channels[skip_idx]
                skip_note = f" ({channels} from previous layer + {skip_channels[skip_idx]} from static skip)"
                skip_idx += 1

            if layer.in_channels != expected_in:
                raise ValueError(
                    f"{label} layer {layer} declares in_channels={layer.in_channels}, but will "
                    f"receive {expected_in} channels at runtime{skip_note}. "
                    f"Fix in_channels on this layer config."
                )
            channels = layer.out_channels
        return channels

    def __post_init__(self):
        # ---- encoder: input_dim[0] -> ... -> probabilistic_layer.channels
        input_dim = getattr(self, "input_dim", None)
        if input_dim is not None:
            enc_out = self._walk_layers(self.encoder_layers, input_dim[0], "Encoder")
            if enc_out != self.probabilistic_layer.channels:
                raise ValueError(
                    f"Encoder produces {enc_out} channels, but probabilistic_layer.channels="
                    f"{self.probabilistic_layer.channels}."
                )

        # ---- static encoder / decoder skips
        if self.static_layers is None:
            return

        if self.static_dim is None:
            raise ValueError(
                "static_layers is not None but static_dim is None. "
                "If static_layers are used, static_dim must be specified."
            )

        # validate the static encoder's own channel flow (e.g. 4 -> SpaceToDepth(4) -> 64)
        self._walk_layers(self.static_layers, self.static_dim[0], "Static encoder")

        emit_channels = [
            layer.out_channels for layer in self.static_layers
            if getattr(layer, "emit_skip", False)
        ]

        if self.decoder_layers is not None:
            decoder_configs = self.decoder_layers
        else:
            decoder_configs = [
                replace(layer, downsample=not layer.downsample) if isinstance(layer, Reshape3DConfig)
                else layer.convert_to_decoder_layer() if hasattr(layer, "convert_to_decoder_layer") else layer
                for layer in reversed(self.encoder_layers)
            ]

        receive_layers = [
            layer for layer in decoder_configs
            if getattr(layer, "receives_skip", False)
        ]

        if len(emit_channels) != len(receive_layers):
            raise ValueError(
                f"static_layers emit {len(emit_channels)} skip(s) (emit_skip=True) but "
                f"decoder_layers receive {len(receive_layers)} skip(s) (receives_skip=True). "
                f"These counts must match exactly."
            )

        # decoder consumes skips coarse->fine, i.e. reversed relative to emission order
        skip_channels = list(reversed(emit_channels))
        self._walk_layers(
            decoder_configs, self.probabilistic_layer.channels, "Decoder", skip_channels=skip_channels
        )

