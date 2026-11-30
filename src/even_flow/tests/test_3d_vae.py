import pytest
import torch
from even_flow.module.autoencoder.VariationalAutoencoder import ConvolutionalVariationalAutoencoder
from even_flow.config import ConvolutionalVariationalAutoencoderConfig, ProbabilisticLayerConfig, DownsampleConvLayerConfig, UpsampleConvLayerConfig, ResNetLayerConfig, ConvLayerConfig, ActivationLayerConfig, PatchAttentionLayerConfig, Reshape3DConfig

"""
Testing conv layers in 3D. The VariationalAutoencoder should be able to handle 3D inputs and outputs -e.g. time varying 2D reanalysis, or 3D reanalysis.
Separable convolutions should implement a 2D conv followed by a 1D conv. Make sure these are tested in each model.
"""

CONFIGS = [
    # Simplest test. 
    ConvolutionalVariationalAutoencoderConfig(
        input_dim=(3, 8, 128, 128), # C, D, H, W
        encoder_layers=[
            DownsampleConvLayerConfig(dim=3, in_channels=3, out_channels=16, kernel_size=3, downsample_method="max"),
            ActivationLayerConfig(activation="GELU"),
            DownsampleConvLayerConfig(dim=3, in_channels=16, out_channels=32, kernel_size=3, downsample_method="avg", separable=True),
            ActivationLayerConfig(activation="ReLU"),
            DownsampleConvLayerConfig(dim=3, in_channels=32, out_channels=64, kernel_size=3, downsample_method="max"),
            ActivationLayerConfig(activation="SiLU"),
        ],
        probabilistic_layer=ProbabilisticLayerConfig(dim=3, latent_dim=64, channels=64),
        decoder_layers=[
            UpsampleConvLayerConfig(dim=3, in_channels=64, out_channels=32, kernel_size=3, upsample_method="nearest"),
            ActivationLayerConfig(activation="GELU"),
            UpsampleConvLayerConfig(dim=3, in_channels=32, out_channels=16, kernel_size=3, upsample_method="trilinear", separable=True),
            ActivationLayerConfig(activation="GELU"),
            UpsampleConvLayerConfig(dim=3, in_channels=16, out_channels=3, kernel_size=3, upsample_method="nearest"),
            ActivationLayerConfig(activation="Sigmoid")
        ],
        activation="GELU",
        norm="group"),
    
    # test 3D convs with ResNetLayer layers
    ConvolutionalVariationalAutoencoderConfig(
        input_dim=(3, 8, 128, 128), # C, D, H, W
        encoder_layers=[
            ResNetLayerConfig(dim=3, in_channels=3, out_channels=16, kernel_size=3, activation="GELU", sampling="downsample", downsample_method="max"),
            ResNetLayerConfig(dim=3, in_channels=16, out_channels=32, kernel_size=3, activation="GELU", sampling="downsample", downsample_method="avg", separable=True),
        ],
        probabilistic_layer=ProbabilisticLayerConfig(dim=3, latent_dim=64, channels=32, logvar_clamp=(-30.0, 30.0)),
        decoder_layers=[
            ResNetLayerConfig(dim=3, in_channels=32, out_channels=16, kernel_size=3, activation="GELU", sampling="upsample", upsample_method="trilinear", separable=True),
            ResNetLayerConfig(dim=3, in_channels=16, out_channels=3, kernel_size=3, activation="Sigmoid", sampling="upsample", upsample_method="nearest")
        ],
        activation="ReLU"),

    # test with no decoder layers provided, so the decoder will be the reverse of the encoder
    ConvolutionalVariationalAutoencoderConfig(
        input_dim=(3, 8, 128, 128), # C, D, H, W
        encoder_layers=[
            ResNetLayerConfig(dim=3, in_channels=3, out_channels=16, kernel_size=3, activation="GELU", sampling="downsample", downsample_method="max"),
            ResNetLayerConfig(dim=3, in_channels=16, out_channels=32, kernel_size=3, activation="GELU", sampling="downsample", downsample_method="avg", separable=True),
            DownsampleConvLayerConfig(dim=3, in_channels=32, out_channels=64, kernel_size=3, downsample_method="max"), # this should be converted to an UpsampleConvLayerConfig in the decoder
            ActivationLayerConfig(activation="ReLU")
        ],
        probabilistic_layer=ProbabilisticLayerConfig(dim=3, latent_dim=64, channels=64, logvar_clamp=(-30.0, 30.0)),
        activation="GELU"),

    # Simplest test. 
    ConvolutionalVariationalAutoencoderConfig(
        input_dim=(3, 5, 128, 128), # C, T, H, W
        encoder_layers=[
            DownsampleConvLayerConfig(dim=3, in_channels=3, out_channels=16, kernel_size=(1, 3, 3), downsample_method="max", separable=True, sample_factor=(1, 2, 2)), # downsample only in H and W
            ActivationLayerConfig(activation="GELU"),
            DownsampleConvLayerConfig(dim=3, in_channels=16, out_channels=32, kernel_size=(1, 3, 3), downsample_method="avg", separable=True, sample_factor=(1, 2, 2)), # downsample only in H and W
            ActivationLayerConfig(activation="ReLU"),
            Reshape3DConfig(downsample=True, n_timesteps=5), # reshape the tensor to [B, T*C, H, W] before the probabilistic layer
            DownsampleConvLayerConfig(dim=2, in_channels=32*5, out_channels=32*5, kernel_size=3, downsample_method="max"),
            ActivationLayerConfig(activation="SiLU"),
        ],
        probabilistic_layer=ProbabilisticLayerConfig(dim=2, latent_dim=32*5, channels=32*5),
        decoder_layers=[
            UpsampleConvLayerConfig(dim=2, in_channels=32*5, out_channels=32*5, kernel_size=3, upsample_method="nearest"),
            ActivationLayerConfig(activation="GELU"),
            Reshape3DConfig(downsample=False, n_timesteps=5), # reshape the tensor to [B, T, C, H, W] before the decoder
            UpsampleConvLayerConfig(dim=3, in_channels=32, out_channels=16, kernel_size=(1, 3, 3), sample_factor=(1, 2, 2), upsample_method="trilinear", separable=True),
            ActivationLayerConfig(activation="GELU"),
            UpsampleConvLayerConfig(dim=3, in_channels=16, out_channels=3, kernel_size=(1, 3, 3), separable=True, sample_factor=(1, 2, 2), upsample_method="nearest"),
            ActivationLayerConfig(activation="Sigmoid")
        ],
        activation="GELU",
        norm="group")
]

@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(487)

@pytest.fixture(params=CONFIGS, ids=["conv_only", "resnet", "no_decoder_mirrors_encoder", "reshape_3d"])
def model_and_input(request):
    config = request.param
    model = ConvolutionalVariationalAutoencoder(config)
    x = torch.randn(1, *config.input_dim)
    return model, x

@pytest.mark.fast
def test_forward_shape(model_and_input):
    model, x = model_and_input
    recon, mean, log_var = model(x)
    assert recon.shape == x.shape

@pytest.mark.detailed
def test_gradients_flow(model_and_input):
    # after a forward + backward pass, all parameters should have non-zero gradients
    model, x = model_and_input
    recon, mean, log_var = model(x)
    (recon.sum() + mean.sum() + log_var.sum()).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"{name} got no gradient at all (likely disconnected from graph)"
        assert p.grad.abs().sum() > 0, f"{name} gradient is entirely zero across all elements"

@pytest.mark.detailed
def test_determinism(model_and_input):
    # when train=False, the model output should be deterministic. I.e. check z == mean when train=False
    model, x = model_and_input
    model.eval()
    recon, mean, log_var = model(x)
    z = model.sample(mean, log_var)
    assert torch.allclose(z, mean), "Latent sample is not equal to mean when train=False. This indicates that the model is not deterministic during evaluation."