import pytest
import torch
import os
from even_flow.module.autoencoder.VariationalAutoencoder import ConvolutionalVariationalAutoencoder
from even_flow.config import ConvolutionalVariationalAutoencoderConfig, ProbabilisticLayerConfig, DownsampleConvLayerConfig, UpsampleConvLayerConfig, ResNetLayerConfig, ConvLayerConfig, ActivationLayerConfig, ChannelwiseActivationLayerConfig

CONFIGS = [
    # test with solely ConvLayer layers. These are the simplest layers and have no activation function.
    ConvolutionalVariationalAutoencoderConfig(
        input_dim=(3, 128, 128),
        encoder_layers=[
            DownsampleConvLayerConfig(dim=2, in_channels=3, out_channels=16, kernel_size=3, downsample_method="max"),
            ActivationLayerConfig(activation="GELU"),
            DownsampleConvLayerConfig(dim=2, in_channels=16, out_channels=32, kernel_size=3, downsample_method="avg"),
            ActivationLayerConfig(activation="ReLU"),
            DownsampleConvLayerConfig(dim=2, in_channels=32, out_channels=64, kernel_size=3, downsample_method="max"),
            ActivationLayerConfig(activation="SiLU"),
        ],
        probabilistic_layer=ProbabilisticLayerConfig(latent_dim=64, channels=64),
        decoder_layers=[
            UpsampleConvLayerConfig(dim=2, in_channels=64, out_channels=32, kernel_size=3, upsample_method="nearest"),
            ActivationLayerConfig(activation="GELU"),
            UpsampleConvLayerConfig(dim=2, in_channels=32, out_channels=16, kernel_size=3, upsample_method="bilinear"),
            ActivationLayerConfig(activation="GELU"),
            UpsampleConvLayerConfig(dim=2, in_channels=16, out_channels=3, kernel_size=3, upsample_method="nearest"),
            ActivationLayerConfig(activation="Sigmoid")
        ],
        activation="GELU",
        norm="group"),
    
    # test with ResNetLayer layers
    ConvolutionalVariationalAutoencoderConfig(
        input_dim=(3, 128, 128),
        encoder_layers=[
            ResNetLayerConfig(dim=2, in_channels=3, out_channels=16, kernel_size=3, activation="GELU", sampling="downsample", downsample_method="max"),
            ResNetLayerConfig(dim=2, in_channels=16, out_channels=32, kernel_size=3, activation="GELU", sampling="downsample", downsample_method="avg"),
            ResNetLayerConfig(dim=2, in_channels=32, out_channels=64, kernel_size=3, activation="GELU", sampling="downsample", downsample_method="max"),
            ConvLayerConfig(dim=2, in_channels=64, out_channels=128, kernel_size=3)
        ],
        probabilistic_layer=ProbabilisticLayerConfig(latent_dim=64, channels=128, dim=2, logvar_clamp=(-30.0, 30.0)),
        decoder_layers=[
            ConvLayerConfig(dim=2, in_channels=128, out_channels=64, kernel_size=3),
            ResNetLayerConfig(dim=2, in_channels=64, out_channels=32, kernel_size=3, activation="GELU", sampling="upsample", upsample_method="nearest"),
            ResNetLayerConfig(dim=2, in_channels=32, out_channels=16, kernel_size=3, activation="GELU", sampling="upsample", upsample_method="bilinear"),
            ResNetLayerConfig(dim=2, in_channels=16, out_channels=3, kernel_size=3, activation="Sigmoid", sampling="upsample", upsample_method="nearest")
        ],
        activation="ReLU"),

    # test with no decoder layers provided, so the decoder will be the reverse of the encoder
    ConvolutionalVariationalAutoencoderConfig(
        input_dim=(3, 128, 128),
        encoder_layers=[
            ResNetLayerConfig(dim=2, in_channels=3, out_channels=16, kernel_size=3, activation="GELU", sampling="downsample", downsample_method="max"),
            ResNetLayerConfig(dim=2, in_channels=16, out_channels=32, kernel_size=3, activation="GELU", sampling="downsample", downsample_method="avg"),
            DownsampleConvLayerConfig(dim=2, in_channels=32, out_channels=64, kernel_size=3, downsample_method="max"), # this should be converted to an UpsampleConvLayerConfig in the decoder
            ActivationLayerConfig(activation="ReLU"),
            ConvLayerConfig(dim=2, in_channels=64, out_channels=128, kernel_size=3), # the decoder will have a ConvLayerConfig with in_channels=128, out_channels=64
            ActivationLayerConfig(activation="GELU")
        ],
        probabilistic_layer=ProbabilisticLayerConfig(latent_dim=64, channels=128, dim=2, logvar_clamp=(-30.0, 30.0)),
        activation="GELU"),
]

@pytest.fixture(params=CONFIGS, ids=["conv_only", "resnet", "no_decoder_mirrors_encoder"])
def model_and_input(request):
    config = request.param
    model = ConvolutionalVariationalAutoencoder(config)
    x = torch.randn(1, *config.input_dim)
    return model, x

@pytest.mark.detailed
def test_config_save(model_and_input):
    model, x = model_and_input
    tmp_dir = os.getenv("TMPDIR")
    config_path = os.path.join(tmp_dir, "test_config.pkl")
    model.config.save(config_path)
    config_loaded = ConvolutionalVariationalAutoencoderConfig.load(config_path)
    model_loaded = ConvolutionalVariationalAutoencoder(config_loaded)
    assert model_loaded is not None, "Failed to load the saved config"

    # check the same number of parameters
    assert model.count_parameters() == model_loaded.count_parameters(), "Number of parameters mismatch after loading config"

    assert model.config == model_loaded.config, "Loaded config does not match the original config"
    
    os.remove(config_path)  # Clean up the temporary file after the test
