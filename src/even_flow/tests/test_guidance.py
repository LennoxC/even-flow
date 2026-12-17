import pytest
import torch
from even_flow.module.unet.UNet import FlowMatchingUNet
from even_flow.config import TimeEncoderConfig, UNetConfig, ProbabilisticLayerConfig, DownsampleConvLayerConfig, UpsampleConvLayerConfig, ResNetLayerConfig, ConvLayerConfig, ActivationLayerConfig
from even_flow.guidance.problem import GuidanceProblem
from even_flow.guidance import GaussNewtonSampler
from even_flow.guidance.mask import RandomMask

class TestProblem:
    def __init__(self, device="cpu", latent_shape=(3, 128, 128)):
        self.device = device
        self.latent_shape = latent_shape

    def x1(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return xt*2 + 5 # random operations for testing purposes

    def decode(self, mu_x: torch.Tensor) -> torch.Tensor:
        return mu_x + torch.rand_like(mu_x)

    def denorm_latent(self, z: torch.Tensor) -> torch.Tensor:
        return z/2

    def denorm_data(self, x: torch.Tensor) -> torch.Tensor:
        return x*2

PROBLEM = TestProblem()
GAUSS_NEWTON = GaussNewtonSampler(PROBLEM, verbose=True)

@pytest.mark.guidance
def test_guidance():
    # create a random input tensor
    xt = torch.rand((1, 3, 128, 128))

    # create a mask
    mask = RandomMask(10).apply_batch(xt, batch_size=1)
    kwargs = mask.inference_kwargs(device="cpu")

    GAUSS_NEWTON.inference(**kwargs, num_steps = 2, cg_iters = 2, solve_method="cg", batch_size=1)
    

