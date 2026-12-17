import torch
from typing import Optional

from even_flow.guidance.problem import GuidanceProblem
from even_flow.guidance.operator import as_operator
from even_flow.guidance._common import initial_state, package_outputs, schedule_steps


class FLAIRSampler:
    """
    Based on the FLAIR paper (https://arxiv.org/abs/2506.02680)
    The FLAIRSampler class implements the inference method, which performs the FLAIR guidance.
    """
    def __init__(self, problem: GuidanceProblem, verbose=False):
        self.p = problem
        self.verbose = verbose

    # this can be overridden to implement different guidance strategies
    def a(self, t):
        return 1 - t

    def distance(self, y, g, m):
        """y: observation-space prediction (B, Co, *S); g, m: (B or 1, C, *S), C <= Co."""
        y = y[:, :m.shape[1]]
        if y.shape[1:] != m.shape[1:] or m.shape[0] not in (1, y.shape[0]):
            raise ValueError(f"Observation-space prediction {tuple(y.shape)} incompatible with "
                             f"mask {tuple(m.shape)}. The mask must live in the output space of A.")
        diff = torch.where(m.bool(), y - g, torch.zeros_like(y))
        return torch.sqrt(torch.sum(diff ** 2))

    def hard_data_consistency(self,
                              mu_x,
                              g,
                              m,
                              epoch,
                              iter=10,
                              lr=lambda s: 0.001,
                              operator=None,
                              **kwargs):
        mu_x = mu_x.clone().detach().requires_grad_(True)
        optimizer = torch.optim.Adam([mu_x], lr=lr(epoch))
        losses = []

        for i in range(iter):
            optimizer.zero_grad()
            y = self.p.decode(mu_x)
            if operator is not None:
                y = operator(y, self.p)

            loss = self.distance(y, g, m)
            loss.backward()
            losses.append(loss.item())
            optimizer.step()

        if self.verbose:
            print(f"Epoch {epoch}, Loss start: {losses[0]:.6f}, Loss end: {losses[-1]:.6f}, reduction: {losses[0] - losses[-1]:.6f}")

        return mu_x.detach(), losses

    def inference(self,
                  guidance_masked,
                  mask,
                  batch_size=1,
                  mu_x=None,
                  lr=lambda s: 0.001,
                  num_steps=50,
                  dc_iter=10,
                  unnorm_solve: bool = True,
                  returns=["z", "x"],
                  A=None,
                  strength: float = 1.0,
                  background=None,
                  generator: Optional[torch.Generator] = None,
                  **kwargs):
        """
        Performs inference using the FLAIR guidance.
        Args:
            guidance_masked, mask: (B or 1, C, *S_obs) in observation space (numpy or torch); NaN in
                guidance_masked where unobserved. A batch-1 mask is shared by all members.
            mu_x: optional initial normalised latent. If None, random noise.
            background: alternative to mu_x, normalised decoded data (needs problem.encode).
            strength: starting noise level in (0, 1]; <1 warm-starts from mu_x/background re-noised
                to s ~= strength and runs only the last round(strength*num_steps) steps.
            A: None, callable / nn.Module, or ObservationOperator (decoded data -> observation space).
            lr: learning rate function that takes a step index and returns a learning rate.
            num_steps: resolution of the full noise schedule.
            dc_iter: number of iterations for the data consistency step.
            generator: torch.Generator for reproducible noise.
            returns: any of "z", "x", "y" ("y" = A applied to the normalised decoded data).
        Kwargs:
            clamp_min_value: Minimum value for clamping during the inference process.
        """
        device = self.p.device
        clamp_min_value = kwargs.get("clamp_min_value", 1e-3)

        g = torch.as_tensor(guidance_masked, dtype=torch.float32, device=device)
        m = torch.as_tensor(mask, dtype=torch.float32, device=device)
        C = m.shape[1]

        op = as_operator(A)
        if op is not None:
            op.prepare(self.p)

        mu_x, e_hat = initial_state(self.p, batch_size, mu_x, background, strength, generator)
        latent_shape = tuple(mu_x.shape)

        for step in schedule_steps(num_steps, strength):
            s = torch.tensor([(step + 0.5) / num_steps], device=device, dtype=torch.float32)
            t = 1 - s

            # find xt, ut  (first iteration: re-noises mu_x to level s)
            xt = t * mu_x + s * e_hat
            ut = (e_hat - xt) / t.clamp_min(clamp_min_value)

            with torch.no_grad():
                x1_hat = self.p.x1(xt, t)

            v_theta = (xt - x1_hat) / s
            delta_r = v_theta - ut

            mu_x = mu_x - s * delta_r
            mu_x, losses = self.hard_data_consistency(mu_x, g, m, step, iter=dc_iter, lr=lr, operator=op)

            e = torch.randn(latent_shape, device=device, generator=generator)

            x_hat_1 = xt + t * v_theta
            e_hat = self.a(s) * x_hat_1 + torch.sqrt(1 - self.a(s) ** 2) * e

        def observe(dec):
            y = op(dec, self.p) if op is not None else dec
            return y[:, :C]

        return package_outputs(self.p, mu_x, returns, unnorm_solve, observe=observe)