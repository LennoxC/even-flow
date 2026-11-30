import torch
import torch.nn.functional as F

class Decoder(torch.nn.Module):
    def __init__(self, layers: list[torch.nn.Module], receive_flags: list[bool], channelwise_activation: torch.nn.Module = None):
        super().__init__()
        self.layers = torch.nn.ModuleList(layers)
        self.receive_flags = receive_flags
        self.channelwise_activation = channelwise_activation

    @staticmethod
    def _match_skip(x, skip):
        """
        Make `skip` concat-compatible with `x` along dim=1.
        - x 5D [B, C, T, H, W], skip 4D [B, C, H, W]: static skip, broadcast across T.
        - Spatial (H, W) mismatches are fixed by resizing x (time axis is never resized).
        """
        if x.dim() == 5 and skip.dim() == 4:
            skip = skip.unsqueeze(2).expand(-1, -1, x.shape[2], -1, -1)

        if x.dim() != skip.dim():
            raise ValueError(f"Cannot concatenate skip of shape {tuple(skip.shape)} to tensor of shape {tuple(x.shape)}.")

        if x.shape[2:] != skip.shape[2:]:
            if x.dim() == 5:
                # only resize H, W; keep T (trilinear with a unit time scale is an identity on T)
                x = F.interpolate(x, size=(x.shape[2], *skip.shape[-2:]), mode="trilinear", align_corners=False)
            else:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return x, skip

    def forward(self, z, static_skips):
        # static_skips arrives fine->coarse (from StaticEncoder).
        # decoder runs coarse->fine, so consume in reverse order.
        skip_stack = list(reversed(static_skips))
        x = z
        for layer, receives in zip(self.layers, self.receive_flags):
            if receives:
                assert len(skip_stack) > 0, "Decoder layer expects a skip connection, but no more skips are available. You must provide static data in forward() if static_layers are configured."
                skip = skip_stack.pop(0)
                x, skip = self._match_skip(x, skip)
                x = torch.cat([x, skip], dim=1)
            x = layer(x)
        if self.channelwise_activation is not None:
            x = self.channelwise_activation(x)
        return x