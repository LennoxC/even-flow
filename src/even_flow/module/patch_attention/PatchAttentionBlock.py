import torch
import torch.nn.functional as F


class PatchAttentionLayer(torch.nn.Module):
    """
    Patch-based multi-head self-attention (1d, 2d, 3d). Pre-norm, residual, zero-init output projection.

    unpatch_mode:
        "transpose" (default): ConvTranspose with kernel == stride. Original behaviour; state-dict
                     keys are unchanged, so old checkpoints load. Prone to patch-grid (checkerboard)
                     artifacts because each phase of the patch has independent weights.
        "interp":    Interpolating upsample followed by a 3x3 conv. No per-phase weights, so it cannot
                     learn a block pattern, and the conv mixes across patch boundaries.
    unpatch_depthwise: only for "interp". Use a depthwise 3x3 conv (cheaper).
    """

    UNPATCH_MODES = ("transpose", "interp")

    def __init__(self,
                 dim: int,
                 channels: int,
                 num_heads: int = 4,
                 patch_size: int = 1,
                 norm: str = "group",
                 dropout: float = 0.0,
                 unpatch_mode: str = "transpose",
                 unpatch_depthwise: bool = False,
                 **kwargs):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads})")
        if unpatch_mode not in self.UNPATCH_MODES:
            raise ValueError(f"unpatch_mode must be one of {self.UNPATCH_MODES}, got {unpatch_mode!r}")

        self.dim = dim
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.patch_size = patch_size
        self.dropout = dropout
        self.unpatch_mode = unpatch_mode

        self.norm = self._norm(norm, channels, dim)

        conv_cls = getattr(torch.nn, f"Conv{dim}d")
        self.to_qkv = conv_cls(channels, channels * 3, kernel_size=patch_size, stride=patch_size, padding=0)

        self.to_out = conv_cls(channels, channels, kernel_size=1)
        torch.nn.init.zeros_(self.to_out.weight)
        torch.nn.init.zeros_(self.to_out.bias)

        if patch_size > 1:
            if unpatch_mode == "transpose":
                conv_transpose_cls = getattr(torch.nn, f"ConvTranspose{dim}d")
                self.unpatch = conv_transpose_cls(channels, channels, kernel_size=patch_size,
                                                  stride=patch_size, padding=0)
            else:
                mode = {1: "linear", 2: "bilinear", 3: "trilinear"}[dim]
                self.unpatch = torch.nn.Sequential(
                    torch.nn.Upsample(scale_factor=patch_size, mode=mode, align_corners=False),
                    conv_cls(channels, channels, kernel_size=3, padding=1, padding_mode="reflect",
                             groups=channels if unpatch_depthwise else 1),
                )
        else:
            self.unpatch = None

    def _norm(self, norm, channels, dim):
        if norm == "group":
            return torch.nn.GroupNorm(min(512, channels), channels)
        if norm == "batch":
            return getattr(torch.nn, f"BatchNorm{dim}d")(channels)
        raise ValueError(f"Invalid normalization type: {norm}. Supported types are 'group' and 'batch'.")

    def __str__(self):
        return (f"PatchAttentionLayer{self.dim}d, channels={self.channels}, "
                f"num_heads={self.num_heads}, patch_size={self.patch_size}, "
                f"unpatch_mode={self.unpatch_mode})")

    def forward(self, x):
        residual = x
        x = self.norm(x)

        spatial_shape = x.shape[2:]
        if any(s % self.patch_size != 0 for s in spatial_shape):
            raise ValueError(
                f"Spatial dims {tuple(spatial_shape)} must be divisible by patch_size ({self.patch_size})"
            )

        qkv = self.to_qkv(x)
        patched_shape = qkv.shape[2:]
        b = qkv.shape[0]

        qkv = qkv.flatten(2)
        q, k, v = qkv.chunk(3, dim=1)

        def to_heads(t):
            return t.view(b, self.num_heads, self.head_dim, -1).transpose(-1, -2)

        q, k, v = to_heads(q), to_heads(k), to_heads(v)

        attn = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
        )

        attn = attn.transpose(-1, -2).reshape(b, self.channels, -1)
        attn = attn.view(b, self.channels, *patched_shape)

        if self.unpatch is not None:
            attn = self.unpatch(attn)

        out = self.to_out(attn)
        return residual + out