import torch
import torch.nn.functional as F


def _to_tuple(v, dim):
    """int -> (v,)*dim; sequence -> tuple, validated against dim."""
    if isinstance(v, (tuple, list)):
        if len(v) != dim:
            raise ValueError(f"Expected {dim} values, got {tuple(v)}")
        return tuple(int(x) for x in v)
    return (int(v),) * dim

def icnr_(weight, factor, init=torch.nn.init.kaiming_normal_):
    """
    ICNR init (Aitken et al. 2017) for a conv feeding DepthToSpace(factor).

    DepthToSpace (pixel_shuffle) reads output channels as (C, f, f): the f*f
    channels belonging to one final channel are contiguous. We initialize a
    kernel for C = out // f^2 channels and repeat each one f^2 times, so all
    f^2 sub-pixel positions start with identical filters. After the shuffle
    this is equivalent to a nearest-neighbour upsample of a normally-initialized
    conv, which removes the checkerboard artifacts at the start of training.
    """
    r2 = factor ** 2
    out_ch = weight.shape[0]
    if out_ch % r2 != 0:
        raise ValueError(f"out_channels={out_ch} must be divisible by factor**2={r2}")
    sub = weight.new_empty(out_ch // r2, *weight.shape[1:])
    init(sub)
    with torch.no_grad():
        weight.copy_(sub.repeat_interleave(r2, dim=0))
    return weight

class ConvBase(torch.nn.Module):
    """
    A base convolutional layer (1d, 2d, 3d).
    - Abstract: use ConvLayer, UpsampleConvLayer, or DownsampleConvLayer.
    - Can be separable (depthwise followed by pointwise).
    - Optionally followed by a normalization layer (group or batch).
    - kernel_size / stride accept an int or a per-axis tuple.
    """

    def __init__(self, dim, in_channels, out_channels, kernel_size=3, norm="group",
                 separable=False, receives_skip=False, emit_skip=False, no_skip=False,
                 stride=1, pad_mode: str = "reflect", **kwargs):
        super().__init__()
        self.dim = dim
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.separable = separable
        self.receives_skip = receives_skip
        self.emit_skip = emit_skip
        self.no_skip = no_skip
        self.pad_mode = pad_mode

        k = _to_tuple(kernel_size, dim)
        s = _to_tuple(stride, dim)
        self.kernel_size = k
        self.stride = s

        # "same"-style padding per axis: total = k - stride, split asymmetrically if odd.
        pads = []
        for ki, si in zip(k, s):
            total = max(ki - si, 0)
            left = total // 2
            pads.append((left, total - left))

        self.pad_tuple = tuple(x for p in reversed(pads) for x in p)

        def _to_tuple_str(v, dim):
            """str -> (v,)*dim; sequence -> tuple, validated against dim."""
            if isinstance(v, (tuple, list)):
                if len(v) != dim:
                    raise ValueError(f"Expected {dim} values, got {tuple(v)}")
                return tuple(str(x) for x in v)
            return (str(v),) * dim

        self.pads = tuple(pads)                                   # [(l, r), ...] per axis, in axis order
        self.pad_modes = _to_tuple_str(pad_mode, dim)             # broadcast a str to every axis

        Conv = getattr(torch.nn, f"Conv{dim}d")
        if separable:
            self.conv = torch.nn.Sequential(
                Conv(in_channels, in_channels, k, stride=s, padding=0,
                     groups=in_channels, **kwargs),
                Conv(in_channels, out_channels, kernel_size=1, **kwargs),
            )
        else:
            self.conv = Conv(in_channels, out_channels, k, stride=s, padding=0, **kwargs)

        self.norm = self._norm(norm, out_channels, dim)

    

    def forward(self, x):
        x = self.preprocess(x)
        x = self.pad(x)
        x = self.conv(x)
        if self.norm is not None:
            x = self.norm(x)
        return self.postprocess(x)

    def pad(self, x):
        for axis, ((l, r), mode) in enumerate(zip(self.pads, self.pad_modes)):
            if l or r:
                p = [0] * (2 * self.dim)
                p[2 * (self.dim - 1 - axis)] = l              # F.pad wants the last axis first
                p[2 * (self.dim - 1 - axis) + 1] = r
                x = F.pad(x, p, mode=mode)
        return x

    def preprocess(self, x):
        return x

    def postprocess(self, x):
        return x

    def normalize(self, x):
        if self.norm is not None:
            x = self.norm(x)
        return x

    def _norm(self, norm, channels, dim):
        if norm == "group":
            return torch.nn.GroupNorm(1, channels)
        if norm == "batch":
            return getattr(torch.nn, f"BatchNorm{dim}d")(channels)
        if norm == "None":
            return None
        raise ValueError(f"Invalid normalization type: {norm}. Supported types are 'group', 'batch' and 'None'.")


class ConvLayer(ConvBase):
    """
    A basic convolutional layer (1d, 2d, 3d) with a skip connection.
    If the channel count changes, a 1x1 convolution matches channels for the skip.
    If icnr_factor is set, the layer is ICNR-initialized for a following
    DepthToSpace(icnr_factor) (out_channels must be divisible by icnr_factor**2).
    """
    def __init__(self, icnr_factor=None, **kwargs):
        super().__init__(**kwargs)
        if self.in_channels != self.out_channels and not self.no_skip:
            self.skip_conv = getattr(torch.nn, f"Conv{self.dim}d")(self.in_channels, self.out_channels, kernel_size=1)
        else:
            self.skip_conv = None

        self.icnr_factor = icnr_factor
        if icnr_factor is not None:
            self.reset_icnr(icnr_factor)

    def reset_icnr(self, factor=None, init=torch.nn.init.kaiming_normal_):
        factor = factor if factor is not None else self.icnr_factor
        # For separable convs, the depthwise conv can't mix channels, so the
        # channel-expanding pointwise conv (the last one) is what gets ICNR.
        main = self.conv[-1] if self.separable else self.conv
        targets = [main] + ([self.skip_conv] if self.skip_conv is not None else [])
        for m in targets:
            icnr_(m.weight, factor, init)
            if m.bias is not None:
                torch.nn.init.zeros_(m.bias)

    def forward(self, x):
        skip_x = x
        x = super().forward(x)
        if self.skip_conv is not None:
            skip_x = self.skip_conv(skip_x)

        if self.no_skip:
            return x
        return x + skip_x


class UpsampleConvLayer(ConvBase):
    """
    A basic convolutional layer (1d, 2d, 3d) with upsampling.
    sample_factor accepts an int or a per-axis tuple.
    """
    def __init__(self, upsample_method: str = "nearest", sample_factor=2, **kwargs):
        super().__init__(**kwargs)

        self.upsample_method = upsample_method
        if upsample_method == "bilinear" and self.dim != 2:
            raise ValueError(f"bilinear upsampling is only supported for 2D convolutions, but got dim={self.dim}")
        if upsample_method == "trilinear" and self.dim != 3:
            raise ValueError(f"trilinear upsampling is only supported for 3D convolutions, but got dim={self.dim}")

        sf = _to_tuple(sample_factor, self.dim)
        self.upsample_factor = sf

        if upsample_method == "transposed":
            self.pad_tuple = (0,) * (2 * self.dim)  # transposed conv handles its own padding
            # per-axis padding / output_padding so output size is exactly in * factor
            pad, out_pad = [], []
            for ki, si in zip(self.kernel_size, sf):
                p = max((ki - si + 1) // 2, 0)   # ceil((k - s) / 2)
                pad.append(p)
                out_pad.append(si + 2 * p - ki)  # makes out = in * s
            pad, out_pad = tuple(pad), tuple(out_pad)
            CT = getattr(torch.nn, f"ConvTranspose{self.dim}d")
            if self.separable:
                self.conv[0] = CT(self.in_channels, self.in_channels, kernel_size=self.kernel_size,
                                  stride=sf, padding=pad, output_padding=out_pad, groups=self.in_channels)
                self.conv[1] = CT(self.in_channels, self.out_channels, kernel_size=1, stride=1)
            else:
                self.conv = CT(self.in_channels, self.out_channels, kernel_size=self.kernel_size,
                               stride=sf, padding=pad, output_padding=out_pad)
        else:
            self.upsample = torch.nn.Upsample(scale_factor=sf, mode=upsample_method)

    def __str__(self):
        return (f"UpsampleConvLayer{self.dim}d, in_channels={self.in_channels}, out_channels={self.out_channels}, "
                f"kernel_size={self.kernel_size}, upsample_method={self.upsample_method})")

    def preprocess(self, x):
        return x if self.upsample_method == "transposed" else self.upsample(x)


class DownsampleConvLayer(ConvBase):
    """
    A basic convolutional layer (1d, 2d, 3d) with downsampling (max, avg, or strided).
    sample_factor accepts an int or a per-axis tuple.
    """
    def __init__(self, downsample_method="strided", sample_factor=2, **kwargs):
        dim = kwargs["dim"]
        sf = _to_tuple(sample_factor, dim)
        stride = sf if downsample_method == "strided" else 1
        super().__init__(stride=stride, **kwargs)
        self.downsample_method = downsample_method
        self.downsample_factor = sf
        if downsample_method != "strided":
            Pool = getattr(torch.nn, f"{'Max' if downsample_method == 'max' else 'Avg'}Pool{self.dim}d")
            self.downsample = Pool(kernel_size=sf)  # stride defaults to kernel_size

    def __str__(self):
        return (f"DownsampleConvLayer{self.dim}d, in_channels={self.in_channels}, out_channels={self.out_channels}, "
                f"kernel_size={self.kernel_size}, downsample_method={self.downsample_method})")

    def postprocess(self, x):
        if self.downsample_method != "strided":
            x = self.downsample(x)
        # strided: downsampling already done by the conv
        return x

