import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from even_flow.module.util import make_segments, run_segment, match_skip

class Decoder(torch.nn.Module):
    def __init__(self, layers, receive_flags, channelwise_activation=None,
                 use_checkpoint=False, checkpoint_group_size=4):
        super().__init__()
        self.layers = torch.nn.ModuleList(layers)
        self.receive_flags = list(receive_flags)
        self.channelwise_activation = channelwise_activation
        self.use_checkpoint = use_checkpoint
        self.checkpoint_group_size = checkpoint_group_size
        self._segments = None

    def _get_segments(self):
        if self._segments is None:
            self._segments = make_segments(
                list(self.layers), receive_flags=self.receive_flags,
                group_size=self.checkpoint_group_size)
        return self._segments

    def forward(self, z, static_skips=None):
        skips = list(static_skips) if static_skips else []
        segments = self._get_segments()
        x = z
        for n, segment in enumerate(segments):
            # a segment can only receive a skip at its first layer (see make_segments)
            if self.receive_flags[self._first_index(n)]:
                x = torch.cat((x, match_skip(x, skips.pop())), dim=1)
            # the last segment (output head) is cheap and often runs in fp32, so leave it uncheckpointed
            if self.use_checkpoint and torch.is_grad_enabled() and n < len(segments) - 1:
                x = checkpoint(run_segment, segment, x, use_reentrant=False)
            else:
                x = run_segment(segment, x)
        if self.channelwise_activation is not None:
            x = self.channelwise_activation(x)
        return x

    def _first_index(self, seg_n):
        return sum(len(s) for s in self._get_segments()[:seg_n])