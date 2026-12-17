def make_segments(layers, receive_flags=None, emit_flags=None, group_size=4):
    """Split layers into runs of at most `group_size`.
    - a layer that receives a skip starts a new segment (the skip is concatenated outside the checkpoint);
    - a layer that emits a skip ends its segment."""
    segments, current = [], []
    for i, layer in enumerate(layers):
        recv = bool(receive_flags[i]) if receive_flags is not None else False
        emit = bool(emit_flags[i]) if emit_flags is not None else False
        if current and (recv or len(current) >= group_size):
            segments.append(current)
            current = []
        current.append(layer)
        if emit:
            segments.append(current)
            current = []
    if current:
        segments.append(current)
    return segments

def run_segment(segment, x):
    for layer in segment:
        x = layer(x)
    return x

def match_skip(x, skip):
    # static skips are (B, C, H, W); broadcast over time for 5D x, and over batch if needed
    if skip.dim() == 4 and x.dim() == 5:
        skip = skip.unsqueeze(2).expand(-1, -1, x.shape[2], -1, -1)
    if skip.shape[0] != x.shape[0] and skip.shape[0] == 1:
        skip = skip.expand(x.shape[0], *skip.shape[1:])
    return skip