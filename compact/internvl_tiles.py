import torch


def tile_positions(layouts, side, *, device=None, frame_count=32):
    """Map each tile's patch centers onto a full-frame grid for grouping RoPE."""
    axis = torch.arange(side, dtype=torch.float32, device=device)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    boxes, frames = [], []
    for tile in layouts:
        frame = int(tile["frame"])
        x0, y0, x1, y1 = map(float, tile["box"])
        if not (0 <= frame < frame_count and 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError(f"Invalid video tile: {tile}")
        boxes.append((x0, y0, x1, y1))
        frames.append(frame)
    if sorted(set(frames)) != list(range(frame_count)) or frames != sorted(frames):
        raise ValueError("Video tiles must cover all frames in native frame-major order")
    boxes = torch.tensor(boxes, dtype=torch.float32, device=device)
    temporal = torch.tensor(frames, dtype=torch.float32, device=device)[:, None].expand(-1, side * side)
    y = boxes[:, 1, None] * side + (yy.flatten()[None] + .5) * (boxes[:, 3] - boxes[:, 1])[:, None] - .5
    x = boxes[:, 0, None] * side + (xx.flatten()[None] + .5) * (boxes[:, 2] - boxes[:, 0])[:, None] - .5
    return torch.stack((temporal, y, x), -1).reshape(1, -1, 3)
