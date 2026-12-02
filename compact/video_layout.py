import math
import types

import torch


def install_grid_layout(model):
    original_pool = model.get_2dPool
    original_grid = model.add_token_per_grid
    pending = []

    def pooled(self, features, stride=2):
        dense = original_pool(features, stride=stride)
        if not self._compact_enabled:
            return dense
        ratios = self._compact_active_ratios
        if ratios is None or len(ratios) != 1:
            raise RuntimeError("Set one COMPACT retention ratio before video forward")
        frames, per_frame, hidden = dense.shape
        side = math.isqrt(per_frame)
        if side * side != per_frame or frames != 64 or stride != 2:
            raise ValueError("LLaVA-Video requires 64 frames and stride-2 square pooled grids; "
                             f"got frames={frames}, tokens_per_frame={per_frame}, stride={stride}. "
                             "Evaluation must use force_sample=True.")
        compact, anchors = self.compact_token_processor(
            dense.reshape(-1, hidden),
            frame_count=frames,
            grid_height=side,
            grid_width=side,
            retention_ratio=float(ratios[0]),
        )
        pending.append((compact, anchors, frames, side))
        return dense

    def grid(self, features):
        if not self._compact_enabled:
            return original_grid(features)
        if not pending:
            raise RuntimeError("Compressed video features were not produced before grid formatting")
        compact, anchors, frames, side = pending.pop(0)
        rows = anchors.div(side, rounding_mode="floor")
        newline = (
            self.get_model()
            .image_newline.to(device=compact.device, dtype=compact.dtype)
            .unsqueeze(0)
        )
        output = []
        for row in range(frames * side):
            output.append(compact[rows == row])
            output.append(newline)
        return torch.cat(output, dim=0)

    model.get_2dPool = types.MethodType(pooled, model)
    model.add_token_per_grid = types.MethodType(grid, model)
