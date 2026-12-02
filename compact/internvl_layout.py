import torch


def compact_inputs(embeddings, input_ids, attention_mask, labels, tokens, anchors, context_id):
    if input_ids.shape[0] != 1:
        raise ValueError("Video compression supports per-device batch size 1")
    selected = input_ids[0] == context_id
    locations = torch.nonzero(selected, as_tuple=False).flatten()
    if anchors.numel() != len(tokens) or anchors.min() < 0 or anchors.max() >= len(locations):
        raise ValueError("Invalid visual anchors")
    keep_visual = torch.zeros_like(selected)
    keep_visual[locations[anchors]] = True
    active = attention_mask[0].bool() if attention_mask is not None else torch.ones_like(selected)
    keep = active & (~selected | keep_visual)
    packed = embeddings[:, keep].clone()
    packed[:, selected[keep]] = tokens.to(packed.dtype)[None]
    mask = torch.ones(packed.shape[:2], device=packed.device, dtype=torch.long)
    targets = None if labels is None else labels[:, keep].clone()
    if targets is not None:
        targets[:, selected[keep]] = -100
    return packed, mask, mask.cumsum(-1) - 1, targets
