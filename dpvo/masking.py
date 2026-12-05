import torch
import torch.nn.functional as F


def masked_patch_centers(mask, image, resolution, patch_size):
    """Return blocked feature cells and legal source centers in (y, x) order."""
    mask = torch.as_tensor(mask, device=image.device)
    if mask.shape != image.shape[-2:]:
        raise ValueError(f"Expected an H x W mask matching {tuple(image.shape[-2:])}, got {tuple(mask.shape)}")

    # Preserve even one masked pixel, then cover the whole feature-space patch.
    blocked = F.max_pool2d((mask != 0)[None, None].float(), resolution, resolution)
    radius = patch_size // 2
    blocked = F.max_pool2d(blocked, patch_size, stride=1, padding=radius)[0, 0].bool()
    margin = max(1, radius)
    centers = (~blocked[margin:-margin, margin:-margin]).nonzero() + margin
    return blocked, centers


def blocked_observations(mask_buffer, frame_indices, xy):
    """Look up target patch centers in the same ring buffer as the feature maps."""
    _, h, w = mask_buffer.shape
    x, y = (xy[0].float() + 0.5).floor().long().unbind(dim=-1)
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    return inside & mask_buffer[frame_indices % len(mask_buffer), y.clamp(0, h-1), x.clamp(0, w-1)]
