"""Image/mask preprocessing, BKAI color-mask decoding, and morphological edge targets."""

from typing import Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def load_rgb_image(path: str) -> np.ndarray:
    """Load an RGB image as uint8 HxWx3 numpy array."""
    with Image.open(path) as img:
        return np.array(img.convert("RGB"), dtype=np.uint8)


def load_binary_mask(path: str, threshold: int = 127) -> np.ndarray:
    """Load a binary segmentation mask as uint8 HxW array with values in {0, 1}."""
    with Image.open(path) as mask_img:
        gray = np.array(mask_img.convert("L"), dtype=np.uint8)
    return (gray > threshold).astype(np.uint8)


def decode_bkai_neopolyp_mask(
    path: str, min_channel_val: int = 100, dominance_margin: int = 30
) -> Tuple[np.ndarray, int]:
    """
    Decode BKAI-IGH NeoPolyp RGB mask into binary mask and pathology label.

    BKAI-IGH color convention:
      - Black: Background
      - Green: Non-neoplastic polyp -> cls_label = 0
      - Red:   Neoplastic polyp     -> cls_label = 1

    Returns:
      binary_mask: uint8 HxW in {0, 1}
      cls_label: 0 (non-neoplastic), 1 (neoplastic), or -1 if no polyp pixels exist.
    """
    with Image.open(path) as mask_img:
        rgb = np.array(mask_img.convert("RGB"), dtype=np.int16)

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    neoplastic_pixels = (r > min_channel_val) & (r - g > dominance_margin) & (r - b > dominance_margin)
    non_neoplastic_pixels = (g > min_channel_val) & (g - r > dominance_margin) & (g - b > dominance_margin)

    # Fallback for grayscale-only edge cases or mixed JPEG compression boundary pixels
    any_fg = (rgb.max(axis=-1) > min_channel_val)
    binary_mask = (neoplastic_pixels | non_neoplastic_pixels | any_fg).astype(np.uint8)

    neo_count = int(neoplastic_pixels.sum())
    non_neo_count = int(non_neoplastic_pixels.sum())
    if neo_count == 0 and non_neo_count == 0:
        cls_label = -1
    elif neo_count >= non_neo_count:
        cls_label = 1
    else:
        cls_label = 0

    return binary_mask, cls_label


def extract_boundary_mask(mask: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    """
    Extract morphological boundary band from binary ground-truth mask(s).

    Args:
      mask: Tensor of shape (B, 1, H, W) or (1, H, W) with values in [0, 1].
    Returns:
      Boundary tensor of the same shape in [0, 1].
    """
    squeeze_batch = False
    if mask.dim() == 3:
        mask = mask.unsqueeze(0)
        squeeze_batch = True

    pad = kernel_size // 2
    dilated = F.max_pool2d(mask.float(), kernel_size=kernel_size, stride=1, padding=pad)
    eroded = -F.max_pool2d(-mask.float(), kernel_size=kernel_size, stride=1, padding=pad)
    edge = torch.clamp(dilated - eroded, min=0.0, max=1.0)

    return edge.squeeze(0) if squeeze_batch else edge


def normalize_image_tensor(
    image: np.ndarray,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> torch.Tensor:
    """Convert uint8 HxWx3 numpy image to normalized float32 CxHxW tensor."""
    img_f = image.astype(np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    img_norm = (img_f - mean_arr) / std_arr
    return torch.from_numpy(np.transpose(img_norm, (2, 0, 1))).contiguous()


def mask_to_tensor(mask: np.ndarray) -> torch.Tensor:
    """Convert uint8 HxW mask to float32 1xHxW tensor."""
    return torch.from_numpy(mask.astype(np.float32)).unsqueeze(0).contiguous()


def resize_image_and_mask(
    image: np.ndarray,
    mask: Optional[np.ndarray],
    target_size: Tuple[int, int],
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Resize RGB image (bilinear) and binary mask (nearest) to (H, W)."""
    target_h, target_w = target_size
    pil_img = Image.fromarray(image).resize((target_w, target_h), resample=Image.BILINEAR)
    resized_img = np.array(pil_img, dtype=np.uint8)

    if mask is None:
        return resized_img, None

    pil_mask = Image.fromarray(mask).resize((target_w, target_h), resample=Image.NEAREST)
    resized_mask = (np.array(pil_mask, dtype=np.uint8) > 0).astype(np.uint8)
    return resized_img, resized_mask
