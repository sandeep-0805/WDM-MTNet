"""Synchronized spatial and photometric augmentations for polyp images and masks."""

import random
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from preprocessing import resize_image_and_mask


class PolypTrainTransform:
    """
    Dependency-light, synchronized train augmentation pipeline using PIL + NumPy.

    Includes geometric transforms (applied jointly to image and mask) and
    endoscopy-relevant photometric perturbations (brightness, contrast, gamma,
    subtle Gaussian blur/noise) that simulate WLI/NBI/motion-blur shifts.
    """

    def __init__(
        self,
        image_size: Tuple[int, int] = (352, 352),
        hflip_prob: float = 0.5,
        vflip_prob: float = 0.5,
        rotate_deg: float = 25.0,
        scale_range: Tuple[float, float] = (0.85, 1.15),
        color_jitter_prob: float = 0.5,
        blur_prob: float = 0.2,
    ) -> None:
        self.image_size = image_size
        self.hflip_prob = hflip_prob
        self.vflip_prob = vflip_prob
        self.rotate_deg = rotate_deg
        self.scale_range = scale_range
        self.color_jitter_prob = color_jitter_prob
        self.blur_prob = blur_prob

    def __call__(
        self, image: np.ndarray, mask: Optional[np.ndarray]
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        pil_img = Image.fromarray(image)
        pil_mask = Image.fromarray(mask) if mask is not None else None

        if random.random() < self.hflip_prob:
            pil_img = pil_img.transpose(Image.FLIP_LEFT_RIGHT)
            if pil_mask is not None:
                pil_mask = pil_mask.transpose(Image.FLIP_LEFT_RIGHT)

        if random.random() < self.vflip_prob:
            pil_img = pil_img.transpose(Image.FLIP_TOP_BOTTOM)
            if pil_mask is not None:
                pil_mask = pil_mask.transpose(Image.FLIP_TOP_BOTTOM)

        if self.rotate_deg > 0:
            angle = random.uniform(-self.rotate_deg, self.rotate_deg)
            pil_img = pil_img.rotate(angle, resample=Image.BILINEAR)
            if pil_mask is not None:
                pil_mask = pil_mask.rotate(angle, resample=Image.NEAREST)

        # Random scale-crop around center
        scale = random.uniform(*self.scale_range)
        w, h = pil_img.size
        if abs(scale - 1.0) > 1e-2:
            new_w, new_h = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
            pil_img = pil_img.resize((new_w, new_h), resample=Image.BILINEAR)
            if pil_mask is not None:
                pil_mask = pil_mask.resize((new_w, new_h), resample=Image.NEAREST)

            if scale > 1.0:
                left = random.randint(0, new_w - w)
                top = random.randint(0, new_h - h)
                pil_img = pil_img.crop((left, top, left + w, top + h))
                if pil_mask is not None:
                    pil_mask = pil_mask.crop((left, top, left + w, top + h))
            else:
                canvas_img = Image.new("RGB", (w, h), (0, 0, 0))
                left = (w - new_w) // 2
                top = (h - new_h) // 2
                canvas_img.paste(pil_img, (left, top))
                pil_img = canvas_img
                if pil_mask is not None:
                    canvas_mask = Image.new("L", (w, h), 0)
                    canvas_mask.paste(pil_mask, (left, top))
                    pil_mask = canvas_mask

        # Photometric perturbations (image only)
        if random.random() < self.color_jitter_prob:
            pil_img = ImageEnhance.Brightness(pil_img).enhance(random.uniform(0.8, 1.2))
            pil_img = ImageEnhance.Contrast(pil_img).enhance(random.uniform(0.8, 1.2))
            pil_img = ImageEnhance.Color(pil_img).enhance(random.uniform(0.85, 1.15))

        if random.random() < self.blur_prob:
            pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.2)))

        out_img = np.array(pil_img, dtype=np.uint8)
        out_mask = np.array(pil_mask, dtype=np.uint8) if pil_mask is not None else None
        return resize_image_and_mask(out_img, out_mask, self.image_size)


class PolypEvalTransform:
    """Deterministic resizing transform for validation and testing."""

    def __init__(self, image_size: Tuple[int, int] = (352, 352)) -> None:
        self.image_size = image_size

    def __call__(
        self, image: np.ndarray, mask: Optional[np.ndarray]
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        return resize_image_and_mask(image, mask, self.image_size)
