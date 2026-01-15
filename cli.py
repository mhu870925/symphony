#!/usr/bin/env python3
import argparse
import math
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter


try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    cv2 = None


@dataclass
class PipelineConfig:
    outline: bool = True
    dither: bool = False
    k16: int = 12
    k32: int = 24
    k64: int = 48
    target_ratio: float = 0.8
    head_ratio: float = 0.55
    head_bulge_k: float = 0.6
    body_squash: float = 1.2
    posterize_levels: int = 4


def load_rgba(path: str) -> Image.Image:
    image = Image.open(path).convert("RGBA")
    return image


def estimate_mask(image: Image.Image) -> np.ndarray:
    alpha = np.array(image.getchannel("A"))
    if alpha.max() > 0:
        return (alpha > 0).astype(np.uint8)

    rgb = np.array(image.convert("RGB"))
    if cv2 is not None:
        mask = np.zeros(rgb.shape[:2], np.uint8)
        h, w = mask.shape
        rect = (int(w * 0.05), int(h * 0.05), int(w * 0.9), int(h * 0.9))
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        cv2.grabCut(rgb, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
        mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0)
        return mask.astype(np.uint8)

    border = np.concatenate(
        [
            rgb[0, :, :],
            rgb[-1, :, :],
            rgb[:, 0, :],
            rgb[:, -1, :],
        ],
        axis=0,
    )
    bg = border.mean(axis=0)
    dist = np.linalg.norm(rgb.astype(np.float32) - bg.astype(np.float32), axis=2)
    return (dist > 20).astype(np.uint8)


def crop_and_pad(image: Image.Image, mask: np.ndarray, target_ratio: float) -> tuple[Image.Image, np.ndarray]:
    coords = np.column_stack(np.where(mask > 0))
    if coords.size == 0:
        return image, mask
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    pad = int(max(image.size) * 0.02)
    x_min = max(0, x_min - pad)
    y_min = max(0, y_min - pad)
    x_max = min(mask.shape[1] - 1, x_max + pad)
    y_max = min(mask.shape[0] - 1, y_max + pad)
    crop = image.crop((x_min, y_min, x_max + 1, y_max + 1))
    mask_crop = mask[y_min : y_max + 1, x_min : x_max + 1]

    crop_w, crop_h = crop.size
    square_size = int(math.ceil(max(crop_w, crop_h) / target_ratio))
    canvas = Image.new("RGBA", (square_size, square_size), (0, 0, 0, 0))
    mask_canvas = np.zeros((square_size, square_size), dtype=np.uint8)
    offset_x = (square_size - crop_w) // 2
    offset_y = (square_size - crop_h) // 2
    canvas.paste(crop, (offset_x, offset_y))
    mask_canvas[offset_y : offset_y + crop_h, offset_x : offset_x + crop_w] = mask_crop
    return canvas, mask_canvas


def bilinear_sample(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    x0 = np.floor(x).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y0 = np.floor(y).astype(np.int32)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x0 = np.clip(x0, 0, w - 1)
    y0 = np.clip(y0, 0, h - 1)
    wa = (x1 - x) * (y1 - y)
    wb = (x1 - x) * (y - y0)
    wc = (x - x0) * (y1 - y)
    wd = (x - x0) * (y - y0)
    sampled = (
        image[y0, x0] * wa[..., None]
        + image[y1, x0] * wb[..., None]
        + image[y0, x1] * wc[..., None]
        + image[y1, x1] * wd[..., None]
    )
    return sampled


def deform_chibi(image: Image.Image, mask: np.ndarray, config: PipelineConfig) -> tuple[Image.Image, np.ndarray]:
    rgba = np.array(image).astype(np.float32)
    h, w = rgba.shape[:2]
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    cx = (w - 1) / 2.0

    head_h = int(h * config.head_ratio)
    t = np.zeros_like(yy, dtype=np.float32)
    t[:head_h] = (yy[:head_h] / max(head_h - 1, 1)) * 2.0 - 1.0
    scale = np.ones_like(yy, dtype=np.float32)
    scale[:head_h] = 1.0 / (1.0 + config.head_bulge_k * (1.0 - t[:head_h] ** 2))
    x_in = cx + (xx - cx) * scale

    y0 = int(h * config.head_ratio)
    y_in = yy.astype(np.float32)
    if y0 < h:
        t_body = (yy[y0:] - y0) / max(h - y0 - 1, 1)
        smooth = t_body * t_body * (3.0 - 2.0 * t_body)
        y_in_body = y0 + (yy[y0:] - y0) * (1.0 - smooth + smooth / config.body_squash)
        y_in[y0:] = y_in_body

    warped = bilinear_sample(rgba, x_in, y_in)
    warped = np.clip(warped, 0, 255).astype(np.uint8)
    warped_img = Image.fromarray(warped, "RGBA")

    mask_f = mask.astype(np.float32)
    warped_mask = bilinear_sample(mask_f[..., None], x_in, y_in)[..., 0]
    warped_mask = (warped_mask > 0.5).astype(np.uint8)
    return warped_img, warped_mask


def cartoonize(image: Image.Image, config: PipelineConfig) -> Image.Image:
    rgb = np.array(image.convert("RGB"))
    if cv2 is not None:
        filtered = cv2.bilateralFilter(rgb, d=7, sigmaColor=50, sigmaSpace=50)
    else:
        filtered = np.array(image.filter(ImageFilter.MedianFilter(size=3)).convert("RGB"))
    levels = config.posterize_levels
    step = 255 / (levels - 1)
    poster = np.round(filtered / step) * step
    poster = np.clip(poster, 0, 255).astype(np.uint8)
    return Image.fromarray(poster, "RGB")


def pixelate(image: Image.Image, size: int, dither: bool) -> Image.Image:
    resample = Image.BOX
    small = image.resize((size, size), resample=resample)
    if dither:
        small = small.convert("P", dither=Image.FLOYDSTEINBERG).convert("RGBA")
    else:
        small = small.convert("RGBA")
    return small


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb / 255.0
    mask = rgb > 0.04045
    rgb = np.where(mask, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    rgb *= 100.0
    x = rgb[..., 0] * 0.4124 + rgb[..., 1] * 0.3576 + rgb[..., 2] * 0.1805
    y = rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
    z = rgb[..., 0] * 0.0193 + rgb[..., 1] * 0.1192 + rgb[..., 2] * 0.9505
    x /= 95.047
    y /= 100.0
    z /= 108.883
    xyz = np.stack([x, y, z], axis=-1)
    epsilon = 0.008856
    kappa = 903.3
    f = np.where(xyz > epsilon, np.cbrt(xyz), (kappa * xyz + 16) / 116)
    l = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([l, a, b], axis=-1)


def kmeans_lab(rgb: np.ndarray, k: int, max_iter: int = 10) -> tuple[np.ndarray, np.ndarray]:
    if rgb.shape[0] == 0:
        return rgb, np.zeros((0,), dtype=np.int32)
    lab = rgb_to_lab(rgb.astype(np.float32))
    n = lab.shape[0]
    k = min(k, n)
    indices = np.random.choice(n, k, replace=False)
    centers = lab[indices]
    for _ in range(max_iter):
        distances = np.linalg.norm(lab[:, None, :] - centers[None, :, :], axis=2)
        labels = np.argmin(distances, axis=1)
        new_centers = np.array(
            [lab[labels == i].mean(axis=0) if np.any(labels == i) else centers[i] for i in range(k)]
        )
        if np.allclose(new_centers, centers):
            centers = new_centers
            break
        centers = new_centers
    return centers, labels


def apply_palette(image: Image.Image, mask: np.ndarray, k: int) -> Image.Image:
    rgba = np.array(image)
    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3]
    coords = np.column_stack(np.where(mask > 0))
    if coords.size == 0:
        return image
    pixels = rgb[coords[:, 0], coords[:, 1]]
    centers, labels = kmeans_lab(pixels.astype(np.float32), k)
    lab_centers = centers

    def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
        l, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
        fy = (l + 16) / 116
        fx = fy + (a / 500)
        fz = fy - (b / 200)
        x = np.where(fx ** 3 > 0.008856, fx ** 3, (116 * fx - 16) / 903.3)
        y = np.where(l > 8, ((l + 16) / 116) ** 3, l / 903.3)
        z = np.where(fz ** 3 > 0.008856, fz ** 3, (116 * fz - 16) / 903.3)
        x *= 95.047
        y *= 100.0
        z *= 108.883
        x /= 100.0
        y /= 100.0
        z /= 100.0
        r = x * 3.2406 + y * -1.5372 + z * -0.4986
        g = x * -0.9689 + y * 1.8758 + z * 0.0415
        b = x * 0.0557 + y * -0.204 + z * 1.057
        rgb = np.stack([r, g, b], axis=-1)
        rgb = np.where(rgb > 0.0031308, 1.055 * (rgb ** (1 / 2.4)) - 0.055, rgb * 12.92)
        rgb = np.clip(rgb, 0, 1)
        return (rgb * 255).astype(np.uint8)

    palette = lab_to_rgb(lab_centers)
    quantized = rgb.copy()
    quantized[coords[:, 0], coords[:, 1]] = palette[labels]
    out = np.dstack([quantized, alpha])
    return Image.fromarray(out, "RGBA")


def dilate(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask, 1, mode="constant")
    dilated = np.zeros_like(mask)
    for dy in range(3):
        for dx in range(3):
            dilated = np.maximum(dilated, padded[dy : dy + mask.shape[0], dx : dx + mask.shape[1]])
    return dilated


def apply_outline(image: Image.Image, mask: np.ndarray) -> Image.Image:
    rgba = np.array(image)
    dilated = dilate(mask)
    outline = (dilated > 0) & (mask == 0)
    out = rgba.copy()
    h, w = mask.shape
    for y in range(h):
        for x in range(w):
            if not outline[y, x]:
                continue
            neighbors = []
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] > 0:
                        neighbors.append(rgba[ny, nx, :3])
            if neighbors:
                color = np.mean(neighbors, axis=0) * 0.35
            else:
                color = np.array([0, 0, 0])
            out[y, x, :3] = np.clip(color, 0, 255)
            out[y, x, 3] = 255
    return Image.fromarray(out, "RGBA")


def majority_filter(image: Image.Image, mask: np.ndarray) -> Image.Image:
    rgba = np.array(image)
    h, w = mask.shape
    out = rgba.copy()
    for y in range(h):
        for x in range(w):
            neighbors = []
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and rgba[ny, nx, 3] > 0:
                        neighbors.append(tuple(rgba[ny, nx]))
            if not neighbors:
                continue
            counts = {}
            for color in neighbors:
                counts[color] = counts.get(color, 0) + 1
            majority = max(counts, key=counts.get)
            out[y, x] = np.array(majority, dtype=np.uint8)
    return Image.fromarray(out, "RGBA")


def prepare_image(image: Image.Image, config: PipelineConfig) -> tuple[Image.Image, np.ndarray]:
    mask = estimate_mask(image)
    cropped, mask = crop_and_pad(image, mask, config.target_ratio)
    warped, mask = deform_chibi(cropped, mask, config)
    cartoon = cartoonize(warped, config).convert("RGBA")
    cartoon.putalpha(warped.getchannel("A"))
    return cartoon, mask


def render_size(
    image: Image.Image,
    mask: np.ndarray,
    size: int,
    k: int,
    config: PipelineConfig,
) -> Image.Image:
    resized_mask = Image.fromarray((mask * 255).astype(np.uint8), "L").resize(
        (size, size), resample=Image.NEAREST
    )
    mask_small = (np.array(resized_mask) > 0).astype(np.uint8)
    pixel = pixelate(image, size, config.dither)
    pixel = apply_palette(pixel, mask_small, k)
    if config.outline:
        pixel = apply_outline(pixel, mask_small)
    pixel = majority_filter(pixel, mask_small)
    return pixel


def validate_output(image: Image.Image, size: int) -> None:
    if image.size != (size, size):
        raise ValueError(f"Output size mismatch: expected {size}x{size}, got {image.size}")
    alpha = np.array(image.getchannel("A"))
    if np.all(alpha == 255):
        raise ValueError("Alpha channel appears fully opaque; expected transparency preservation.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate clean pixel art sprites in 16/32/64 sizes.")
    parser.add_argument("--in", dest="input_path", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--sizes", nargs="+", type=int, default=[16, 32, 64])
    parser.add_argument("--no-outline", action="store_true")
    parser.add_argument("--dither", action="store_true")
    parser.add_argument("--k16", type=int, default=12)
    parser.add_argument("--k32", type=int, default=24)
    parser.add_argument("--k64", type=int, default=48)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    config = PipelineConfig(
        outline=not args.no_outline,
        dither=args.dither,
        k16=args.k16,
        k32=args.k32,
        k64=args.k64,
    )
    image = load_rgba(args.input_path)
    base, mask = prepare_image(image, config)
    size_to_k = {16: config.k16, 32: config.k32, 64: config.k64}
    for size in args.sizes:
        k = size_to_k.get(size, config.k64)
        output = render_size(base, mask, size, k, config)
        out_path = os.path.join(args.outdir, f"out_{size}.png")
        output.save(out_path)
        validate_output(output, size)


if __name__ == "__main__":
    main()
