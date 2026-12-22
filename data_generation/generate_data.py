"""Synthetic counterfeit logo & authentic variation generator (SDXL Img2Img + post-defects)."""
import argparse
import os
import random
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageChops, ImageEnhance, ImageFilter

TYPO_VARIANTS = {
    "Nike": ["NYKE", "NIKY", "N1KE", "NIIE", "NKE", "Hyke"],
    "Adidas": ["ABIBAS", "ADIDASS", "AD1DAS", "ADIDAS.", "Adldas"],
    "Converse": ["CORNVERSE", "CONVERE", "CONVESE", "CONVERSE."],
    "Fila": ["FILLA", "HILA", "F1LA", "FILA.", "FAIL", "FIILA"],
    "New Balance": ["NEW BALARCE", "NEW BALENCE", "NEW BALANCE.", "NEWB ALANCE"],
    "Jordan": ["JORDON", "JORDAH", "J0RDAN", "JORDAN.", "JORDEN"],
}

BRAND_PROMPTS = {
    "Converse": [
        "A high-quality macro photo of a Converse circular patch, missing the star in the middle, canvas texture, detailed stitching",
        "Close-up of a vintage sneaker logo spelled 'Cornverse', realistic fabric weave, natural soft lighting, 8k photo",
        "An authentic looking shoe label with a typo 'Convese', detailed embroidery texture, realistic shadows",
        "Macro shot of a dirty worn-out Converse logo, star is distorted, realistic cotton material",
    ],
    "Adidas": [
        "Macro photo of an Adidas logo on fabric, spelled 'Abibas', 3D embroidery texture, realistic thread details",
        "Close up of a sports shoe label with 4 stripes, realistic leather texture, professional product photography",
        "High resolution shot of an Adidas heel tab, typo 'Adidass', leather grain texture, studio lighting",
    ],
    "Nike": [
        "A photorealistic macro shot of a leather sneaker heel, embroidered Nike logo spelled 'Niky', detailed leather grain, 8k resolution",
        "Close-up of a rubber Nike swoosh logo on a shoe, the swoosh is too thick and distorted, realistic rubber texture, soft lighting",
        "High quality product photo of a sneaker heel, typo 'Nik' missing the 'e', heavy stitching texture, sharp focus",
        "Macro photography of a Nike logo on fabric, spelled 'NIIE' with double I, realistic mesh texture, cinematic lighting",
    ],
    "Fila": [
        "Macro photo of a Fila sneaker tongue, embroidered logo spelled 'Filla' with double l, high detailed fabric texture",
        "Close-up of a Fila rubber logo patch, the letter 'F' is disconnected, realistic shoe material, studio light",
        "Photorealistic shot of a sneaker heel, typo 'Hila' instead of Fila, leather texture, intricate stitching details",
    ],
    "New Balance": [
        "High-quality macro photo of a New Balance 'N' logo on suede, missing the diagonal slashes, realistic suede texture",
        "Close-up of a sneaker heel tab, embroidered text 'New Balarce', detailed fabric weave, natural lighting",
        "A photorealistic shot of a New Balance logo, the 'N' is backwards, rich leather texture, 8k depth of field",
    ],
    "Jordan": [
        "Macro photo of a plastic Jordan heel tab, the Jumpman logo has a distorted silhouette, realistic glossy plastic texture, studio light",
        "Close-up of an embroidered Jumpman logo on leather, missing fingers on the hand, high detailed texture, 8k photo",
        "Photorealistic shot of a Jordan wing logo embossed on leather, spelled 'Jordon', sharp details, natural shadow",
        "High resolution close-up of a sneaker heel, fake Jordan logo with distorted legs, tumbled leather texture",
    ],
}


def make_image_low_quality(img: Image.Image) -> Image.Image:
    """Apply downscale/upscale compression blur and Gaussian noise to simulate phone captures."""
    w, h = img.size
    degraded = img.copy()
    degraded = degraded.resize((max(1, int(w / 2.5)), max(1, int(h / 2.5))), resample=Image.BILINEAR)
    degraded = degraded.resize((w, h), resample=Image.BICUBIC)
    degraded = degraded.filter(ImageFilter.GaussianBlur(radius=0.8))
    arr = np.array(degraded)
    noise = np.random.normal(0, 12, arr.shape)
    return Image.fromarray(np.clip(arr.astype(np.int16) + noise.astype(np.int16), 0, 255).astype(np.uint8))


def force_physical_distortion(img: Image.Image) -> Image.Image:
    """Apply radial swirl warping to simulate severe print distortion."""
    from skimage.transform import swirl

    arr = np.array(img)
    distorted = swirl(arr, rotation=0, strength=2, radius=400)
    return Image.fromarray(np.clip(distorted * 255, 0, 255).astype(np.uint8))


def _mask_non_white(img: Image.Image, threshold: int = 30) -> Image.Image:
    """Rough foreground mask separating non-white logo pixels from white background."""
    arr = np.array(img.convert("RGB")).astype(np.int16)
    dist = np.abs(arr - 255).sum(axis=2)
    mask = Image.fromarray((dist > threshold).astype(np.uint8) * 255, mode="L")
    return mask.filter(ImageFilter.GaussianBlur(radius=1))


def _apply_mask_as_alpha(img: Image.Image, mask: Image.Image) -> Image.Image:
    rgba = img.convert("RGBA")
    rgba.putalpha(mask.convert("L"))
    white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    return Image.alpha_composite(white, rgba).convert("RGB")


def defect_thicken_logo(img: Image.Image) -> Image.Image:
    mask = _mask_non_white(img)
    return _apply_mask_as_alpha(img, mask.filter(ImageFilter.MaxFilter(random.choice([3, 5, 7]))))


def defect_thin_logo(img: Image.Image) -> Image.Image:
    mask = _mask_non_white(img)
    return _apply_mask_as_alpha(img, mask.filter(ImageFilter.MinFilter(random.choice([3, 5, 7]))))


def defect_partial_missing(img: Image.Image) -> Image.Image:
    mask = np.array(_mask_non_white(img)).copy()
    h, w = mask.shape
    rw = random.randint(max(1, w // 10), max(1, w // 3))
    rh = random.randint(max(1, h // 10), max(1, h // 3))
    x0 = random.randint(0, max(0, w - rw))
    y0 = random.randint(0, max(0, h - rh))
    mask[y0 : y0 + rh, x0 : x0 + rw] = 0
    return _apply_mask_as_alpha(img, Image.fromarray(mask, "L"))


def defect_double_print(img: Image.Image) -> Image.Image:
    base = img.convert("RGB")
    shifted = Image.new("RGB", base.size, (255, 255, 255))
    shifted.paste(base.copy(), (random.randint(-12, 12), random.randint(-12, 12)))
    return Image.blend(base, shifted, alpha=0.35)


def defect_color_off(img: Image.Image) -> Image.Image:
    im = img.convert("RGB")
    im = ImageEnhance.Color(im).enhance(random.uniform(0.4, 1.7))
    im = ImageEnhance.Brightness(im).enhance(random.uniform(0.85, 1.15))
    return ImageEnhance.Contrast(im).enhance(random.uniform(0.85, 1.15))


def defect_blurry_edges(img: Image.Image) -> Image.Image:
    return img.convert("RGB").filter(ImageFilter.GaussianBlur(radius=random.uniform(0.8, 1.8)))


def defect_outline(img: Image.Image) -> Image.Image:
    base = img.convert("RGB")
    mask = _mask_non_white(base).convert("L")
    dil = mask.filter(ImageFilter.MaxFilter(random.choice([5, 7, 9])))
    ring = ImageChops.subtract(dil, mask).filter(ImageFilter.GaussianBlur(radius=0.7))
    outlined = base.copy()
    outlined.paste(Image.new("RGB", base.size, (20, 20, 20)), mask=ring)
    return outlined


def defect_edge_jitter(img: Image.Image) -> Image.Image:
    base = img.convert("RGB")
    arr = np.array(_mask_non_white(base).convert("L")).astype(np.int16)
    noise = np.random.normal(0, random.uniform(18, 35), arr.shape).astype(np.int16)
    thr = random.randint(110, 150)
    jitter = ((np.clip(arr + noise, 0, 255) > thr).astype(np.uint8) * 255)
    return _apply_mask_as_alpha(base, Image.fromarray(jitter, "L").filter(ImageFilter.GaussianBlur(radius=0.6)))


def defect_missing_letter(img: Image.Image) -> Image.Image:
    base = img.convert("RGB")
    mask = np.array(_mask_non_white(base).convert("L")).copy()
    h, w = mask.shape
    rw = random.randint(max(1, w // 25), max(1, w // 10))
    rh = random.randint(max(1, h // 3), max(1, int(h * 0.9)))
    x0 = random.randint(0, max(0, w - rw))
    y0 = random.randint(0, max(0, h - rh))
    mask[y0 : y0 + rh, x0 : x0 + rw] = 0
    return _apply_mask_as_alpha(base, Image.fromarray(mask, "L"))


def _find_perspective_coeffs(pa, pb):
    matrix = []
    for p1, p2 in zip(pa, pb):
        matrix.append([p1[0], p1[1], 1, 0, 0, 0, -p2[0] * p1[0], -p2[0] * p1[1]])
        matrix.append([0, 0, 0, p1[0], p1[1], 1, -p2[1] * p1[0], -p2[1] * p1[1]])
    return np.linalg.lstsq(np.array(matrix, dtype=np.float64), np.array(pb).reshape(8), rcond=None)[0]


def defect_perspective_warp(img: Image.Image) -> Image.Image:
    base = img.convert("RGB")
    w, h = base.size
    margin = max(1, int(min(w, h) * random.uniform(0.03, 0.08)))
    src = [(0, 0), (w, 0), (w, h), (0, h)]
    dst = [
        (random.randint(-margin, margin), random.randint(-margin, margin)),
        (w + random.randint(-margin, margin), random.randint(-margin, margin)),
        (w + random.randint(-margin, margin), h + random.randint(-margin, margin)),
        (random.randint(-margin, margin), h + random.randint(-margin, margin)),
    ]
    warped = base.transform((w, h), Image.PERSPECTIVE, _find_perspective_coeffs(dst, src), resample=Image.BICUBIC)
    return warped.filter(ImageFilter.GaussianBlur(radius=0.6)) if random.random() < 0.5 else warped


POST_DEFECTS: List[Tuple[str, Callable[[Image.Image], Image.Image]]] = [
    ("thin", defect_thin_logo),
    ("thicken", defect_thicken_logo),
    ("missing", defect_partial_missing),
    ("doubleprint", defect_double_print),
    ("coloroff", defect_color_off),
    ("blur", defect_blurry_edges),
    ("perspective", defect_perspective_warp),
    ("outline", defect_outline),
    ("edgejitter", defect_edge_jitter),
    ("missingletter", defect_missing_letter),
]


def generate_authentic_variations(
    img: Image.Image,
    save_dir: Path,
    base_name: str,
    num_variations: int = 10,
    num_low_quality: int = 2,
) -> List[Tuple[Path, str]]:
    """Create mild authentic augmentations plus quality-balanced low-resolution reals."""
    save_dir.mkdir(parents=True, exist_ok=True)
    generated: List[Tuple[Path, str]] = []

    for i in range(num_variations):
        aug = img.copy().rotate(
            random.uniform(-5, 5), resample=Image.BICUBIC, expand=False, fillcolor=(255, 255, 255)
        )
        aug = ImageEnhance.Brightness(aug).enhance(random.uniform(0.95, 1.05))
        path = save_dir / f"{base_name}_real_aug_{i}.jpg"
        aug.save(path)
        generated.append((path, "Real (Augmented)"))

    for i in range(num_low_quality):
        path = save_dir / f"{base_name}_real_bad_quality_{i}.jpg"
        make_image_low_quality(img).save(path)
        generated.append((path, "Real (Low Quality)"))

    return generated


def generate_ai_fakes(
    pipe,
    img: Image.Image,
    save_dir: Path,
    base_name: str,
    brand_name: str,
    num_fakes: int = 15,
    typo_prob: float = 0.3,
) -> List[Tuple[Path, str]]:
    """Generate counterfeit variations via dual-strength SDXL Img2Img plus post-defects."""
    save_dir.mkdir(parents=True, exist_ok=True)
    prompts = BRAND_PROMPTS.get(brand_name, ["close up photo of a fake brand logo on product, realistic texture"])
    img_resized = img.resize((768, 768))
    generated: List[Tuple[Path, str]] = []

    print(f"Generating {num_fakes} synthetic counterfeit sample(s) for {brand_name}...")
    for i in range(num_fakes):
        base_prompt = random.choice(prompts)
        typo_text: Optional[str] = None
        if brand_name in TYPO_VARIANTS and random.random() < typo_prob:
            typo_text = random.choice(TYPO_VARIANTS[brand_name])
            prompt = (
                f"{base_prompt}. The logo text is misspelled and clearly reads '{typo_text}'. "
                "wrong spelling, incorrect typography, counterfeit print"
            )
            strength = random.uniform(0.70, 0.88)
            guidance = 10.0
            mode_name = "HIGH"
        else:
            prompt = base_prompt
            strength = random.uniform(0.45, 0.55)
            guidance = 8.0
            mode_name = "LOW"

        fake_img = pipe(
            prompt=f"{prompt}, ultra photorealistic, 8k raw photo, highly detailed texture, sharp focus, cinematic lighting",
            negative_prompt="cartoon, drawing, illustration, anime, vector, 2d, digital art, flat painting, clip art, low quality, blurry",
            image=img_resized,
            strength=strength,
            guidance_scale=guidance,
        ).images[0]

        defect_name, defect_fn = random.choice(POST_DEFECTS)
        fake_img = defect_fn(fake_img)

        file_suffix = ""
        if i % 10 == 9:
            fake_img = make_image_low_quality(force_physical_distortion(fake_img))
            file_suffix = "_distorted"

        typo_tag = f"_typo-{typo_text}" if typo_text else ""
        path = save_dir / f"{base_name}_fake_{i}_{mode_name}_s{strength:.2f}_{defect_name}{typo_tag}{file_suffix}.jpg"
        fake_img.save(path)
        generated.append((path, f"{mode_name} s={strength:.2f} | {defect_name}"))

    return generated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate authentic variations and SDXL counterfeit logos.")
    parser.add_argument("--source", required=True, help="Folder containing authentic source logo images.")
    parser.add_argument("--real-out", required=True, help="Output folder for authentic augmented variations.")
    parser.add_argument("--fake-out", required=True, help="Output folder for synthetic counterfeit images.")
    parser.add_argument("--brand", required=True, help="Brand name (e.g., Nike, Adidas, Converse, Fila, Jordan).")
    parser.add_argument("--num-real", type=int, default=10, help="Mild authentic variations per source logo.")
    parser.add_argument("--num-low-qual", type=int, default=2, help="Low-quality authentic variations per source logo.")
    parser.add_argument("--num-fakes", type=int, default=15, help="Synthetic counterfeit images per source logo.")
    parser.add_argument("--typo-prob", type=float, default=0.3, help="Probability of high-strength typo mode.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--skip-sdxl", action="store_true", help="Only generate authentic variations (no GPU required).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    source_dir = Path(args.source)
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    files = sorted(f for f in os.listdir(source_dir) if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")))
    if not files:
        print(f"No supported images found in {source_dir}")
        return 1

    pipe = None
    if not args.skip_sdxl:
        import torch
        from diffusers import StableDiffusionXLImg2ImgPipeline

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading SDXL Img2Img pipeline on {device}...")
        pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            use_safetensors=True,
        ).to(device)

    for idx, fname in enumerate(files, start=1):
        img = Image.open(source_dir / fname).convert("RGB")
        base_name = Path(fname).stem
        print(f"[{idx}/{len(files)}] Processing {fname}")
        generate_authentic_variations(img, Path(args.real_out), base_name, args.num_real, args.num_low_qual)
        if pipe is not None:
            generate_ai_fakes(pipe, img, Path(args.fake_out), base_name, args.brand, args.num_fakes, args.typo_prob)

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
