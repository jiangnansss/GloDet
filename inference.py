"""Glomerular detection on SDPC/SVS whole-slide images.

This script is intentionally self-contained and parameterized. It keeps the
core behavior of the original `inference_kidney_to_labels_40x.py` script:

1. read a low-resolution slide thumbnail,
2. split the thumbnail into left/right halves,
3. run MMDetection inference on each half,
4. map detections back to level-0 slide coordinates,
5. optionally save cropped glomerular regions.

The default thumbnail resolution is 1.64 um/pixel, which is approximately a
5x view. When slide metadata is available, the script chooses the closest
native slide level and resizes it to the requested target mpp.
"""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from tqdm import tqdm

from mmdet.apis import inference_detector, init_detector


SUPPORTED_EXTENSIONS = {".sdpc", ".svs"}
DEFAULT_CONFIG = (
    "configs/swin/"
    "mask_rcnn_swin_tiny_patch4_window7_mstrain_480-800_adamw_1x_coco.py"
)


@dataclass
class Detection:
    """Detection mapped to level-0 slide coordinates."""

    box: Tuple[int, int, int, int]
    score: float
    crop_path: Optional[str] = None


class SlideReader:
    """Small common interface for SDPC and OpenSlide readers."""

    def __init__(self, path: Path):
        self.path = path

    @property
    def level_dimensions(self) -> Sequence[Tuple[int, int]]:
        """Return `(width, height)` for each slide level."""
        raise NotImplementedError

    @property
    def level_downsamples(self) -> Sequence[float]:
        """Return the level-0 downsample factor for each level."""
        base_w, _ = self.level_dimensions[0]
        return [base_w / max(1, w) for w, _ in self.level_dimensions]

    @property
    def base_mpp(self) -> Optional[float]:
        """Return level-0 microns-per-pixel when the backend exposes it."""
        return None

    def read_region_bgr(
        self, location: Tuple[int, int], level: int, size: Tuple[int, int]
    ) -> np.ndarray:
        """Read a region and return a BGR uint8 array for MMDetection/OpenCV."""
        raise NotImplementedError

    def close(self) -> None:
        """Release backend resources if the reader supports it."""
        return None


class SdpcReader(SlideReader):
    """Reader adapter for scanners supported by the local `sdpc` package."""

    def __init__(self, path: Path):
        super().__init__(path)
        try:
            from sdpc import Sdpc
        except ImportError as exc:
            raise ImportError(
                "SDPC inference requires a local package exposing "
                "`from sdpc import Sdpc`."
            ) from exc
        self.slide = Sdpc(str(path))

    @property
    def level_dimensions(self) -> Sequence[Tuple[int, int]]:
        return [tuple(map(int, dim)) for dim in self.slide.level_dimensions]

    @property
    def base_mpp(self) -> Optional[float]:
        # In the original project, `scale` is used as the scanner pixel size
        # indicator. It is usually 0.25 or 0.5 um/pixel for renal SDPC slides.
        try:
            value = self.slide.sdpc.contents.picHead.contents.scale
            return float(value) if value else None
        except Exception:
            return None

    def read_region_bgr(
        self, location: Tuple[int, int], level: int, size: Tuple[int, int]
    ) -> np.ndarray:
        region = self.slide.read_region(location, level, size)
        image = np.asarray(region)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.shape[-1] == 4:
            image = image[:, :, :3]
        return ensure_uint8(image)


class SvsReader(SlideReader):
    """Reader adapter for SVS and other OpenSlide-compatible formats."""

    def __init__(self, path: Path):
        super().__init__(path)
        try:
            import openslide
        except ImportError as exc:
            raise ImportError(
                "SVS inference requires openslide-python and the OpenSlide "
                "system library."
            ) from exc
        self.openslide = openslide
        self.slide = openslide.OpenSlide(str(path))

    @property
    def level_dimensions(self) -> Sequence[Tuple[int, int]]:
        return [tuple(map(int, dim)) for dim in self.slide.level_dimensions]

    @property
    def level_downsamples(self) -> Sequence[float]:
        return [float(v) for v in self.slide.level_downsamples]

    @property
    def base_mpp(self) -> Optional[float]:
        props = self.slide.properties
        mpp_x = props.get(self.openslide.PROPERTY_NAME_MPP_X)
        mpp_y = props.get(self.openslide.PROPERTY_NAME_MPP_Y)
        values = [float(v) for v in (mpp_x, mpp_y) if v]
        if values:
            return sum(values) / len(values)
        return None

    def read_region_bgr(
        self, location: Tuple[int, int], level: int, size: Tuple[int, int]
    ) -> np.ndarray:
        rgba = self.slide.read_region(location, level, size)
        rgb = np.asarray(rgba.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def close(self) -> None:
        self.slide.close()


def ensure_uint8(image: np.ndarray) -> np.ndarray:
    """Convert a backend image to uint8 without changing normal uint8 images."""
    if image.dtype == np.uint8:
        return image
    image = np.clip(image, 0, 255)
    return image.astype(np.uint8)


def open_slide(path: Path) -> SlideReader:
    """Create the proper reader from a slide extension."""
    suffix = path.suffix.lower()
    if suffix == ".sdpc":
        return SdpcReader(path)
    if suffix == ".svs":
        return SvsReader(path)
    raise ValueError(f"Unsupported slide extension: {path.suffix}")


def collect_slides(inputs: Sequence[str]) -> List[Path]:
    """Collect slide files from paths, directories, or simple glob patterns."""
    slides: List[Path] = []
    for item in inputs:
        path = Path(item)
        if any(char in item for char in "*?[]"):
            slides.extend(Path().glob(item))
        elif path.is_dir():
            for ext in SUPPORTED_EXTENSIONS:
                slides.extend(path.rglob(f"*{ext}"))
        elif path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            slides.append(path)
    return sorted({p.resolve() for p in slides})


def choose_thumbnail_level(
    slide: SlideReader,
    target_mpp: float,
    forced_level: Optional[int],
    base_mpp_override: Optional[float],
    fallback_level: int,
) -> Tuple[int, float, Optional[float]]:
    """Choose a native level close to the target mpp.

    Returns:
        `(level, level_downsample, base_mpp)`.
    """
    downsamples = list(slide.level_downsamples)
    if forced_level is not None:
        validate_level(forced_level, downsamples)
        return forced_level, downsamples[forced_level], base_mpp_override or slide.base_mpp

    base_mpp = base_mpp_override or slide.base_mpp
    if base_mpp:
        level_mpps = [base_mpp * downsample for downsample in downsamples]
        level = min(range(len(level_mpps)), key=lambda i: abs(level_mpps[i] - target_mpp))
        return level, downsamples[level], base_mpp

    # Metadata-free fallback. Level 3 matches the historical SDPC scripts.
    level = min(fallback_level, len(downsamples) - 1)
    return level, downsamples[level], None


def validate_level(level: int, downsamples: Sequence[float]) -> None:
    """Raise a clear error for invalid slide levels."""
    if level < 0 or level >= len(downsamples):
        raise ValueError(f"Invalid level {level}; slide has {len(downsamples)} levels.")


def read_target_thumbnail(
    slide: SlideReader,
    level: int,
    level_downsample: float,
    base_mpp: Optional[float],
    target_mpp: float,
) -> Tuple[np.ndarray, float, float]:
    """Read and optionally resize the detection thumbnail.

    Returns:
        `(thumbnail_bgr, coordinate_scale_to_level0, effective_mpp)`.
    """
    width, height = slide.level_dimensions[level]
    thumbnail = slide.read_region_bgr((0, 0), level, (width, height))

    effective_mpp = base_mpp * level_downsample if base_mpp else None
    resize_scale = 1.0
    if effective_mpp and abs(effective_mpp - target_mpp) / target_mpp > 0.05:
        # Pixel size is proportional to mpp. A native 2.0 mpp image must be
        # enlarged by 2.0 / 1.64 to approximate a 1.64 mpp thumbnail.
        resize_scale = effective_mpp / target_mpp
        thumbnail = cv2.resize(
            thumbnail,
            dsize=(0, 0),
            fx=resize_scale,
            fy=resize_scale,
            interpolation=cv2.INTER_AREA if resize_scale < 1 else cv2.INTER_LINEAR,
        )
        effective_mpp = target_mpp

    coordinate_scale = level_downsample / resize_scale
    return thumbnail, coordinate_scale, effective_mpp or (level_downsample / resize_scale)


def run_split_inference(model, thumbnail: np.ndarray, score_thr: float) -> List[Tuple[Tuple[float, float, float, float], float]]:
    """Run inference on left/right thumbnail halves and merge box coordinates."""
    height, width = thumbnail.shape[:2]
    split_x = width // 2
    halves = [(thumbnail[:, :split_x], 0), (thumbnail[:, split_x:], split_x)]
    detections: List[Tuple[Tuple[float, float, float, float], float]] = []

    for image_half, offset_x in halves:
        if image_half.size == 0:
            continue
        result = inference_detector(model, image_half)
        bbox_result = result[0] if isinstance(result, tuple) else result
        class_boxes = bbox_result[0] if bbox_result else []

        for box in class_boxes:
            score = float(box[4])
            if score < score_thr:
                continue
            x1, y1, x2, y2 = map(float, box[:4])
            detections.append(((x1 + offset_x, y1, x2 + offset_x, y2), score))

    return detections


def map_box_to_level0(
    box: Tuple[float, float, float, float],
    coordinate_scale: float,
    slide_size: Tuple[int, int],
) -> Tuple[int, int, int, int]:
    """Map a thumbnail-space box to clamped level-0 coordinates."""
    width, height = slide_size
    x1, y1, x2, y2 = box
    mapped = (
        int(round(x1 * coordinate_scale)),
        int(round(y1 * coordinate_scale)),
        int(round(x2 * coordinate_scale)),
        int(round(y2 * coordinate_scale)),
    )
    x1_i = max(0, min(width - 1, mapped[0]))
    y1_i = max(0, min(height - 1, mapped[1]))
    x2_i = max(x1_i + 1, min(width, mapped[2]))
    y2_i = max(y1_i + 1, min(height, mapped[3]))
    return x1_i, y1_i, x2_i, y2_i


def save_crop(
    slide: SlideReader,
    output_dir: Path,
    slide_stem: str,
    index: int,
    detection: Detection,
    crop_level: int,
) -> str:
    """Save one detected glomerular crop and return its relative path."""
    downsample = slide.level_downsamples[crop_level]
    x1, y1, x2, y2 = detection.box
    crop_width = max(1, int(math.ceil((x2 - x1) / downsample)))
    crop_height = max(1, int(math.ceil((y2 - y1) / downsample)))
    crop = slide.read_region_bgr((x1, y1), crop_level, (crop_width, crop_height))

    crop_dir = output_dir / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    filename = (
        f"{slide_stem}_{index:06d}_{x1}_{y1}_{x2}_{y2}_"
        f"score{detection.score:.3f}.png"
    )
    crop_path = crop_dir / filename
    cv2.imwrite(str(crop_path), crop)
    return str(crop_path.relative_to(output_dir))


def process_slide(args: argparse.Namespace, model, slide_path: Path) -> None:
    """Process one slide and write JSON/crops into its output subdirectory."""
    slide = open_slide(slide_path)
    try:
        level, level_downsample, base_mpp = choose_thumbnail_level(
            slide=slide,
            target_mpp=args.target_mpp,
            forced_level=args.thumbnail_level,
            base_mpp_override=args.base_mpp,
            fallback_level=args.fallback_thumbnail_level,
        )
        validate_level(args.crop_level, slide.level_downsamples)

        thumbnail, coordinate_scale, effective_mpp = read_target_thumbnail(
            slide=slide,
            level=level,
            level_downsample=level_downsample,
            base_mpp=base_mpp,
            target_mpp=args.target_mpp,
        )

        raw_detections = run_split_inference(model, thumbnail, args.score_thr)
        slide_size = slide.level_dimensions[0]
        detections = [
            Detection(
                box=map_box_to_level0(box, coordinate_scale, slide_size),
                score=score,
            )
            for box, score in raw_detections
        ]

        slide_output_dir = args.output_dir / slide_path.stem
        slide_output_dir.mkdir(parents=True, exist_ok=True)

        if args.save_crops:
            for index, detection in enumerate(detections, start=1):
                detection.crop_path = save_crop(
                    slide=slide,
                    output_dir=slide_output_dir,
                    slide_stem=slide_path.stem,
                    index=index,
                    detection=detection,
                    crop_level=args.crop_level,
                )

        write_detection_json(
            output_dir=slide_output_dir,
            slide_path=slide_path,
            thumbnail_level=level,
            coordinate_scale=coordinate_scale,
            effective_mpp=effective_mpp,
            detections=detections,
        )
    finally:
        slide.close()


def write_detection_json(
    output_dir: Path,
    slide_path: Path,
    thumbnail_level: int,
    coordinate_scale: float,
    effective_mpp: float,
    detections: Sequence[Detection],
) -> None:
    """Write one JSON file containing all level-0 detections."""
    payload = {
        "slide": str(slide_path),
        "thumbnail_level": thumbnail_level,
        "thumbnail_to_level0_scale": coordinate_scale,
        "thumbnail_mpp": effective_mpp,
        "detections": [
            {
                "bbox_level0_xyxy": list(det.box),
                "score": det.score,
                "crop_path": det.crop_path,
            }
            for det in detections
        ],
    }
    output_path = output_dir / f"{slide_path.stem}_detections.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Detect glomeruli on SDPC/SVS slides using MMDetection."
    )
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="Slide file(s), directories, or glob patterns.",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to the trained MMDetection checkpoint. Weight files are not bundled.",
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help="MMDetection config path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for JSON results and optional crops.",
    )
    parser.add_argument("--device", default="cuda:0", help="Inference device.")
    parser.add_argument("--score-thr", type=float, default=0.9, help="Score threshold.")
    parser.add_argument(
        "--target-mpp",
        type=float,
        default=1.64,
        help="Target thumbnail microns-per-pixel, roughly 5x by default.",
    )
    parser.add_argument(
        "--base-mpp",
        type=float,
        default=None,
        help="Override level-0 microns-per-pixel when metadata is missing.",
    )
    parser.add_argument(
        "--thumbnail-level",
        type=int,
        default=None,
        help="Force a native slide level for detection instead of auto-selecting.",
    )
    parser.add_argument(
        "--fallback-thumbnail-level",
        type=int,
        default=3,
        help="Level used when no mpp metadata is available.",
    )
    parser.add_argument(
        "--crop-level",
        type=int,
        default=0,
        help="Slide level used for saved crops.",
    )
    parser.add_argument(
        "--no-save-crops",
        dest="save_crops",
        action="store_false",
        help="Only save detection JSON; do not save cropped images.",
    )
    parser.set_defaults(save_crops=True)
    return parser


def main() -> None:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    slides = collect_slides(args.input)
    if not slides:
        raise FileNotFoundError("No .sdpc or .svs slides were found from --input.")

    model = init_detector(args.config, args.checkpoint, device=args.device)
    model.eval()

    with torch.no_grad():
        for slide_path in tqdm(slides, desc="Slides"):
            try:
                process_slide(args, model, slide_path)
            except Exception as exc:
                print(f"[ERROR] {slide_path}: {exc}")


if __name__ == "__main__":
    main()

