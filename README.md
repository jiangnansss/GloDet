# Glomerular Detect

Lightweight MMDetection-based inference code for glomerular detection on whole-slide images.

This repository is extracted from a kidney pathology instance segmentation project. It keeps the required local `mmdet`, `mmcv`, `mmcv_custom`, and model config files, and provides a single clean inference entrypoint for `.sdpc` and `.svs` slides.

## Repository Layout

```text
Glomerular_detect/
  inference.py
  configs/
    _base_/
    swin/
  mmdet/
  mmcv/
  mmcv_custom/
  requirement.txt
  README.md
```

Weights are intentionally not included. Place your checkpoint outside the repo or under a local ignored directory such as `pretrain_weights/`.

## Environment

The original project was developed around an early MMDetection 2.x stack. The most reproducible environment from the training logs is:

```text
Python 3.8
CUDA 11.1
PyTorch 1.10.0 + cu111
TorchVision 0.11.0 + cu111
MMCV-full 1.3.16 or 1.4.0
MMDetection 2.11.0 local source
```

Install the Python dependencies:

```bash
pip install -r requirement.txt
pip install -e .
```

For `.sdpc` slides, you must also install the vendor/local SDPC reader that exposes:

```python
from sdpc import Sdpc
```

For `.svs` slides, install OpenSlide at both system and Python levels. For example, on Ubuntu:

```bash
sudo apt-get install openslide-tools
pip install openslide-python
```

## Model

Default config:

```text
configs/swin/mask_rcnn_swin_tiny_patch4_window7_mstrain_480-800_adamw_1x_coco.py
```

The model is a single-class `Mask R-CNN + Swin-T + FPN` detector. The class name in the local dataset code is `glo`.

## Inference

Run on one slide:

```bash
python inference.py \
  --input /path/to/slide.sdpc \
  --checkpoint /path/to/anno2025.pth \
  --output-dir outputs \
  --device cuda:0
```

Run on a directory recursively:

```bash
python inference.py \
  --input /path/to/slides \
  --checkpoint /path/to/anno2025.pth \
  --output-dir outputs \
  --device cuda:0
```

The script:

1. Opens `.sdpc` or `.svs` slides.
2. Selects a slide level close to `1.64 um/pixel` by default, roughly a 5x thumbnail.
3. Reads the thumbnail and resizes it to the target microns-per-pixel when slide metadata allows that.
4. Splits the thumbnail into left and right halves to keep inference memory lower.
5. Runs MMDetection on each half.
6. Maps detection boxes back to level-0 slide coordinates.
7. Saves cropped glomeruli and a JSON file with coordinates and scores.

Important options:

```text
--target-mpp 1.64       Target thumbnail resolution in um/pixel.
--score-thr 0.9         Minimum detection confidence.
--thumbnail-level N     Force a slide level instead of automatic level choice.
--base-mpp X            Override level-0 mpp when slide metadata is missing.
--crop-level N          Slide level used for saved crops. Default: 0.
--no-save-crops         Only write JSON results.
```

Output example:

```text
outputs/
  slide_name/
    slide_name_detections.json
    crops/
      slide_name_000001_x1_y1_x2_y2_score0.987.png
```

## Notes

- The checkpoint is not bundled in this repository.
- SDPC metadata differs between scanners. If automatic level selection looks wrong, pass `--base-mpp` or `--thumbnail-level`.
- The detector uses bounding boxes for crop extraction. Mask predictions are produced by the model but are not required for this crop-oriented workflow.

