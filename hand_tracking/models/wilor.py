import os
import sys
from collections.abc import Callable
from contextlib import chdir
from dataclasses import dataclass
from itertools import batched

import numpy as np

from hand_tracking import LOCAL
from hand_tracking.models.download import prepare_wilor


@dataclass
class Hand:
    side: str
    confidence: float
    xy: np.ndarray


def crop_to_image(joints: np.ndarray, crop: dict) -> np.ndarray:
    """Map joints from a WiLoR crop to image pixels, as WiLoR's own evaluation does."""
    if joints.shape != (21, 2) or not np.isfinite(joints).all():
        raise ValueError("Expected 21 finite WiLoR joints")
    # WiLoR mirrors left crops to fit its right-hand model.
    mirror = (1 if crop["right"] else -1, 1)
    return joints * mirror * crop["box_size"] + crop["box_center"]


def _detect_crops(images, detector, cfg, dataset_type):
    import torch

    if not images:
        return
    results = detector(images, conf=0.3, verbose=False)
    boxes = [result.boxes.data for result in results]
    per_frame = torch.cat(boxes).cpu().split([len(box) for box in boxes])
    for frame, (image, rows) in enumerate(zip(images, per_frame, strict=True)):
        data = rows.numpy()
        dataset = dataset_type(cfg, image, data[:, :4], data[:, 5], rescale_factor=2.0)
        for index, confidence in enumerate(data[:, 4]):
            yield frame, float(confidence), dataset[index]


def load_wilor() -> Callable[[list[np.ndarray]], list[list[Hand]]]:
    try:
        import torch
    except ModuleNotFoundError as error:
        raise RuntimeError("Run WiLoR in the GPU environment on a Linux GPU node.") from error

    if not torch.cuda.is_available():
        raise RuntimeError("WiLoR requires an NVIDIA GPU with CUDA.")
    root = prepare_wilor()
    mano = root / "mano_data" / "MANO_RIGHT.pkl"
    if not mano.is_file() or not mano.stat().st_size:
        raise FileNotFoundError(f"Place your licensed MANO file at {mano}")

    config = LOCAL / "yolo"
    config.mkdir(mode=0o700, exist_ok=True)
    os.environ.update(
        PYGLET_HEADLESS="true",
        PYOPENGL_PLATFORM="egl",
        YOLO_CONFIG_DIR=str(config),
        YOLO_AUTOINSTALL="false",
        YOLO_OFFLINE="true",
    )
    from ultralytics import YOLO

    sys.path.insert(0, str(root))
    try:
        from wilor.datasets.vitdet_dataset import ViTDetDataset
        from wilor.models import load_wilor as load_model

        # The pinned loader resolves MANO files relative to the working directory.
        with chdir(root):
            model, cfg = load_model(
                "pretrained_models/wilor_final.ckpt", "pretrained_models/model_config.yaml"
            )
    finally:
        sys.path.remove(str(root))

    model.to("cuda").eval()
    detector = YOLO(str(root / "pretrained_models" / "detector.pt")).to("cuda")

    @torch.inference_mode()
    def infer(images: list[np.ndarray]) -> list[list[Hand]]:
        hands = [[] for _ in images]
        crops = _detect_crops(images, detector, cfg, ViTDetDataset)
        for items in batched(crops, 16):
            pixels = torch.from_numpy(np.stack([crop["img"] for _, _, crop in items]))
            output = model({"img": pixels.to("cuda")})
            predicted = output["pred_keypoints_2d"].cpu().numpy()
            for (frame, confidence, crop), joints in zip(items, predicted, strict=True):
                side = "right" if crop["right"] else "left"
                hands[frame].append(Hand(side, confidence, crop_to_image(joints, crop)))
        return hands

    return infer
