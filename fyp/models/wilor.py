import os
import sys
from collections.abc import Callable
from contextlib import chdir
from dataclasses import dataclass
from itertools import batched

import numpy as np

from fyp import LOCAL
from fyp.models.assets import prepare_wilor


@dataclass
class Hand:
    side: str
    confidence: float
    xyz: np.ndarray
    xy: np.ndarray


def project(xyz: np.ndarray, image_size: np.ndarray, focal_length: float) -> np.ndarray:
    if xyz.shape != (21, 3) or not np.isfinite(xyz).all() or (xyz[:, 2] <= 0).any():
        raise ValueError("Expected 21 finite WiLoR joints in front of the camera")
    return xyz[:, :2] / xyz[:, 2:] * focal_length + image_size / 2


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
    from torch.utils.data import default_collate

    if not torch.cuda.is_available():
        raise RuntimeError("WiLoR requires an NVIDIA GPU with CUDA.")
    root = LOCAL / "WiLoR"
    mano = root / "mano_data" / "MANO_RIGHT.pkl"
    if not mano.is_file() or not mano.stat().st_size:
        raise FileNotFoundError(f"Place your licensed MANO file at {mano}")
    prepare_wilor()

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
        from wilor.utils.renderer import cam_crop_to_full

        # The pinned loader resolves MANO files relative to the working directory.
        with chdir(root):
            model, cfg = load_model(
                "pretrained_models/wilor_final.ckpt", "pretrained_models/model_config.yaml"
            )
    finally:
        sys.path.remove(str(root))

    model.to("cuda").eval()
    detector = YOLO(str(root / "pretrained_models" / "detector.pt")).to("cuda")
    focal_scale = cfg.EXTRA.FOCAL_LENGTH / cfg.MODEL.IMAGE_SIZE

    @torch.inference_mode()
    def infer(images: list[np.ndarray]) -> list[list[Hand]]:
        hands = [[] for _ in images]
        crops = _detect_crops(images, detector, cfg, ViTDetDataset)
        for items in batched(crops, 16):
            batch = default_collate([crop for _, _, crop in items])
            output = model({"img": batch["img"].to("cuda")})
            camera = output["pred_cam"].cpu()
            joints = output["pred_keypoints_3d"].cpu()
            # WiLoR mirrors left crops to fit its right-hand model.
            sign = 2 * batch["right"] - 1
            camera[:, 1] *= sign
            joints[:, :, 0] *= sign[:, None]
            size = batch["img_size"].float()
            focal = focal_scale * size.amax(dim=1)
            translation = cam_crop_to_full(
                camera, batch["box_center"].float(), batch["box_size"].float(), size, focal
            )
            xyz = (joints + translation[:, None]).numpy()
            for i, (frame, confidence, crop) in enumerate(items):
                side = "right" if crop["right"] else "left"
                xy = project(xyz[i], crop["img_size"], float(focal[i]))
                hands[frame].append(Hand(side, confidence, xyz[i], xy))
        return hands

    return infer
