import torch
from torch import nn

from hit_finding.instrument import Instrument

STRIDE = 8  # Pixels between neighboring cells of the last feature map.


def _layer(channels: int, output: int, size: int = 3, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(channels, output, size, stride, size // 2, bias=False),
        nn.BatchNorm2d(output),
        nn.ReLU(),
    )


class HitNetwork(nn.Module):
    """Predict the hit curve and velocity of every key from a video of the keys.

    Convolutions look at each image and how it differs from the ones beside it. What they see
    is held until the next image, so every frame rate has the same time steps. A recurrent
    network then follows each key through time. All keys share the same weights.
    """

    def __init__(self, instrument: Instrument, hold: int, features: int = 64) -> None:
        super().__init__()
        self.hold = hold
        self.look = nn.Sequential(
            _layer(3, 24, size=5, stride=2),
            _layer(24, 48, stride=2),
            _layer(48, features),
            _layer(features, features, stride=2),
            _layer(features, features),
        )
        self.follow = nn.GRU(features, features, batch_first=True, bidirectional=True)
        self.answer = nn.Linear(2 * features, 2)
        self.register_buffer("weights", torch.from_numpy(instrument.weights(STRIDE)))

    @torch.autocast("cuda", torch.float16)
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Take gray images as (batch, count, height, width), return (batch, 2, keys, time)."""
        batch, count = images.shape[:2]
        images = images.half()
        change = images.diff(dim=1)
        still = torch.zeros_like(images[:, :1])
        views = [images - 127.5, torch.cat([still, change], 1), torch.cat([change, still], 1)]
        # GPUs are faster when the three views of a pixel are next to each other in memory.
        views = torch.stack(views, 4).flatten(0, 1).permute(0, 3, 1, 2) / 255
        seen = self.look(views).flatten(2) @ self.weights
        keys = seen.unflatten(0, (batch, count)).permute(0, 3, 1, 2).flatten(0, 1)
        answers = self.answer(self.follow(keys.repeat_interleave(self.hold, 1))[0]).float()
        return answers.unflatten(0, (batch, -1)).permute(0, 3, 1, 2)


class MotionDetector(nn.Module):
    """A baseline without training. A key's curve is how much the picture changes there."""

    def __init__(self, instrument: Instrument, hold: int) -> None:
        super().__init__()
        self.hold = hold
        self.register_buffer("weights", torch.from_numpy(instrument.weights(STRIDE)))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        change = images.float().diff(dim=1).abs() / 255
        motion = nn.functional.avg_pool2d(change, STRIDE + 1, STRIDE, STRIDE // 2).flatten(2)
        curves = (motion @ self.weights).transpose(1, 2).repeat_interleave(self.hold, 2)
        # Move each change half a time step later, to the middle between its two images.
        curves = nn.functional.avg_pool1d(nn.functional.pad(curves, (1, self.hold)), 2, 1)
        return torch.stack([curves.logit(eps=1e-6), torch.zeros_like(curves)], 1)
