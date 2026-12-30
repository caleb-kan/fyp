import torch
from torch import nn

from hit_finding.keyboard import KEYS, key_weights

STRIDE = 8  # Pixels between neighboring cells of the last feature map.


def _layer(channels: int, output: int, size: int = 3, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(channels, output, size, stride, size // 2, bias=False),
        nn.BatchNorm2d(output),
        nn.ReLU(),
    )


class HitNetwork(nn.Module):
    """Predict the hit curve and velocity of every key from a video of the keyboard.

    Convolutions look at each image and how it differs from the ones beside it. What they see
    is held until the next image, so every frame rate has the same time steps. A recurrent
    network then follows each key through time. All keys share the same weights.
    """

    def __init__(self, hold: int, features: int = 64) -> None:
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
        self.register_buffer("weights", torch.from_numpy(key_weights(STRIDE)))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Take gray images as (batch, count, height, width), return (batch, 2, keys, time)."""
        batch, count = images.shape[:2]
        images = images.float() / 255 - 0.5
        change = images.diff(dim=1)
        still = torch.zeros_like(images[:, :1])
        views = [images, torch.cat([still, change], 1), torch.cat([change, still], 1)]
        seen = self.look(torch.stack(views, 2).flatten(0, 1)).flatten(2) @ self.weights
        keys = seen.unflatten(0, (batch, count)).permute(0, 3, 1, 2).flatten(0, 1)
        answers = self.answer(self.follow(keys.repeat_interleave(self.hold, 1))[0])
        return answers.unflatten(0, (batch, len(KEYS))).permute(0, 3, 1, 2)
