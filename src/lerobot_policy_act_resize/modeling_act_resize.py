"""ACT with chosen cameras resized before the vision backbone.

ACT collects its camera images in exactly two places, `forward` (training) and
`predict_action_chunk` (inference, which `select_action` and temporal ensembling both go through).
Resizing there means training and deployment see the same input without either having to know.
"""

from __future__ import annotations

from typing import Any

from lerobot.policies.act.modeling_act import ACTPolicy
from torch import Tensor
from torch.nn import functional

from .configuration_act_resize import ACTResizeConfig

IMAGE_DIMS = 3  # channels, height, width


def resize_image(image: Tensor, height: int, width: int) -> Tensor:
    """Resize the last two dimensions of an image tensor.

    Area interpolation averages the source pixels each target pixel covers, which is the right
    filter for shrinking and avoids the aliasing bilinear interpolation produces at large factors.

    Args:
        image: `(..., C, H, W)`, any number of leading dimensions.
        height: Target height.
        width: Target width.

    Returns:
        `(..., C, height, width)`, or `image` itself when it already has that size.
    """
    if tuple(image.shape[-2:]) == (height, width):
        return image
    leading = image.shape[:-IMAGE_DIMS]
    flat = image.reshape(-1, *image.shape[-IMAGE_DIMS:])
    resized = functional.interpolate(flat, size=(height, width), mode="area")
    return resized.reshape(*leading, *resized.shape[-IMAGE_DIMS:])


class ACTResizePolicy(ACTPolicy):
    """ACT that resizes the cameras named in `config.resize_shapes` before using them."""

    config_class = ACTResizeConfig
    name = "act_resize"

    config: ACTResizeConfig

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, Any]]:
        """Compute the training loss on resized images.

        Args:
            batch: A training batch.

        Returns:
            ACT's loss and loss dict.
        """
        loss: tuple[Tensor, dict[str, Any]] = super().forward(self._resized(batch))
        return loss

    def predict_action_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        """Predict a chunk of actions from resized images.

        Args:
            batch: An observation batch.

        Returns:
            ACT's action chunk.
        """
        actions: Tensor = super().predict_action_chunk(self._resized(batch))
        return actions

    def _resized(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Return a shallow copy of `batch` with the configured cameras resized."""
        if not self.config.resize_shapes:
            return batch
        resized = dict(batch)
        for key, (height, width) in self.config.resize_shapes.items():
            resized[key] = resize_image(batch[key], height, width)
        return resized
