"""Configuration for ACT with per-camera resizing.

No `from __future__ import annotations` here: draccus reads the field types to parse the command
line and `config.json`, and resolves them from the class itself.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.utils.constants import OBS_IMAGES

IMAGE_PREFIX = OBS_IMAGES + "."  # "observation.images."
SHAPE_DIMS = 2


def camera_key(camera: str) -> str:
    """Turn a camera name into the feature key the dataset uses.

    Args:
        camera: `head` or `observation.images.head`.

    Returns:
        The full feature key, e.g. `observation.images.head`.
    """
    return camera if camera.startswith(IMAGE_PREFIX) else IMAGE_PREFIX + camera


def normalize_resize_shapes(shapes: Mapping[str, Sequence[int]]) -> dict[str, list[int]]:
    """Check resize shapes and key them by full feature key.

    Args:
        shapes: Camera -> [height, width], cameras named short or in full.

    Returns:
        The same shapes, keyed by full feature key.

    Raises:
        ValueError: If a shape is not two positive integers, or a camera is named twice.
    """
    normalized: dict[str, list[int]] = {}
    for camera, shape in shapes.items():
        # bool is an int to Python, and `[true, 360]` in a YAML string is a typo, not a size.
        valid = len(shape) == SHAPE_DIMS and all(
            isinstance(value, int) and not isinstance(value, bool) and value > 0 for value in shape
        )
        if not valid:
            raise ValueError(f"resize_shapes[{camera!r}] must be [height, width] as two positive integers, got {shape}")
        key = camera_key(camera)
        if key in normalized:
            raise ValueError(f"resize_shapes names camera {key!r} twice")
        normalized[key] = [int(shape[0]), int(shape[1])]
    return normalized


@PreTrainedConfig.register_subclass("act_resize")
@dataclass
class ACTResizeConfig(ACTConfig):
    """ACT, with chosen cameras resized before they reach the vision backbone.

    Everything ACT takes is taken unchanged; this adds `resize_shapes`. The resize is part of the
    policy, so it is saved in the checkpoint's `config.json` and a deployed policy resizes exactly
    as the trained one did, from whatever size the camera delivers.

    From the command line:

        lerobot-train --policy.type=act_resize --policy.resize_shapes='{"head": [360, 640]}' ...

    Args:
        resize_shapes: Camera -> [height, width]. A camera is named as in the dataset, either short
            (`head`) or in full (`observation.images.head`). Cameras not named reach the backbone at
            their recorded size.
    """

    resize_shapes: dict[str, list[int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the shapes as soon as the config exists, before any dataset is loaded."""
        super().__post_init__()
        self.resize_shapes = normalize_resize_shapes(self.resize_shapes)

    def validate_features(self) -> None:
        """Refuse a camera the dataset does not have.

        Called once the dataset's features are known. A misspelled camera would otherwise be
        silently left at full size, which is the problem this policy exists to avoid.

        Raises:
            ValueError: If `resize_shapes` names a camera that is not an image feature.
        """
        super().validate_features()
        unknown = sorted(set(self.resize_shapes) - set(self.image_features))
        if unknown:
            raise ValueError(
                f"resize_shapes names cameras this dataset does not have: {unknown}. "
                f"Its cameras are: {sorted(self.image_features) or 'none'}"
            )
