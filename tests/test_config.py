from __future__ import annotations

from dataclasses import dataclass

import draccus
import pytest
from conftest import make_config
from lerobot.configs.policies import PreTrainedConfig

from lerobot_policy_act_resize import ACTResizeConfig, ACTResizePolicy
from lerobot_policy_act_resize.configuration_act_resize import normalize_resize_shapes


@dataclass
class TrainLike:
    """The shape of lerobot-train's config as far as the policy is concerned: a `policy` choice field."""

    policy: PreTrainedConfig | None = None


def test_command_line_selects_the_policy_and_parses_the_shapes():
    config = draccus.parse(
        TrainLike,
        args=["--policy.type=act_resize", '--policy.resize_shapes={"head": [360, 640], "wrist": [240, 320]}'],
    )

    assert isinstance(config.policy, ACTResizeConfig)
    assert config.policy.type == "act_resize"
    assert config.policy.resize_shapes == {
        "observation.images.head": [360, 640],
        "observation.images.wrist": [240, 320],
    }


def test_short_and_full_camera_names_mean_the_same_camera():
    assert normalize_resize_shapes({"head": [1, 2], "observation.images.wrist": (3, 4)}) == {
        "observation.images.head": [1, 2],
        "observation.images.wrist": [3, 4],
    }


def test_naming_a_camera_twice_is_refused():
    with pytest.raises(ValueError, match="twice"):
        normalize_resize_shapes({"head": [1, 2], "observation.images.head": [3, 4]})


@pytest.mark.parametrize("shape", [[360], [360, 640, 3], [0, 640], [-1, 640], [360.5, 640], [True, 640]])
def test_a_shape_that_is_not_two_positive_integers_is_refused(shape):
    with pytest.raises(ValueError, match=r"\[height, width\]"):
        make_config(resize_shapes={"head": shape})


def test_a_camera_the_dataset_does_not_have_is_refused():
    with pytest.raises(ValueError, match="front"):
        ACTResizePolicy(make_config(resize_shapes={"front": [32, 48]}))


def test_no_shapes_is_plain_act():
    assert make_config(resize_shapes={}).resize_shapes == {}
