"""A tiny ACT on CPU: small images, a one-layer transformer and no pretrained backbone download."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from lerobot.configs.types import FeatureType, PolicyFeature

from lerobot_policy_act_resize import ACTResizeConfig, ACTResizePolicy

HEAD = "observation.images.head"
WRIST = "observation.images.wrist"
HEAD_SHAPE = (3, 64, 96)
WRIST_SHAPE = (3, 48, 64)
STATE_DIM = 4
ACTION_DIM = 4
CHUNK_SIZE = 5


def make_config(**overrides: Any) -> ACTResizeConfig:
    settings: dict[str, Any] = {
        "input_features": {
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,)),
            HEAD: PolicyFeature(type=FeatureType.VISUAL, shape=HEAD_SHAPE),
            WRIST: PolicyFeature(type=FeatureType.VISUAL, shape=WRIST_SHAPE),
        },
        "output_features": {"action": PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))},
        "device": "cpu",
        "push_to_hub": False,
        "pretrained_backbone_weights": None,
        "chunk_size": CHUNK_SIZE,
        "n_action_steps": CHUNK_SIZE,
        "dim_model": 32,
        "n_heads": 2,
        "dim_feedforward": 64,
        "n_encoder_layers": 1,
        "n_decoder_layers": 1,
        "n_vae_encoder_layers": 1,
        "latent_dim": 8,
        "resize_shapes": {"head": [32, 48]},
    }
    settings.update(overrides)
    return ACTResizeConfig(**settings)


def make_observation(batch_size: int = 1) -> dict[str, torch.Tensor]:
    return {
        "observation.state": torch.randn(batch_size, STATE_DIM),
        HEAD: torch.rand(batch_size, *HEAD_SHAPE),
        WRIST: torch.rand(batch_size, *WRIST_SHAPE),
    }


def make_training_batch(batch_size: int = 2) -> dict[str, torch.Tensor]:
    batch = make_observation(batch_size)
    batch["action"] = torch.randn(batch_size, CHUNK_SIZE, ACTION_DIM)
    batch["action_is_pad"] = torch.zeros(batch_size, CHUNK_SIZE, dtype=torch.bool)
    return batch


def record_backbone_sizes(policy: ACTResizePolicy) -> list[tuple[int, int]]:
    """Collect the (height, width) of every image the backbone receives, in call order."""
    sizes: list[tuple[int, int]] = []

    def hook(_module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        sizes.append((int(args[0].shape[-2]), int(args[0].shape[-1])))

    policy.model.backbone.register_forward_pre_hook(hook)
    return sizes


@pytest.fixture
def policy() -> ACTResizePolicy:
    torch.manual_seed(0)
    return ACTResizePolicy(make_config())
