from __future__ import annotations

import torch
from conftest import HEAD, WRIST, WRIST_SHAPE, make_config, make_observation, make_training_batch, record_backbone_sizes
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class

from lerobot_policy_act_resize import ACTResizePolicy
from lerobot_policy_act_resize.modeling_act_resize import resize_image

RESIZED_HEAD = (32, 48)
WRIST_SIZE = WRIST_SHAPE[1:]


def test_training_sees_the_resized_camera_and_leaves_the_others(policy):
    sizes = record_backbone_sizes(policy)
    policy.train()

    loss, _ = policy.forward(make_training_batch())
    loss.backward()

    assert sizes == [RESIZED_HEAD, WRIST_SIZE]


def test_inference_with_action_chunking_sees_the_same_sizes(policy):
    sizes = record_backbone_sizes(policy)

    action = policy.select_action(make_observation())

    assert action.shape == (1, 4)
    assert sizes == [RESIZED_HEAD, WRIST_SIZE]


def test_inference_with_temporal_ensembling_sees_the_same_sizes():
    policy = ACTResizePolicy(make_config(n_action_steps=1, temporal_ensemble_coeff=0.01))
    sizes = record_backbone_sizes(policy)

    policy.select_action(make_observation())
    policy.select_action(make_observation())

    assert sizes == [RESIZED_HEAD, WRIST_SIZE] * 2


def test_the_callers_batch_is_not_modified(policy):
    observation = make_observation()
    head = observation[HEAD]

    policy.select_action(observation)

    assert observation[HEAD] is head
    assert observation[HEAD].shape[-2:] == (64, 96)


def test_a_checkpoint_keeps_its_shapes_and_loads_as_this_policy(policy, tmp_path):
    policy.save_pretrained(tmp_path)

    config = PreTrainedConfig.from_pretrained(tmp_path)
    assert config.type == "act_resize"
    assert config.resize_shapes == {HEAD: list(RESIZED_HEAD)}

    assert get_policy_class("act_resize") is ACTResizePolicy
    loaded = ACTResizePolicy.from_pretrained(tmp_path)
    sizes = record_backbone_sizes(loaded)
    loaded.select_action(make_observation())
    assert sizes == [RESIZED_HEAD, WRIST_SIZE]


def test_resize_keeps_leading_dimensions():
    image = torch.rand(2, 3, 3, 64, 96)

    assert resize_image(image, 32, 48).shape == (2, 3, 3, 32, 48)


def test_resize_at_the_target_size_returns_the_image_itself():
    image = torch.rand(1, 3, 32, 48)

    assert resize_image(image, 32, 48) is image


def test_area_resize_averages_pixels():
    image = torch.tensor([[[[0.0, 1.0], [1.0, 0.0]]]])

    assert torch.allclose(resize_image(image, 1, 1), torch.tensor([[[[0.5]]]]))


def test_wrist_is_untouched_by_resize(policy):
    observation = make_observation()

    assert policy._resized(observation)[WRIST] is observation[WRIST]
