"""Pre- and post-processors for ACT with resizing.

Resizing happens inside the policy, so the processors are ACT's own. LeRobot looks this function up
by naming convention (`processor_<type>.make_<type>_pre_post_processors`) for policies it does not
know, which is why it exists even though it only delegates.
"""

from __future__ import annotations

from lerobot.policies.act.processor_act import make_act_pre_post_processors
from lerobot.processor import PolicyProcessorPipeline
from torch import Tensor

from .configuration_act_resize import ACTResizeConfig


def make_act_resize_pre_post_processors(
    config: ACTResizeConfig,
    dataset_stats: dict[str, dict[str, Tensor]] | None = None,
) -> tuple[PolicyProcessorPipeline, PolicyProcessorPipeline]:
    """Build ACT's processors for this policy.

    Args:
        config: The policy config.
        dataset_stats: Normalization statistics of the dataset.

    Returns:
        The pre-processor and post-processor.
    """
    processors: tuple[PolicyProcessorPipeline, PolicyProcessorPipeline] = make_act_pre_post_processors(
        config, dataset_stats=dataset_stats
    )
    return processors
