"""LeRobot ACT policy that resizes chosen cameras before the vision backbone.

Importing this package registers the policy type `act_resize`. `lerobot-train` imports it by
itself (any installed distribution named `lerobot_policy_*`); anything else that loads a checkpoint
must import it, or call `lerobot.utils.import_utils.register_third_party_plugins()`, first.
"""

from .configuration_act_resize import ACTResizeConfig
from .modeling_act_resize import ACTResizePolicy
from .processor_act_resize import make_act_resize_pre_post_processors

__all__ = ["ACTResizeConfig", "ACTResizePolicy", "make_act_resize_pre_post_processors"]
