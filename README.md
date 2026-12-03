# lerobot_policy_act_resize

This plugin provides a modified ACT policy where you can set the camera size before they get feeded to the actual ACT policy.

## Install

Into the same environment as LeRobot (0.7.0 or newer):

```bash
uv pip install git+https://github.com/TornaxO7/lerobot_policy_act_resize
```

## Train

```bash
lerobot-train \
  --policy.type=act_resize \
  --policy.resize_shapes='{"camera1": [360, 640], "camera2": [240, 320]}' \
  ...   # every other ACT argument, unchanged
```

- Sizes are `[height, width]`.
- The camera name is taken from the dataset.
- Cameras not named keep their recorded size.

`lerobot-train` finds the plugin by itself: it imports every installed distribution whose name
starts with `lerobot_policy_`.

## Deploy

`resize_shapes` is saved in the checkpoint's `config.json`, and the resize is part of the policy, so
a loaded checkpoint resizes exactly as it did in training — from whatever size the camera delivers.

The plugin has to be installed wherever the checkpoint is loaded, and imported before loading,
because only `lerobot-train` imports plugins by itself:

```python
import lerobot_policy_act_resize  # registers the policy type "act_resize"
```

or, for every installed plugin at once:

```python
from lerobot.utils.import_utils import register_third_party_plugins

register_third_party_plugins()
```

Without either, loading fails on the unknown policy type rather than running at the wrong size.

## Develop

```bash
uv sync
uv run pytest
uv run mypy
uv run ruff check && uv run ruff format --check
```
