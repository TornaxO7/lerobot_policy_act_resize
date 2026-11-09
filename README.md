# lerobot_policy_act_resize

[LeRobot](https://github.com/huggingface/lerobot)'s ACT policy, with chosen cameras resized before
they reach the vision backbone — in training and in deployment alike, without either having to know.

ACT has no resize option: every camera goes through the ResNet at its recorded size, and a
1280×720 camera costs about eighteen times the activations of a 224×224 one. This plugin adds one
setting, `resize_shapes`, and leaves everything else ACT does unchanged.

## Install

Into the same environment as LeRobot (0.7.0 or newer):

```bash
uv pip install git+https://github.com/TornaxO7/lerobot_policy_act_resize
```

## Train

```bash
lerobot-train \
  --policy.type=act_resize \
  --policy.resize_shapes='{"head": [360, 640]}' \
  ...   # every other ACT argument, unchanged
```

- Sizes are `[height, width]`.
- Cameras are named as in the dataset: `head` or `observation.images.head`. A camera the dataset
  does not have is refused when training starts.
- Cameras not named keep their recorded size. Each camera gets its own size, so a 4:3 wrist camera
  and a 16:9 head camera can both keep their aspect ratio:

  ```bash
  --policy.resize_shapes='{"head": [360, 640], "wrist_left": [240, 320], "wrist_right": [240, 320]}'
  ```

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

## How it works

ACT gathers its camera images in two places: `forward` (training) and `predict_action_chunk`
(inference — `select_action` and temporal ensembling both go through it). `ACTResizePolicy`
overrides both and resizes the configured cameras with area interpolation before handing the batch
to ACT. ACT computes its image position embeddings from the feature map at every call, so smaller
images need nothing else changed. The backbone keeps its weights and the number of parameters is
the same; what shrinks is the number of pixels through the ResNet and of image tokens in the
transformer.

## Develop

```bash
uv sync
uv run pytest
uv run mypy
uv run ruff check && uv run ruff format --check
```
