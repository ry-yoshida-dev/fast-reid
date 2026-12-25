# tests

## Overview

Unit tests for the inference-only fork. They run on the CPU and download nothing.

## Components

| Component | Description |
| --------- | ----------- |
| [test_config.py](test_config.py) | `configurable`, the shared global config, and reserved keys. |
| [test_models.py](test_models.py) | Every bundled MOT17 config builds a model and extracts features. |
| [test_public_names.py](test_public_names.py) | Names that each package exports. |
| [test_losses.py](test_losses.py) | Input checks of the focal loss. |
| [test_utils.py](test_utils.py) | Checkpoints, file copies, and registries. |

## Usage

```bash
pip install -e ".[dev]"
pytest
```
