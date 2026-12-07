# SPDX-License-Identifier: Apache-2.0
"""vLLM plugin for inference-time abliteration.

Applies abliteration when config.json carries an ``abliteration_config`` block
(see the ``fp4local-abliterate`` CLI). Without it the model runs unchanged.
"""

from .adapters import ADAPTERS


def register() -> None:
    from vllm import ModelRegistry

    from .models import PREFIX

    for adapter in ADAPTERS:
        for arch in adapter.architectures:
            ModelRegistry.register_model(
                arch, f"fp4local_abliterated.models:{PREFIX}{arch}"
            )
