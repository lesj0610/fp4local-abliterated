# SPDX-License-Identifier: Apache-2.0
"""vLLM plugin for inference-time abliteration.

Applies abliteration when config.json carries an ``abliteration_config`` block
(see the ``fp4local-abliterate`` CLI). Without it the model runs unchanged.
"""

from .adapters import ADAPTERS


def register() -> None:
    from vllm import ModelRegistry

    from .models import PREFIX
    from .scheduler import install_scheduler_hooks

    # Engine-core process: key the prefix cache by gate for latched checkpoints.
    install_scheduler_hooks()

    try:
        from ._modelinfo import key_modelinfo_cache
    except Exception:
        # vLLM moved its registry internals; keep its own cache behaviour.
        from vllm.logger import init_logger

        init_logger(f"vllm.{__name__}").warning(
            "Model-info cache keying unavailable; after a vLLM update, clear "
            "$VLLM_CACHE_ROOT/modelinfos if the model fails to start.",
            exc_info=True,
        )
        key_modelinfo_cache = None

    for adapter in ADAPTERS:
        for arch in adapter.architectures:
            ModelRegistry.register_model(
                arch, f"fp4local_abliterated.models:{PREFIX}{arch}"
            )
            if key_modelinfo_cache is not None:
                key_modelinfo_cache(ModelRegistry, arch)
