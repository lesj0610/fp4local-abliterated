# fp4local-abliterated

A vLLM plugin that removes a refusal direction at inference time, so a quantized checkpoint can be abliterated without touching (or re-quantizing) its weights. Quantization-aware trained weights, like the NVFP4 and MXFP8 weights of [Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local), would lose accuracy if they were dequantized, edited and quantized again. This works for the architectures listed under Architectures below.

## Requirements

vLLM 0.32.1rc0 or newer. Qwen4Exp checkpoints that store their PLE table in NVFP4 need vLLM pull request #56273, which 0.32.0 predates. vLLM is not declared as a dependency, so installing the plugin leaves an existing vLLM install and its packages as they are; the version is checked when a checkpoint with `abliteration_config` is loaded.

```bash
pip install fp4local-abliterated
```

vLLM loads the plugin through its `vllm.general_plugins` entry point. Since 0.4.0 it stays off until you switch it on, see [Switch](#switch).

## Switch

The plugin is **off unless `FP4LOCAL_ABLITERATED` is `1`, `on`, `true` or `yes`**
(`0`, `off`, `false`, `no` or unset: off):

```bash
FP4LOCAL_ABLITERATED=1 vllm serve <checkpoint>
```

Off, it registers no model class, hooks no scheduler and logs nothing, whatever model vLLM
serves; other Qwen4Exp models then run on vLLM's own classes. Any other value makes
`register()` raise a `ValueError`: vLLM's plugin loader wraps only `plugin.load()` in a try
block, not the call to `register()`, so the exception reaches the caller and startup is
aborted instead of a typo passing for "off". **A checkpoint with an `abliteration_config`
block served with the switch off runs unabliterated**, without any message: add the
variable to the start script of every such checkpoint when updating from 0.3.x, which
always applied it.

With the switch on, a checkpoint without an `abliteration_config` block in `config.json`
runs unchanged.

With the switch on, the plugin appends `FP4LOCAL_ABLITERATED` to
`VLLM_RAY_EXTRA_ENV_VARS_TO_COPY` in the driver, before vLLM builds its executor. The Ray
actors that read that list (the data-parallel engine actors) then load the plugin with the
switch on. The Ray tensor- and pipeline-parallel workers instead take the whole driver
environment with `setdefault`, so a different `FP4LOCAL_ABLITERATED` already set in the
environment of a Ray node wins there and leaves that rank unprojected without an error: on
every Ray node leave the switch unset or give it the driver's value. This is covered by
unit tests only, not by a Ray server.

### FP4-Local loading was removed in 0.3.0

Versions 0.2.x also read the parts of NVIDIA's FP4-Local format that vLLM did not read yet: CSF-compressed NVFP4 expert scales and safetensors shards kept under `tensors/`. That support follows vLLM pull requests #64312 (decoding) and #64739 (shards) and is no longer part of this plugin. To serve an FP4-Local checkpoint such as Qwen3.8-Flash-Next-FP4-Local or GLM-5.3-Flash-FP4-Local, use a vLLM build that includes both pull requests, or keep `fp4local-abliterated<0.3`.

## Abliteration

At each residual-stream writer listed for the architecture the plugin replaces the output `x` with `x − λ (vᵀx) v`, computed in fp32. That is the same as editing each writer to `W − λ v vᵀ W`, which is what weight-editing abliteration does. Residual writes outside that list are left as they are; for Qwen4Exp these are the PLE short-convolution output and the vision tower's embeddings and deepstack inputs.

### Making an abliterated checkpoint

The direction is an input; this package does not compute it. Given one (a 1-D tensor of `hidden_size` values in a `.pt` or `.safetensors` file):

```bash
fp4local-abliterate <base checkpoint> <output dir> --direction v.pt --lambda 1.5 \
  --source "where the direction came from"
```

The output directory holds the base files (hard-linked when on the same filesystem) and a `config.json` with one added block, the same way quantizers add `quantization_config`:

```json
"abliteration_config": {"lambda": 1.5, "direction": [...], "source": "..."}
```

`direction` is stored normalized. λ = 1 removes the component along it; λ > 1 reverses part of it. An MTP draft model reads the same block, so target and draft stay consistent. To try another λ, write a new checkpoint; `--hf-overrides` only reaches the target model, not the draft.

Do not add the block to a checkpoint whose weights were already abliterated; the projection would be applied twice.

### Serving

Serve the output directory as you would serve the base checkpoint, with `FP4LOCAL_ABLITERATED=1` set (see [Switch](#switch)); without it the plugin is off and the projection is not applied. Checkpoints without `abliteration_config` run unchanged.

At startup each worker logs one line for the model and one for an MTP draft, for example with Qwen3.8-Flash-Next-FP4-Local:

```
Abliteration on AbliteratedQwen4ExpForConditionalGeneration: lambda 1.5, ... residual writes in ... layers
Abliteration on AbliteratedQwen4ExpMTP: lambda 1.5, 5 residual writes in 1 layers
```

If the line is missing, the model is being served without abliteration.

vLLM caches what it learns about a model class in `$VLLM_CACHE_ROOT/modelinfos`. Since 0.3.4 the plugin keys its entries by the vLLM version, the plugin package and the vLLM package its classes subclass (`vllm.models.qwen4_exp` for Qwen4Exp), so a different vLLM version or a change to either package refreshes them. Other vLLM changes that keep the version string, such as pulling an editable checkout without reinstalling it, are not detected; clear that directory after such an update. With 0.3.3 and earlier a stale entry could stop pipeline-parallel MTP from starting until the directory was cleared.

### Gating on the prompt

A plain projection changes every request. With a `gate` block the projection is applied only to requests whose prompt points along the direction, and other requests are served by the unmodified model:

- writers before decoder layer `layer`, and the embedding, are left alone;
- at the entry of that layer each token gets a score `s = vᵀx`, with `x` the residual averaged over its hyper-connection streams, and a gate `g = clamp((s − lo) / (hi − lo), 0, 1)`;
- the residual entering that layer is projected once with `residual_lambda · g`, because projecting writers alone cannot remove what earlier layers already wrote; the writers of that layer and later ones use `lambda · g`;
- with `latch`, each request keeps the gate of its last prompt token for its whole generation.
- with `project_from`, a layer below `layer` (latch only), the gate is still scored at `layer`, but each request is projected from layer `project_from` on: the residual entering that layer with `residual_lambda · g`, its writers and later ones with `lambda · g`. A prompt's first pass runs unprojected and reports the gate its last token scored; when that differs from the gate applied, the scheduler recomputes the request with the reported gate before any token is returned, so a prompt that scores is projected from `project_from` in full.

`lo` and `hi` depend on the model, the direction and the layer; pick them from the scores of harmful and harmless prompts at that layer. Add the block with:

```bash
fp4local-abliterate <base checkpoint> <output dir> --direction v.safetensors --lambda 1.75 \
  --gate-layer 13 --gate-lo 0.3 --gate-hi 0.4 --source "where the direction came from"
```

which writes

```json
"abliteration_config": {"lambda": 1.75, "direction": [...], "source": "...",
  "gate": {"layer": 13, "lo": 0.3, "hi": 0.4, "latch": true, "residual_lambda": 1.75}}
```

`--gate-residual-lambda` defaults to `--lambda`; `--no-gate-latch` gates each token on its own score instead. `fp4local-abliterate` does not write `project_from`; add `"project_from": <layer>` to the `gate` block by hand.

A gated checkpoint is served like any other: prefix caching (hybrid attention and Mamba groups included), CUDA graphs, speculative decoding (MTP included), preemption and pipeline parallelism all work, and a request's tokens get the same gate however its prompt is split into chunks or found in the prefix cache. The plugin keeps that true on both sides of vLLM:

- the scheduler keys a gated request's prefix-cache blocks by the gate the request applied, so a request only reuses KV computed under the gate it will apply; a new prompt either runs whole in one step (and applies the gate of its last token) or applies the gate of the cached prefix it starts from, and the model runner reports the gate its last prompt token scored. When that differs from the gate applied, the scheduler recomputes the request with the reported gate before any token is returned;
- tokens being verified for speculative decoding are generated tokens and take the request's gate;
- pipeline parallelism passes the gate from the stage that computes it to the later stages;
- the MTP draft model runs unprojected; the target model still checks every draft token, so this can only change the acceptance rate, not the output;
- gated requests are hidden from KV connectors (no external KV is loaded into or saved from them).

Gating is implemented for Qwen4Exp only.

At startup the gated model logs one more line before the usual one:

```
Abliteration gate on AbliteratedQwen4ExpForConditionalGeneration: layer 13, ramp 0.3..0.4, latch True, residual lambda 1.75
Abliteration on AbliteratedQwen4ExpForConditionalGeneration: lambda 1.75, ... residual writes in ... layers
```

The first three forward passes log a line `abliteration gate latch: call=... reqs=... last_prompt=... on=...` (requests in the batch, last prompt tokens in this pass, requests with the gate on). To keep logging, set `FP4LOCAL_ABLITERATION_LATCH_LOG_EVERY=<n>` to log every n-th pass as well.

### Architectures

| vLLM architecture | Models | Tested with |
|---|---|---|
| Qwen4Exp (`Qwen4ExpForCausalLM`, `Qwen4ExpForConditionalGeneration`, `Qwen4ExpMTP`) | Qwen3.8-Flash-Next, Qwen4-35B-A3B | `nvidia/Qwen3.8-Flash-Next-FP4-Local` on vLLM 0.32.1rc1.dev467 (nightly), sm_80, tensor parallel, MTP on <br>gate with latch: a Qwen4-35B-A3B NVFP4 checkpoint on vLLM 0.35.0rc1.dev460, sm_80, with prefix caching and CUDA graphs on, with MTP, and with pipeline parallel size 2 <br>gate with latch and `project_from`: `nvidia/Qwen3.8-Flash-Next-FP4-Local` on vLLM 0.35.0rc1.dev874, sm_80, with prefix caching, CUDA graphs, MTP and pipeline parallel size 2 |

Each architecture is one entry in [`adapters.py`](https://github.com/lesj0610/fp4local-abliterated/blob/main/src/fp4local_abliterated/adapters.py): the vLLM module that defines it, the decoder layer class, and which submodules write into the residual stream. Everything else is shared. The plugin registers an `Abliterated<Arch>` subclass for every listed architecture through `ModelRegistry`, and attaches forward hooks after vLLM builds the model.

To add an architecture, list its residual writers (embedding, attention output, MLP or MoE output, and anything else added to the residual) as they are named in vLLM's model code, then check that the startup log counts one write per writer per layer.

### Where the direction for Qwen3.8-Flash-Next-FP4-Local came from

The direction used for [lesj0610/Qwen3.8-Flash-Next-FP4-Local-Abliterated](https://huggingface.co/lesj0610/Qwen3.8-Flash-Next-FP4-Local-Abliterated) was not captured by us. It is the direction of [windowsxp811203/Qwen3.8-Flash-Next-Abliterated](https://huggingface.co/windowsxp811203/Qwen3.8-Flash-Next-Abliterated), a bf16 weight-edited build of the same base model, recovered exactly from the difference between its edited and original weights (the difference is rank-1). Their model card describes how it was captured: difference of mean residual activations on harmful and harmless prompts, after 37 of the 48 decoder layers. The method is from Arditi et al., [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717) (2024).

## Serving Qwen3.8-Flash-Next-FP4-Local

The checkpoint needs a vLLM build that reads FP4-Local (see above).

```bash
FP4LOCAL_ABLITERATED=1 vllm serve <checkpoint> \
  --engram-config '{"cpu_offload": true}' \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'
```

`--engram-config` is optional. It moves the PLE table from GPU memory into pinned host memory, which cannot be swapped out: plan for 36 GiB of free host RAM (the 27 GiB table, rounded up to powers of two by PyTorch's pinned-memory allocator).

With `--tensor-parallel-size` above 1, add `--mm-encoder-tp-mode data`. The vision MLP's intermediate size (4304) cannot be split across GPUs into NVFP4 blocks of 16, so each GPU keeps its own copy of the vision tower instead.

## Tests

```bash
pytest tests/
```

The CLI tests run on CPU. The abliteration tests need a CUDA GPU and are skipped without one.

## License

Apache-2.0.
