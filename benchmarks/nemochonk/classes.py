# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""List the layer classes, quantization methods and kernels a model gets on SM86.

Builds the whole model without memory or a GPU. Run it in two worktrees and diff the
output to see whether a change touches another model:

    CUDA_VISIBLE_DEVICES="" PYTHONPATH=<worktree> python classes.py <model>
"""

import argparse
import tempfile
from collections import Counter
from typing import Any

import torch
from torch.overrides import TorchFunctionMode

from vllm.config import set_current_vllm_config
from vllm.distributed import parallel_state
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.model_loader.utils import initialize_model
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.worker.workspace import init_workspace_manager

SM86 = (8, 6)
KERNEL_ATTRIBUTES = ("experts_cls", "kernel", "attn_backend", "impl")


class AllocateNothing(TorchFunctionMode):
    """Sends every explicit device to `meta`."""

    def __torch_function__(
        self, func: Any, types: Any, args: Any = (), kwargs: Any = None
    ) -> Any:
        kwargs = dict(kwargs or {})
        if kwargs.get("device") is not None:
            kwargs["device"] = "meta"
        return func(*args, **kwargs)


def simulate_sm86() -> None:
    platform = type(current_platform)
    platform.get_device_capability = classmethod(
        lambda cls, device_id=0: DeviceCapability(*SM86)
    )
    torch.cuda.get_device_capability = lambda *args, **kwargs: SM86
    torch.cuda.current_device = lambda: 0
    torch.cuda.Stream = lambda *args, **kwargs: None
    torch.accelerator.current_device_index = lambda: 0
    new_group = torch.distributed.new_group
    torch.distributed.new_group = lambda ranks=None, *args, **kwargs: new_group(
        ranks, backend="gloo"
    )


def build(model: str, moe_backend: str) -> torch.nn.Module:
    mistral_format = {}
    if "NemoChonk" in model:
        mistral_format = dict.fromkeys(
            ("tokenizer_mode", "config_format", "load_format"), "mistral"
        )
    config = EngineArgs(
        model=model,
        moe_backend=moe_backend,
        max_model_len=32768,
        max_num_seqs=4,
        max_num_batched_tokens=2048,
        limit_mm_per_prompt={"image": 0, "video": 0},
        **mistral_format,
    ).create_engine_config()
    simulate_sm86()
    with tempfile.TemporaryDirectory() as folder, set_current_vllm_config(config):
        parallel_state.init_distributed_environment(
            1, 0, f"file://{folder}/rendezvous", 0, backend="gloo"
        )
        parallel_state.initialize_model_parallel(1, 1)
        init_workspace_manager(torch.device("meta"))
        dtype = config.model_config.dtype
        with set_default_torch_dtype(dtype), torch.device("meta"), AllocateNothing():
            return initialize_model(config)


def describe(module: torch.nn.Module) -> str:
    parts = [type(module).__name__]
    method = getattr(module, "quant_method", None)
    if method is not None:
        parts.append(type(method).__name__)
    for owner in (module, method):
        for name, value in sorted(vars(owner).items() if owner is not None else ()):
            if name in KERNEL_ATTRIBUTES or name.endswith("moe_backend"):
                shown = getattr(value, "__name__", None) or type(value).__name__
                parts.append(f"{name}={getattr(value, 'name', shown)}")
    return " | ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model")
    parser.add_argument("--moe-backend", default="auto")
    args = parser.parse_args()
    model = build(args.model, args.moe_backend)
    for line, count in sorted(Counter(map(describe, model.modules())).items()):
        print(f"layer {count:4} {line}")


if __name__ == "__main__":
    main()
