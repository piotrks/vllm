# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.platforms import current_platform


def has_native_e4m3() -> bool:
    """Whether this rank's GPU runs e4m3 (fp8e4nv) natively, i.e. SM89+.

    Unlike `current_platform.supports_fp8()`, which reads GPU 0, this checks the
    current device, so mixed-GPU nodes decide per rank.
    """
    return current_platform.has_device_capability(
        89, torch.accelerator.current_device_index()
    )
