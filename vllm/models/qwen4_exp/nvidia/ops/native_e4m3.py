# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch


def has_native_e4m3() -> bool:
    """Whether the current device runs e4m3 (fp8e4nv) natively (SM89+)."""
    return torch.cuda.get_device_capability() >= (8, 9)
