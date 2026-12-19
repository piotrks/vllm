# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load the named compiled parts without a GPU and check the functions we call.

Exit 0: all parts are there. Exit 1: a part is missing or too old.
"""

import argparse
import sys
from pathlib import Path
from types import ModuleType

import torch


def kernels() -> tuple[object, list[str]]:
    import vllm._C_stable_libtorch  # noqa: F401
    import vllm._moe_C_stable_libtorch  # noqa: F401

    return torch.ops._moe_C, ["moe_wna16_marlin_gemm"]


def image_attention() -> tuple[object, list[str]]:
    import vllm.vllm_flash_attn._vllm_fa2_C  # noqa: F401

    return torch.ops._vllm_fa2_C, ["varlen_fwd"]


def all_reduce() -> tuple[object, list[str]]:
    import vllm

    folder = Path(vllm.__file__).parent
    torch.ops.load_library(str(folder / "_pinned_host_ar_C.abi3.so"))
    return torch.ops._C_custom_ar, ["pinned_host_all_reduce"]


def table_reader() -> tuple[ModuleType, list[str]]:
    from vllm import fs_io_C

    return fs_io_C, ["read_spans_init", "batch_read_spans"]


def exl3_kernels() -> tuple[ModuleType, list[str]]:
    import exllamav3_ext

    names = "HAS_BF16_IO exl3_gemm exl3_gemm_multi exl3_moe exl3_moe_coop"
    names += " exl3_moe_gather exl3_moe_max_concurrency g_get_num_sms hgemm_recon"
    return exllamav3_ext, (names + " reconstruct_had_slice").split()


PARTS = {
    part.__name__: part
    for part in (kernels, image_attention, all_reduce, table_reader, exl3_kernels)
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("parts", nargs="+", choices=PARTS)
    failed = False
    for part in parser.parse_args().parts:
        try:
            module, names = PARTS[part]()
        except (ImportError, OSError) as error:
            print(f"missing compiled part {part}: {error}", file=sys.stderr)
            failed = True
            continue
        absent = [name for name in names if not getattr(module, name, None)]
        if absent:
            print(f"compiled part {part} lacks: {', '.join(absent)}", file=sys.stderr)
            failed = True
        else:
            print(f"{part}: {', '.join(names)}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
