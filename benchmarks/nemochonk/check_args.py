# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parse and validate a `vllm serve` command line without starting a server.

Usage: check_args.py serve <model> [vllm serve arguments]
"""

import sys

from vllm.engine.arg_utils import EngineArgs
from vllm.entrypoints.cli.serve import ServeSubcommand
from vllm.reasoning import ReasoningParserManager
from vllm.tool_parsers import ToolParserManager
from vllm.utils.argparse_utils import FlexibleArgumentParser


def main() -> None:
    command = ServeSubcommand()
    parser = FlexibleArgumentParser()
    command.subparser_init(parser.add_subparsers(dest="subparser"))
    args = parser.parse_args()
    command.validate(args)
    args.model = args.model_tag
    ReasoningParserManager.get_reasoning_parser(args.reasoning_parser)
    ToolParserManager.get_tool_parser(args.tool_call_parser)
    config = EngineArgs.from_cli_args(args).create_engine_config()
    print(config)


if __name__ == "__main__":
    sys.exit(main())
