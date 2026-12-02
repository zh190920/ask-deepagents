"""Run the streaming manual QA caller from the command line."""

import asyncio
import os
import sys
from pathlib import Path

_EXAMPLE_ROOT = Path(__file__).resolve().parents[1]
_SDK_SOURCE = _EXAMPLE_ROOT.parents[1] / "libs" / "deepagents"
for _path in (_EXAMPLE_ROOT, _SDK_SOURCE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from inovance_qa import ask_stream  # noqa: E402  # Direct execution needs the example root on sys.path.

_CONFIG_PATH = _EXAMPLE_ROOT / "config.yaml"


async def call_qa(question: str, *, tenant_id: str = "default") -> str:
    """Print progress and answer chunks, then return the complete answer."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    os.environ.setdefault("INOVANCE_QA_CONFIG", str(_CONFIG_PATH))
    answer_parts: list[str] = []
    answering = False
    async for event in ask_stream(question, tenant_id=tenant_id):
        if event.kind == "thought":
            sys.stdout.write(f"\n[处理过程]\n{event.content}\n")
        else:
            if not answering:
                answering = True
                sys.stdout.write("\n[回答]\n")
            answer_parts.append(event.content)
            sys.stdout.write(event.content)
        sys.stdout.flush()
    sys.stdout.write("\n")
    return "".join(answer_parts)


if __name__ == "__main__":
    asyncio.run(call_qa("大点数机器设备报错短路故障，怎么恢复错误？"))
