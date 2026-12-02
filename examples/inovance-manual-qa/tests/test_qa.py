from __future__ import annotations

import asyncio
from collections.abc import Iterator, Sequence  # noqa: TC003  # Pydantic resolves model fields at runtime.
from typing import TYPE_CHECKING

import pytest
import yaml
from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import BaseTool
from langgraph.errors import GraphRecursionError
from pydantic import Field

from inovance_qa import ask_stream, create_service
from inovance_qa.qa import ManualQA, _build_agent, _load_settings, _MarkdownBackend, _ToolBudget

if TYPE_CHECKING:
    from pathlib import Path

    from langchain_core.callbacks import CallbackManagerForLLMRun
    from langchain_core.language_models import LanguageModelInput
    from langchain_core.messages import BaseMessage


class _FakeChatModel(BaseChatModel):
    responses: Iterator[AIMessage] = Field(exclude=True)
    model_name: str
    bound_tools: Sequence[dict[str, object] | type | object | BaseTool] = ()

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _get_ls_params(self, **kwargs: object) -> dict[str, object]:
        return {"ls_provider": "openai", "ls_model_name": self.model_name, **kwargs}

    def bind_tools(
        self,
        tools: Sequence[dict[str, object] | type | object | BaseTool],
        **kwargs: object,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        del kwargs
        self.bound_tools = tools
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        return ChatResult(generations=[ChatGeneration(message=next(self.responses))])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> Iterator[ChatGenerationChunk]:
        del messages, stop, run_manager, kwargs
        message = next(self.responses)
        content = message.content if isinstance(message.content, str) else ""
        for character in content:
            yield ChatGenerationChunk(message=AIMessageChunk(content=character))
        if message.tool_calls:
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_calls=message.tool_calls))


def _write_config(path: Path, manual_root: Path, **runtime: object) -> Path:
    config = {
        "manuals": {"root": str(manual_root)},
        "model": {
            "provider": "openai",
            "name": "deepseek-ai/DeepSeek-V4.1-Flash",
            "base_url": "https://api.siliconflow.cn/v1",
            "api_key": "config-test-key",
            "timeout": 1,
            "max_output_tokens": 100,
        },
        "runtime": {
            "request_timeout": 2,
            "max_question_chars": 100,
            "max_concurrency": 2,
            "recursion_limit": 12,
            **runtime,
        },
        "tenants": {"default": {"max_concurrency": 1}, "other": {"max_concurrency": 2}},
    }
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return path


def test_create_service_reads_api_key_from_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _write_config(tmp_path / "config.yaml", tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "environment-key")
    model_options: dict[str, object] = {}

    class _FakeOpenAI:
        def __init__(self, **kwargs: object) -> None:
            model_options.update(kwargs)

    monkeypatch.setattr("inovance_qa.qa.ChatOpenAI", _FakeOpenAI)
    monkeypatch.setattr("inovance_qa.qa._build_agent", lambda _settings, model: model)

    service = create_service(config)

    assert isinstance(service, ManualQA)
    assert model_options["api_key"] == "config-test-key"


def test_backend_keeps_the_callers_markdown_glob(tmp_path: Path) -> None:
    (tmp_path / "GL20.md").write_text("输入电源 24VDC\n", encoding="utf-8")
    (tmp_path / "other.md").write_text("输入电源 220VAC\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("输入电源 不应命中\n", encoding="utf-8")
    backend = _MarkdownBackend(root_dir=tmp_path)

    matches = backend.grep("输入电源", path="/", glob="**/GL20*.md").matches or []

    assert matches
    assert all(match["path"].endswith("GL20.md") for match in matches)


def test_create_service_rejects_empty_api_key(tmp_path: Path) -> None:
    config = _write_config(tmp_path / "config.yaml", tmp_path)
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["model"]["api_key"] = ""
    config.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ValueError, match="api_key"):
        create_service(config)


async def test_agent_reads_markdown_and_exposes_only_read_tools(tmp_path: Path) -> None:
    manual = tmp_path / "GL20.md"
    original = "# GL20\n\n## 第 2 页\n输入电源是 24VDC，误差范围为 ±20％。\n"
    manual.write_text(original, encoding="utf-8")
    settings = _load_settings(_write_config(tmp_path / "config.yaml", tmp_path))
    model = _FakeChatModel(
        responses=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "read_file",
                            "args": {"file_path": "/GL20.md"},
                            "id": "read-1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="输入电源为 24VDC。\n来源：/GL20.md 第 4 行"),
            ]
        ),
        model_name=settings.model_name,
    )
    service = ManualQA(settings, _build_agent(settings, model))

    answer = await service.ask("GL20 的输入电源是多少？")

    assert "24VDC" in answer
    assert manual.read_text(encoding="utf-8") == original
    tool_names = {tool.name for tool in model.bound_tools if isinstance(tool, BaseTool)}
    assert tool_names == {"ls", "read_file", "glob", "grep"}

    secret = tmp_path / "secret.txt"
    secret.write_text("不应进入答案", encoding="utf-8")
    backend = _MarkdownBackend(root_dir=tmp_path)
    assert backend.read("/secret.txt").error is not None
    assert not backend.grep("不应进入答案").matches


async def test_ask_stream_emits_tool_progress_and_answer_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "GL20.md").write_text(
        "# GL20\n# 汇川 MD 手册\n输入电源是 24VDC，误差范围为 ±20％。\n", encoding="utf-8"
    )
    settings = _load_settings(_write_config(tmp_path / "config.yaml", tmp_path, recursion_limit=12))
    final_answer = "输入电源为 24VDC。\n来源：/GL20.md 第 3 行"
    model = _FakeChatModel(
        responses=iter(
            [
                AIMessage(
                    content="先检索输入电源关键词。",
                    tool_calls=[
                        {
                            "name": "grep",
                            "args": {
                                "pattern": "输入电源",
                                "path": "/",
                                "output_mode": "content",
                                "max_count": 20,
                            },
                            "id": "grep-stream-1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "read_file",
                            "args": {"file_path": "/GL20.md", "offset": 0, "limit": 200},
                            "id": "read-stream-1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content=final_answer),
            ]
        ),
        model_name=settings.model_name,
    )
    monkeypatch.setattr("inovance_qa.qa._default_service", ManualQA(settings, _build_agent(settings, model)))

    events = [event async for event in ask_stream("GL20 的输入电源是多少？")]
    thoughts = [event.content for event in events if event.kind == "thought"]
    answers = [event.content for event in events if event.kind == "answer"]

    assert any("模型调用工具：grep" in thought and "pattern=输入电源" in thought for thought in thoughts)
    assert any("模型说明：先检索输入电源关键词。" in thought for thought in thoughts)
    assert any("grep 返回内容" in thought and "24VDC" in thought for thought in thoughts)
    assert any("模型调用工具：read_file" in thought and "file_path=/GL20.md" in thought for thought in thoughts)
    assert "".join(answers) == final_answer
    assert events[0].kind == "thought"


@pytest.mark.parametrize(("tool_steps", "expected"), [(1, "kept"), (2, "dropped")])
async def test_tool_budget_drops_tools_after_the_limit(tool_steps: int, expected: str) -> None:
    request = ModelRequest(
        model=_FakeChatModel(responses=iter(()), model_name="fake"),
        messages=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "grep", "args": {"pattern": "输入电源"}, "id": f"search-{index}", "type": "tool_call"}
                ],
            )
            for index in range(tool_steps)
        ],
        tools=[{"name": "grep"}],
    )
    seen: dict[str, list[object]] = {}

    async def handler(inner: ModelRequest) -> ModelResponse:
        seen["tools"] = inner.tools
        return ModelResponse(result=[AIMessage(content="输入电源为 24VDC。")])

    await _ToolBudget(2).awrap_model_call(request, handler)

    assert ("kept" if seen["tools"] else "dropped") == expected


@pytest.mark.parametrize("mode", ["invoke", "stream"])
async def test_recursion_error_has_actionable_message(tmp_path: Path, mode: str) -> None:
    settings = _load_settings(_write_config(tmp_path / "config.yaml", tmp_path))

    async def invoke(_data: dict[str, object], **_kwargs: object) -> dict[str, object]:
        msg = "test recursion limit"
        raise GraphRecursionError(msg)

    async def consume() -> None:
        if mode == "stream":
            async for _ in service.ask_stream("问题"):
                pass
        else:
            await service.ask("问题")

    service = ManualQA(settings, RunnableLambda(invoke))
    with pytest.raises(RuntimeError, match="检索轮次过多"):
        await consume()


async def test_tenant_quota_and_global_quota_are_enforced(tmp_path: Path) -> None:
    settings = _load_settings(_write_config(tmp_path / "config.yaml", tmp_path))
    active = {"default": 0, "other": 0, "global": 0}
    peaks = {"default": 0, "other": 0, "global": 0}
    started: asyncio.Queue[str] = asyncio.Queue()
    gates = {"default": asyncio.Queue(), "other": asyncio.Queue()}

    async def invoke(data: dict[str, object]) -> dict[str, object]:
        tenant = data["messages"][0]["content"]
        active[tenant] += 1
        active["global"] += 1
        peaks[tenant] = max(peaks[tenant], active[tenant])
        peaks["global"] = max(peaks["global"], active["global"])
        started.put_nowait(tenant)
        try:
            await gates[tenant].get()
            return {"messages": [AIMessage(content=tenant)]}
        finally:
            active[tenant] -= 1
            active["global"] -= 1

    service = ManualQA(settings, RunnableLambda(invoke))
    tasks = [asyncio.create_task(service.ask(tenant, tenant_id=tenant)) for tenant in ["default"] * 3 + ["other"] * 3]
    assert {await started.get(), await started.get()} == {"default", "other"}
    assert peaks == {"default": 1, "other": 1, "global": 2}

    gates["default"].put_nowait(None)
    assert await started.get() == "other"
    assert peaks == {"default": 1, "other": 2, "global": 2}

    for gate in gates.values():
        for _ in range(3):
            gate.put_nowait(None)
    assert await asyncio.gather(*tasks) == ["default"] * 3 + ["other"] * 3


async def test_unknown_tenant_never_reaches_agent(tmp_path: Path) -> None:
    settings = _load_settings(_write_config(tmp_path / "config.yaml", tmp_path))
    called = False

    async def invoke(_data: dict[str, object]) -> dict[str, object]:
        nonlocal called
        called = True
        return {"messages": [AIMessage(content="unexpected")]}

    service = ManualQA(settings, RunnableLambda(invoke))
    with pytest.raises(PermissionError, match="租户未配置"):
        await service.ask("问题", tenant_id="unknown")
    assert not called


@pytest.mark.parametrize("mode", ["invoke", "stream"])
async def test_timeout_cancels_execution(tmp_path: Path, mode: str) -> None:
    settings = _load_settings(_write_config(tmp_path / "config.yaml", tmp_path, request_timeout=0.01))

    async def invoke(_data: dict[str, object], **_kwargs: object) -> dict[str, object]:
        await asyncio.sleep(1)
        return {"messages": [AIMessage(content="late")]}

    async def consume() -> None:
        if mode == "stream":
            async for _ in service.ask_stream("问题"):
                pass
        else:
            await service.ask("问题")

    service = ManualQA(settings, RunnableLambda(invoke))
    with pytest.raises(TimeoutError, match="请求超时"):
        await consume()
