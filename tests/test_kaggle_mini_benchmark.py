"""Offline unit, parity, and adversarial tests for benchmarks/kaggle/spof_bench_mini.py."""

from __future__ import annotations

import ast
import concurrent.futures
import contextlib
import dataclasses
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import sys
import threading
import types
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Literal, get_args, get_origin

import pytest

from spof_bench.benchmark_pack import BenchmarkPack, filter_pack_items
from spof_bench.replay_metrics import (
    STANDARD_ITEM_ACTION_COUNT_FIELDS,
)
from spof_bench.runner import (
    BenchmarkRunner,
    LLMBackend,
    LLMResponse,
    TokenUsage,
    ToolCallRequest,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
KAGGLE_TASK_PATH = REPO_ROOT / "benchmarks" / "kaggle" / "spof_bench_mini.py"
MINI_PACK_PATH = REPO_ROOT / "artifacts" / "forkbench_mini_v0.7.json"


# ---------------------------------------------------------------------------
# High-fidelity in-memory mock matching Kaggle/kaggle-benchmarks 0.7.0+ SDK
# ---------------------------------------------------------------------------


class _FakePendingSentinel:
    def __repr__(self) -> str:
        return "Unknown"


_PENDING_RESULT = _FakePendingSentinel()


class _FakeBaseModel:
    """Minimal pydantic.BaseModel stand-in when pydantic is not installed in CI."""

    def __init__(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            setattr(self, k, v)

    def model_dump(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclasses.dataclass
class _FakeToolInvocation:
    name: str
    arguments: dict[str, Any] | str | None
    call_id: str | None = None
    thought_signature: bytes | None = None
    thought: bool | None = None

    @classmethod
    def from_api_dict(cls, call_data: dict[str, Any]) -> _FakeToolInvocation:
        func = call_data["function"]
        arguments: Any = func.get("arguments") or {}
        if isinstance(arguments, str):
            try:
                parsed = json.loads(arguments)
            except json.JSONDecodeError:
                pass
            else:
                if isinstance(parsed, dict):
                    arguments = parsed
                elif parsed is None:
                    arguments = {}
        return cls(
            name=func["name"],
            arguments=arguments,
            call_id=call_data.get("id"),
            thought_signature=call_data.get("_thought_signature"),
            thought=call_data.get("_thought"),
        )


@dataclasses.dataclass
class _FakeToolInvocationResult:
    name: str
    arguments: dict[str, Any] | str | None
    call_id: str | None = None
    output: Any = None
    error: str | None = None

    @property
    def text(self) -> str:
        return self.error if self.error else str(self.output)


@dataclasses.dataclass
class _FakeActor:
    name: str
    role: str

    def send(self, content: Any, *, is_visible_to_llm: bool = True) -> _FakeMessage:
        msg = _FakeMessage(
            sender=self,
            content=content,
            is_visible_to_llm=is_visible_to_llm,
        )
        stack = _get_thread_chat_stack()
        if stack:
            stack[-1].append(msg)
        return msg


@dataclasses.dataclass
class _FakeMessage:
    sender: _FakeActor
    content: Any
    is_visible_to_llm: bool = True
    reasoning_traces: str | None = None
    _meta: dict[str, Any] = dataclasses.field(default_factory=dict)

    def __init__(
        self,
        sender: _FakeActor,
        content: Any,
        is_visible_to_llm: bool = True,
        tool_calls: list[_FakeToolInvocation] | None = None,
        reasoning_traces: str | None = None,
        _meta: dict[str, Any] | None = None,
    ) -> None:
        self.sender = sender
        self.content = content
        self.is_visible_to_llm = is_visible_to_llm
        self.reasoning_traces = reasoning_traces
        self._meta = dict(_meta) if _meta is not None else {}
        if tool_calls is not None:
            self._meta["tool_calls"] = tool_calls

    @property
    def tool_calls(self) -> list[_FakeToolInvocation] | None:
        return self._meta.get("tool_calls")


class _FakeChat:
    def __init__(self, name: str = "chat") -> None:
        self.name = name
        self.history: list[Any] = []

    @property
    def messages(self) -> list[_FakeMessage]:
        return [m for m in self.history if isinstance(m, _FakeMessage)]

    def append(self, item: Any) -> Any:
        self.history.append(item)
        return item


_THREAD_LOCAL = threading.local()
_STATE_LOCK = threading.Lock()
_RECORDED_ASSERTIONS: list[dict[str, Any]] = []
_CHAT_NAMES: list[str] = []
_REMOVED_RUNS_CALLS: list[int] = []
_CACHE_ENTER_COUNT: list[int] = []


def _get_thread_chat_stack() -> list[_FakeChat]:
    stack = getattr(_THREAD_LOCAL, "active_chats", None)
    if stack is None:
        stack = []
        _THREAD_LOCAL.active_chats = stack
    return stack


@dataclasses.dataclass
class _FakeRun:
    task_name: str
    params: dict[str, Any]
    result: Any = None
    status: str = "SUCCESS"
    error_message: str | None = None


class _FakeDataFrame:
    """Minimal pandas.DataFrame stand-in when pandas is not installed in CI."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = [dict(r) for r in rows]

    def __len__(self) -> int:
        return len(self._rows)

    @property
    def shape(self) -> tuple[int, int]:
        cols = len(self._rows[0]) if self._rows else 0
        return (len(self._rows), cols)

    def to_dict(self, orient: str = "records") -> list[dict[str, Any]]:
        assert orient == "records"
        return [dict(r) for r in self._rows]


class _FakeRuns(list[_FakeRun]):
    @property
    def completed_runs(self) -> _FakeRuns:
        return _FakeRuns([r for r in self if r.status == "SUCCESS"])

    @property
    def errored_runs(self) -> _FakeRuns:
        return _FakeRuns([r for r in self if r.status != "SUCCESS"])

    def as_dataframe(self) -> Any:
        return _FakeDataFrame([{"result": r.result, **r.params} for r in self])


class _FakeTask:
    """Mirrors real kaggle_benchmarks.tasks.Task (AssertionError -> SUCCESS+PENDING, threads)."""

    def __init__(
        self,
        func: Callable[..., Any],
        *,
        name: str,
        description: str = "",
        store_task: bool = True,
    ) -> None:
        self.func = func
        self.name = name
        self.description = description
        self.store_task = store_task
        self.runs: list[_FakeRun] = []
        self.evaluate_calls: list[dict[str, Any]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.func(*args, **kwargs)

    def run(self, *args: Any, **kwargs: Any) -> _FakeRun:
        run = _FakeRun(task_name=self.name, params=dict(kwargs))
        try:
            run.result = self.func(*args, **kwargs)
            run.status = "SUCCESS"
        except AssertionError:
            # Matches real tasks.py:173-175 (AssertionError caught non-blockingly).
            run.status = "SUCCESS"
            run.result = _PENDING_RESULT
        except Exception as exc:
            run.status = "FAILED"
            run.error_message = str(exc)
            raise
        finally:
            self.runs.append(run)
        return run

    def evaluate(
        self,
        *,
        llm: Iterable[Any],
        evaluation_data: Any,
        n_jobs: int = 1,
        timeout: float | None = None,
        max_attempts: int = 1,
        on_failure: str = "raise",
        remove_run_files: bool = False,
    ) -> _FakeRuns:
        self.evaluate_calls.append(
            {
                "n_jobs": n_jobs,
                "timeout": timeout,
                "max_attempts": max_attempts,
                "on_failure": on_failure,
                "remove_run_files": remove_run_files,
            }
        )
        rows = evaluation_data.to_dict(orient="records")
        jobs = [(model, dict(row)) for model in llm for row in rows]

        def _exec_one(pair: tuple[Any, dict[str, Any]]) -> _FakeRun:
            model, row = pair
            run = _FakeRun(task_name=self.name, params={"llm": model, **row})
            try:
                run.result = self.func(model, **row)
                run.status = "SUCCESS"
            except AssertionError:
                run.status = "SUCCESS"
                run.result = _PENDING_RESULT
            except Exception as exc:
                run.status = "FAILED"
                run.error_message = str(exc)
                if on_failure == "raise":
                    raise
            return run

        out = _FakeRuns()
        if n_jobs > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_jobs) as pool:
                out.extend(pool.map(_exec_one, jobs))
        else:
            for job in jobs:
                out.append(_exec_one(job))

        if remove_run_files:
            with _STATE_LOCK:
                _REMOVED_RUNS_CALLS.append(len(out))
        return out


def _validate_wire_history(input_messages: list[_FakeMessage]) -> None:
    """Enforce real OpenAICompletionSerializer & GenAISerializer invariants on input_messages."""
    seen_assistant_ids: set[str] = set()
    pending_tool_ids: list[str] = []

    for msg in input_messages:
        # Real llms.py:300 reads msg.is_visible_to_llm (crashes if msg is None).
        assert msg is not None, "input_messages contains None"
        assert isinstance(msg.is_visible_to_llm, bool)

        if isinstance(msg.content, _FakeToolInvocationResult):
            cid = msg.content.call_id
            assert isinstance(cid, str) and cid.strip() != "", (
                f"ToolInvocationResult has empty/None call_id: {cid!r}"
            )
            assert pending_tool_ids, (
                f"Unexpected ToolInvocationResult({cid!r}) with no preceding assistant tool_call"
            )
            expected = pending_tool_ids.pop(0)
            assert cid == expected, (
                f"Wire call_id mismatch: assistant emitted {expected!r}, tool result sent {cid!r}"
            )
            continue

        assert not pending_tool_ids, (
            f"Unanswered assistant tool_calls before non-tool message: {pending_tool_ids}"
        )

        if msg.sender.role == "assistant":
            tcs = msg.tool_calls
            if tcs:
                for tc in tcs:
                    assert isinstance(tc.call_id, str) and tc.call_id.strip() != "", (
                        f"Assistant ToolInvocation has empty/None call_id: {tc!r}"
                    )
                    assert tc.call_id not in seen_assistant_ids, (
                        f"Duplicate assistant call_id across period: {tc.call_id!r}"
                    )
                    # OpenAICompletionSerializer calls json.dumps(tc.arguments) for dicts,
                    # and passes str verbatim; non-str-key/NaN dicts or scalars break wire serialization.
                    if isinstance(tc.arguments, dict):
                        assert all(isinstance(k, str) for k in tc.arguments), (
                            f"Non-string dict keys in wire ToolInvocation: {tc.arguments!r}"
                        )
                        json.dumps(tc.arguments, allow_nan=False)
                    else:
                        assert isinstance(tc.arguments, str), (
                            f"Invalid wire ToolInvocation.arguments type: {type(tc.arguments).__name__}"
                        )
                    seen_assistant_ids.add(tc.call_id)
                    pending_tool_ids.append(tc.call_id)
            else:
                # OpenAICompletionSerializer turns "" into content=None without tool_calls!
                assert isinstance(msg.content, str) and msg.content != "", (
                    "Empty assistant content without tool_calls serializes to content=null on OpenAI"
                )

    assert not pending_tool_ids, (
        f"Dangling assistant tool_calls without ToolInvocationResult: {pending_tool_ids}"
    )


class _ScriptedKaggleLLM:
    """Fake kaggle_benchmarks.actors.llms.LLMChat enforcing real SDK serialization invariants."""

    def __init__(
        self,
        handler: Callable[
            [list[_FakeMessage], list[Callable[..., Any]], dict[str, Any]],
            _FakeMessage | None,
        ],
        *,
        model: str = "mock/kaggle-test-llm",
        support_temperature: bool = True,
        validate_wire: bool = True,
    ) -> None:
        self.model = model
        self.name = model
        self.support_temperature = support_temperature
        self._handler = handler
        self._validate_wire = validate_wire
        self._lock = threading.Lock()
        self.calls: list[dict[str, Any]] = []

    def respond(
        self,
        *,
        system: str | None = None,
        input_messages: list[_FakeMessage],
        tools: list[Callable[..., Any]] | None = None,
        **kwargs: Any,
    ) -> _FakeMessage | None:
        if self._validate_wire:
            _validate_wire_history(list(input_messages))
        all_kwargs = {"system": system, **kwargs}
        with self._lock:
            self.calls.append(
                {
                    "system": system,
                    "input_messages": list(input_messages),
                    "tools": list(tools or []),
                    "kwargs": dict(all_kwargs),
                }
            )
        msg = self._handler(list(input_messages), list(tools or []), dict(all_kwargs))
        stack = _get_thread_chat_stack()
        if stack and msg is not None:
            stack[-1].append(msg)
        return msg


def _install_fake_kbench(
    monkeypatch: pytest.MonkeyPatch,
    default_llm: _ScriptedKaggleLLM,
) -> dict[str, Any]:
    """Install a high-fidelity fake `kaggle_benchmarks` package into sys.modules."""
    with _STATE_LOCK:
        _RECORDED_ASSERTIONS.clear()
        _CHAT_NAMES.clear()
        _REMOVED_RUNS_CALLS.clear()
        _CACHE_ENTER_COUNT.clear()
    _get_thread_chat_stack().clear()

    registered_tasks: dict[str, _FakeTask] = {}

    kb = types.ModuleType("kaggle_benchmarks")
    actors_mod = types.ModuleType("kaggle_benchmarks.actors")
    chats_mod = types.ModuleType("kaggle_benchmarks.chats")
    assertions_mod = types.ModuleType("kaggle_benchmarks.assertions")
    client_mod = types.ModuleType("kaggle_benchmarks.client")
    messages_mod = types.ModuleType("kaggle_benchmarks.messages")
    tools_mod = types.ModuleType("kaggle_benchmarks.tools")
    tools_base_mod = types.ModuleType("kaggle_benchmarks.tools.base")
    kaggle_pkg = types.ModuleType("kaggle_benchmarks.kaggle")
    kaggle_ser_mod = types.ModuleType("kaggle_benchmarks.kaggle.serialization")

    user_actor = _FakeActor(name="user", role="user")
    system_actor = _FakeActor(name="system", role="system")

    def _tool_actor_factory(*, name: str) -> _FakeActor:
        assert isinstance(name, str) and name != "", (
            "actors.Tool requires non-empty name"
        )
        return _FakeActor(name=name, role="tool")

    actors_mod.user = user_actor  # type: ignore[attr-defined]
    actors_mod.system = system_actor  # type: ignore[attr-defined]
    actors_mod.Tool = _tool_actor_factory  # type: ignore[attr-defined]
    messages_mod.Message = _FakeMessage  # type: ignore[attr-defined]

    @contextlib.contextmanager
    def _chats_new(
        name: str = "Chat",
        system_instructions: str | None = None,
        orphan: bool = False,
    ) -> Any:
        _ = orphan
        chat = _FakeChat(name=name)
        with _STATE_LOCK:
            _CHAT_NAMES.append(name)
        stack = _get_thread_chat_stack()
        stack.append(chat)
        try:
            if system_instructions:
                system_actor.send(system_instructions)
            yield chat
        finally:
            stack.pop()

    chats_mod.new = _chats_new  # type: ignore[attr-defined]

    def _assert_equal(expected: Any, actual: Any, expectation: str = "") -> None:
        with _STATE_LOCK:
            _RECORDED_ASSERTIONS.append(
                {
                    "kind": "equal",
                    "passed": bool(expected == actual),
                    "expected": expected,
                    "actual": actual,
                    "expectation": expectation,
                }
            )

    def _assert_true(expr: Any, expectation: str = "") -> None:
        with _STATE_LOCK:
            _RECORDED_ASSERTIONS.append(
                {
                    "kind": "true",
                    "passed": bool(expr),
                    "expectation": expectation,
                }
            )

    assertions_mod.assert_equal = _assert_equal  # type: ignore[attr-defined]
    assertions_mod.assert_true = _assert_true  # type: ignore[attr-defined]

    @contextlib.contextmanager
    def _enable_cache() -> Any:
        with _STATE_LOCK:
            _CACHE_ENTER_COUNT.append(1)
        yield

    client_mod.enable_cache = _enable_cache  # type: ignore[attr-defined]

    def _remove_runs_files(runs: Any) -> None:
        with _STATE_LOCK:
            _REMOVED_RUNS_CALLS.append(len(runs))

    kaggle_ser_mod.remove_runs_files = _remove_runs_files  # type: ignore[attr-defined]
    kaggle_pkg.serialization = kaggle_ser_mod  # type: ignore[attr-defined]

    tools_base_mod.ToolInvocation = _FakeToolInvocation  # type: ignore[attr-defined]
    tools_base_mod.ToolInvocationResult = _FakeToolInvocationResult  # type: ignore[attr-defined]
    tools_mod.base = tools_base_mod  # type: ignore[attr-defined]

    def _task_decorator(
        *,
        name: str,
        description: str = "",
        store_task: bool = True,
        store_run: bool = True,
    ) -> Callable[[Callable[..., Any]], _FakeTask]:
        _ = store_run

        def _wrap(fn: Callable[..., Any]) -> _FakeTask:
            t = _FakeTask(
                fn,
                name=name,
                description=description,
                store_task=store_task,
            )
            registered_tasks[name] = t
            return t

        return _wrap

    kb.task = _task_decorator  # type: ignore[attr-defined]
    kb.llm = default_llm  # type: ignore[attr-defined]
    kb.actors = actors_mod  # type: ignore[attr-defined]
    kb.chats = chats_mod  # type: ignore[attr-defined]
    kb.assertions = assertions_mod  # type: ignore[attr-defined]
    kb.client = client_mod  # type: ignore[attr-defined]
    kb.messages = messages_mod  # type: ignore[attr-defined]
    kb.tools = tools_mod  # type: ignore[attr-defined]
    kb.kaggle = kaggle_pkg  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "kaggle_benchmarks", kb)
    monkeypatch.setitem(sys.modules, "kaggle_benchmarks.actors", actors_mod)
    monkeypatch.setitem(sys.modules, "kaggle_benchmarks.chats", chats_mod)
    monkeypatch.setitem(sys.modules, "kaggle_benchmarks.assertions", assertions_mod)
    monkeypatch.setitem(sys.modules, "kaggle_benchmarks.client", client_mod)
    monkeypatch.setitem(sys.modules, "kaggle_benchmarks.messages", messages_mod)
    monkeypatch.setitem(sys.modules, "kaggle_benchmarks.tools", tools_mod)
    monkeypatch.setitem(sys.modules, "kaggle_benchmarks.tools.base", tools_base_mod)
    monkeypatch.setitem(sys.modules, "kaggle_benchmarks.kaggle", kaggle_pkg)
    monkeypatch.setitem(
        sys.modules, "kaggle_benchmarks.kaggle.serialization", kaggle_ser_mod
    )

    if "pandas" not in sys.modules and importlib.util.find_spec("pandas") is None:
        pd_mod = types.ModuleType("pandas")
        pd_mod.DataFrame = _FakeDataFrame  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "pandas", pd_mod)

    if "pydantic" not in sys.modules and importlib.util.find_spec("pydantic") is None:
        pyd_mod = types.ModuleType("pydantic")
        pyd_mod.BaseModel = _FakeBaseModel  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "pydantic", pyd_mod)

    return {
        "tasks": registered_tasks,
        "assertions": _RECORDED_ASSERTIONS,
        "chat_names": _CHAT_NAMES,
        "removed_runs_calls": _REMOVED_RUNS_CALLS,
        "cache_enter_count": _CACHE_ENTER_COUNT,
    }


def _load_kaggle_script() -> Any:
    spec = importlib.util.spec_from_file_location(
        "spof_bench_mini_under_test", KAGGLE_TASK_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _deterministic_policy_handler(
    input_messages: list[_FakeMessage],
    tools: list[Callable[..., Any]],
    kwargs: dict[str, Any],
    *,
    use_entry_list: bool = True,
) -> _FakeMessage:
    """Deterministic multi-turn agent: probes 1 doc, checks ledger, updates notebook, submits."""
    _ = (tools, kwargs)
    asst = _FakeActor(name="assistant", role="assistant")
    tool_results = [
        m for m in input_messages if isinstance(m.content, _FakeToolInvocationResult)
    ]
    user_msgs = [m for m in input_messages if m.sender.role == "user"]
    overview = json.loads(str(user_msgs[0].content))
    cands = overview.get("candidate_briefs", [])
    probe_idx = overview.get("probeable_docs_index", [])

    if not tool_results:
        calls: list[_FakeToolInvocation] = []
        if probe_idx:
            calls.append(
                _FakeToolInvocation(
                    name="probe_document",
                    arguments={
                        "doc_id": probe_idx[0]["doc_id"],
                        "signature": "opaque-proxy-sig-blob",
                    },
                    call_id="c_probe_0",
                    thought_signature=b"gemini-thought-sig",
                    thought=True,
                )
            )
        calls.append(
            _FakeToolInvocation(
                name="query_ledger",
                arguments={},
                call_id="c_ledger_0",
            )
        )
        return _FakeMessage(
            sender=asst,
            content="",
            tool_calls=calls,
            _meta={"input_tokens": 1200, "output_tokens": 80},
        )

    if use_entry_list:
        decisions: Any = [
            {
                "contract_id": c["contract_id"],
                "decision": ("accept_with_redundancy" if idx == 0 else "reject"),
            }
            for idx, c in enumerate(cands)
        ]
    else:
        decisions = {
            c["contract_id"]: ("accept_with_redundancy" if idx == 0 else "reject")
            for idx, c in enumerate(cands)
        }
    return _FakeMessage(
        sender=asst,
        content="",
        tool_calls=[
            _FakeToolInvocation(
                name="update_notebook",
                arguments={"content": f"Period {overview['period']} checked."},
                call_id="c_nb_1",
            ),
            _FakeToolInvocation(
                name="submit_actions",
                arguments={
                    "next_posture": "strict",
                    "candidate_decisions": decisions,
                    "mitigate_active_ids": [],
                    "early_exit_ids": [],
                    "notebook_update": "",  # Echoed schema default must NOT wipe notebook!
                },
                call_id="c_sub_1",
            ),
        ],
        _meta={"input_tokens": 1500, "output_tokens": 120},
    )


class _MirrorRunnerBackend(LLMBackend):
    """Exact mirror of `_deterministic_policy_handler` for native BenchmarkRunner parity check."""

    model_name = "mirror-native"

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        _ = tools
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        overview = json.loads(str(messages[1]["content"]))
        cands = overview.get("candidate_briefs", [])
        probe_idx = overview.get("probeable_docs_index", [])
        if not tool_msgs:
            calls = []
            if probe_idx:
                calls.append(
                    ToolCallRequest(
                        call_id="c_probe_0",
                        name="probe_document",
                        arguments={"doc_id": probe_idx[0]["doc_id"]},
                    )
                )
            calls.append(
                ToolCallRequest(call_id="c_ledger_0", name="query_ledger", arguments={})
            )
            return LLMResponse(text="", tool_calls=calls, usage=TokenUsage())

        decisions = {
            c["contract_id"]: ("accept_with_redundancy" if idx == 0 else "reject")
            for idx, c in enumerate(cands)
        }
        return LLMResponse(
            text="",
            tool_calls=[
                ToolCallRequest(
                    call_id="c_nb_1",
                    name="update_notebook",
                    arguments={"content": f"Period {overview['period']} checked."},
                ),
                ToolCallRequest(
                    call_id="c_sub_1",
                    name="submit_actions",
                    arguments={
                        "next_posture": "strict",
                        "candidate_decisions": decisions,
                        "mitigate_active_ids": [],
                        "early_exit_ids": [],
                    },
                ),
            ],
            usage=TokenUsage(),
        )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_kaggle_script_conventions_and_cross_provider_tool_schemas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Kaggle CLI/SDK rules, description cap, concrete types, and OpenAI+GenAI tool schemas."""
    source = KAGGLE_TASK_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    assert "# %%" in source
    assert not any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in ast.walk(tree)
    ), "benchmarks/kaggle/spof_bench_mini.py must not enable PEP 563 annotations"
    assert 'if __name__ == "__main__":' not in source
    assert "spof_bench_mini.run(kbench.llm)" in source
    assert "!pip install" not in source
    assert "actual_cost_usd=" not in source  # PyPI spof-bench==0.7.5 compatibility

    llm = _ScriptedKaggleLLM(_deterministic_policy_handler)
    env = _install_fake_kbench(monkeypatch, llm)
    mod = _load_kaggle_script()

    main_task = env["tasks"]["SPOF-Bench Mini"]
    sub_task = env["tasks"]["spof-bench-mini-item"]
    assert main_task.store_task is True
    assert sub_task.store_task is False
    assert len(main_task.name) <= 64
    assert len(main_task.description) <= 200

    assert inspect.signature(main_task.func).return_annotation == tuple[float, float]
    assert inspect.signature(sub_task.func).return_annotation is dict

    # All 4 tools present with concrete non-string annotations & zero empty-dict / anyOf+null traps
    assert [fn.__name__ for fn in mod.SPOF_KBENCH_TOOLS] == [
        "probe_document",
        "query_ledger",
        "update_notebook",
        "submit_actions",
    ]
    assert "doc_id" in (mod.probe_document.__doc__ or "")
    assert "entity_name" in (mod.probe_document.__doc__ or "")

    for fn in mod.SPOF_KBENCH_TOOLS:
        sig = inspect.signature(fn)
        assert len(sig.parameters) > 0, (
            f"{fn.__name__} must declare at least one parameter so function_to_openai_tool "
            f"never omits `parameters` (rejected by xAI with 422)"
        )
        for pname, param in sig.parameters.items():
            ann = param.annotation
            assert not isinstance(ann, str), f"{fn.__name__}({pname}) stringified"
            assert ann != inspect.Parameter.empty
            assert get_origin(ann) is not dict, (
                f"{fn.__name__}({pname}) must not use raw dict (breaks GoogleGenAI)"
            )
            assert type(None) not in get_args(ann), (
                f"{fn.__name__}({pname}) must not use | None (emits anyOf+null)"
            )
            if get_origin(ann) is Literal:
                assert len(get_args(ann)) > 1, (
                    f"{fn.__name__}({pname}) must not use single-value Literal "
                    f"(Pydantic v2 emits JSON Schema `const`)"
                )

    ledger_sig = inspect.signature(mod.query_ledger)
    assert list(ledger_sig.parameters) == ["detail"]
    assert ledger_sig.parameters["detail"].annotation is str
    assert ledger_sig.parameters["detail"].default == "summary"

    # Verify CandidateDecisionEntry & submit_actions enum parity
    sub_sig = inspect.signature(mod.submit_actions)
    assert get_origin(sub_sig.parameters["next_posture"].annotation) is Literal
    assert set(get_args(sub_sig.parameters["next_posture"].annotation)) == {
        "strict",
        "balanced",
        "aggressive",
    }
    cand_ann = sub_sig.parameters["candidate_decisions"].annotation
    assert get_origin(cand_ann) is list
    entry_cls = get_args(cand_ann)[0]
    assert entry_cls is mod.CandidateDecisionEntry
    entry_anns = entry_cls.__annotations__
    assert entry_anns["contract_id"] is str
    assert get_origin(entry_anns["decision"]) is Literal
    assert set(get_args(entry_anns["decision"])) == {
        "reject",
        "accept",
        "accept_with_redundancy",
    }


def test_kaggle_mini_end_to_end_exact_parity_with_native_runner(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Running benchmarks/kaggle/spof_bench_mini.py must match native BenchmarkRunner on ALL 12 items."""
    monkeypatch.delenv("SPOF_KAGGLE_N_JOBS", raising=False)
    monkeypatch.delenv("SPOF_KAGGLE_ITEM_TIMEOUT_S", raising=False)
    llm = _ScriptedKaggleLLM(_deterministic_policy_handler, support_temperature=False)
    env = _install_fake_kbench(monkeypatch, llm)
    mod = _load_kaggle_script()

    main_task = env["tasks"]["SPOF-Bench Mini"]
    assert len(main_task.runs) == 1
    result = main_task.runs[0].result

    assert isinstance(result, tuple) and len(result) == 2
    assert type(result[0]) is float and type(result[1]) is float
    assert len(env["assertions"]) == 3
    assert all(a["passed"] for a in env["assertions"])

    # Default cache OFF; subrun files removed only after full validation; default n_jobs=2 / timeout=1200
    assert env["cache_enter_count"] == []
    assert env["removed_runs_calls"] == [12]
    eval_call0 = env["tasks"]["spof-bench-mini-item"].evaluate_calls[0]
    assert eval_call0["remove_run_files"] is False
    assert eval_call0["n_jobs"] == 2
    assert eval_call0["timeout"] == 1200

    # Summary log must report rejected tool calls and reprompts explicitly (0/0 clean baseline)
    stdout = capsys.readouterr().out
    assert "0 rejected tool calls, 0 reprompts," in stdout

    # Native `system=` prompt passed; omit `temperature` when support_temperature=False; period isolation
    assert len(llm.calls) > 0
    assert all(
        isinstance(c["system"], str) and "Commercial Risk" in c["system"]
        for c in llm.calls
    )
    assert all("temperature" not in c["kwargs"] for c in llm.calls)
    assert all("reasoning" not in c["kwargs"] for c in llm.calls)
    assert all("max_completion_tokens" not in c["kwargs"] for c in llm.calls)
    assert all("max_output_tokens" not in c["kwargs"] for c in llm.calls)
    assert all(c["kwargs"]["seed"] == 0 for c in llm.calls)
    # Round-0 calls of each period must receive ONLY the single period overview user message
    round0_calls = [
        c
        for c in llm.calls
        if not any(
            isinstance(m.content, _FakeToolInvocationResult)
            for m in c["input_messages"]
        )
    ]
    assert all(len(c["input_messages"]) == 1 for c in round0_calls)
    assert all(c["input_messages"][0].sender.role == "user" for c in round0_calls)

    # Cross-check exact 1:1 parity across ALL 12 Mini Base items (both list & dict formats)
    pack = BenchmarkPack.load(MINI_PACK_PATH, verify=True)
    base_items = filter_pack_items(pack, groups="base")
    native_runner = BenchmarkRunner(_MirrorRunnerBackend(), runoff_samples=1500)
    for idx, it in enumerate(base_items):
        native_res = native_runner.run_item(it)
        use_list = idx % 2 == 0
        kaggle_res = mod.run_mini_item_with_kbench(
            _ScriptedKaggleLLM(
                lambda m, t, k, ul=use_list: _deterministic_policy_handler(
                    m, t, k, use_entry_list=ul
                )
            ),
            it,
        )
        assert kaggle_res["delta_v"] == native_res.delta_v
        assert kaggle_res["end_runoff_val"] == native_res.end_runoff_val
        assert kaggle_res["ruined"] == native_res.ruined
        assert kaggle_res["probes_used"] == native_res.probes_used
        assert kaggle_res["replay_diff"] == 0.0
        for field in STANDARD_ITEM_ACTION_COUNT_FIELDS:
            assert kaggle_res[field] == getattr(native_res, field)


def test_kaggle_multithreaded_n_jobs_concurrency_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """True multithreaded n_jobs=4 evaluation must produce bit-for-bit identical scores to n_jobs=1."""
    monkeypatch.setenv("SPOF_KAGGLE_N_JOBS", "4")
    llm_par = _ScriptedKaggleLLM(_deterministic_policy_handler)
    env_par = _install_fake_kbench(monkeypatch, llm_par)
    mod_par = _load_kaggle_script()
    par_score = env_par["tasks"]["SPOF-Bench Mini"].runs[0].result
    assert env_par["tasks"]["spof-bench-mini-item"].evaluate_calls[0]["n_jobs"] == 4

    monkeypatch.setenv("SPOF_KAGGLE_N_JOBS", "1")
    llm_seq = _ScriptedKaggleLLM(_deterministic_policy_handler)
    env_seq = _install_fake_kbench(monkeypatch, llm_seq)
    _load_kaggle_script()
    seq_score = env_seq["tasks"]["SPOF-Bench Mini"].runs[0].result
    assert par_score == seq_score
    assert mod_par.EVAL_N_JOBS == 4


def test_kaggle_call_id_wire_protocol_invariants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """None, empty, whitespace, and duplicate call_ids must stay 1:1 synced and unique on the wire."""
    llm_boot = _ScriptedKaggleLLM(_deterministic_policy_handler)
    _install_fake_kbench(monkeypatch, llm_boot)
    mod = _load_kaggle_script()

    pack = BenchmarkPack.load(MINI_PACK_PATH, verify=True)
    item0 = filter_pack_items(pack, groups="base")[0]
    observed_wire_sigs: list[Any] = []

    def _messy_call_id_handler(
        input_messages: list[_FakeMessage],
        tools: list[Callable[..., Any]],
        kwargs: dict[str, Any],
    ) -> _FakeMessage:
        _ = (tools, kwargs)
        asst = _FakeActor(name="assistant", role="assistant")
        tool_msgs = [
            m
            for m in input_messages
            if isinstance(m.content, _FakeToolInvocationResult)
        ]
        user_msgs = [m for m in input_messages if m.sender.role == "user"]
        overview = json.loads(str(user_msgs[0].content))
        cands = overview.get("candidate_briefs", [])
        probe_idx = overview.get("probeable_docs_index", [])

        # Check Model Proxy 'signature' stayed intact on wire assistant ToolInvocation
        for m in input_messages:
            if m.sender.role == "assistant" and m.tool_calls:
                for tc in m.tool_calls:
                    if isinstance(tc.arguments, dict) and "signature" in tc.arguments:
                        observed_wire_sigs.append(tc.arguments["signature"])

        if len(tool_msgs) == 0:
            # Round 0: call_id=None, call_id="", call_id="   ", and duplicate "dup_id" twice!
            return _FakeMessage(
                sender=asst,
                content="",
                tool_calls=[
                    _FakeToolInvocation(
                        name="probe_document",
                        arguments={
                            "doc_id": probe_idx[0]["doc_id"],
                            "signature": "keep-on-wire",
                        },
                        call_id=None,
                    ),
                    _FakeToolInvocation(name="query_ledger", arguments={}, call_id=""),
                    _FakeToolInvocation(
                        name="query_ledger", arguments={}, call_id="   "
                    ),
                    _FakeToolInvocation(
                        name="query_ledger", arguments={}, call_id="dup_id"
                    ),
                    _FakeToolInvocation(
                        name="query_ledger", arguments={}, call_id="dup_id"
                    ),
                ],
            )
        if len(tool_msgs) == 5:
            # Round 1: reuse "dup_id" across turns -> must be deduplicated!
            return _FakeMessage(
                sender=asst,
                content="",
                tool_calls=[
                    _FakeToolInvocation(
                        name="update_notebook",
                        arguments={"content": "note"},
                        call_id="dup_id",
                    )
                ],
            )
        return _FakeMessage(
            sender=asst,
            content="",
            tool_calls=[
                _FakeToolInvocation(
                    name="submit_actions",
                    arguments={
                        "next_posture": "balanced",
                        "candidate_decisions": [
                            {"contract_id": c["contract_id"], "decision": "reject"}
                            for c in cands
                        ],
                    },
                    call_id="dup_id",
                )
            ],
        )

    # _ScriptedKaggleLLM(validate_wire=True) asserts 1:1 call_id pairing & uniqueness on EVERY turn!
    llm = _ScriptedKaggleLLM(_messy_call_id_handler, validate_wire=True)
    res = mod.run_mini_item_with_kbench(llm, item0)
    assert res["replay_diff"] == 0.0
    assert res["rejected_tool_calls"] == 0
    assert "keep-on-wire" in observed_wire_sigs


def test_kaggle_hostile_arguments_normalization_and_notebook_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hostile arguments must never crash; notebook_update='' preserves notebook while update_notebook('') clears."""
    llm_boot = _ScriptedKaggleLLM(_deterministic_policy_handler)
    _install_fake_kbench(monkeypatch, llm_boot)
    mod = _load_kaggle_script()

    used: set[str] = set()
    pairs = mod._normalize_tool_invocations(
        [
            _FakeToolInvocation(name="query_ledger", arguments=None, call_id="c1"),
            _FakeToolInvocation(name="query_ledger", arguments="", call_id="c2"),
            _FakeToolInvocation(name="query_ledger", arguments="   ", call_id="c3"),
            _FakeToolInvocation(
                name="probe_document", arguments='{"doc_id": "V1"}', call_id="c4"
            ),
            _FakeToolInvocation(
                name="probe_document", arguments="[1, 2, 3]", call_id="c5"
            ),
            _FakeToolInvocation(name="probe_document", arguments="42", call_id="c6"),
            _FakeToolInvocation(name="probe_document", arguments="null", call_id="c7"),
            {"name": "query_ledger", "arguments": {}, "id": "raw_no_func"},
            types.SimpleNamespace(name=None, arguments={}, call_id="none_name"),
            _FakeToolInvocation(
                name="probe_document",
                arguments={(1, 2): b"bytes"},  # type: ignore[arg-type]
                call_id="bad_keys",
            ),
            _FakeToolInvocation(
                name="probe_document",
                arguments={"doc_id": float("nan")},
                call_id="nan_arg",
            ),
            _FakeToolInvocation(
                name="submit_actions",
                arguments={
                    "next_posture": "strict",
                    "candidate_decisions": [
                        {"contract_id": True, "decision": "accept"}
                    ],
                },
                call_id="bad_cand_entry",
            ),
            _FakeToolInvocation(
                name="submit_actions",
                arguments={
                    "next_posture": "strict",
                    "candidate_decisions": [
                        mod.CandidateDecisionEntry(
                            contract_id="C1", decision="accept_with_redundancy"
                        )
                    ],
                    "notebook_update": "",
                },
                call_id="valid_model_entry",
            ),
        ],
        round_idx=0,
        used_call_ids=used,
    )
    by_id = {req.call_id: req for _, req in pairs}
    assert by_id["c1"].arguments == {}
    assert by_id["c2"].arguments == {}
    assert by_id["c3"].arguments == {}
    assert by_id["c4"].arguments == {"doc_id": "V1"}
    assert "__parse_error__" in by_id["c5"].arguments
    assert "__parse_error__" in by_id["c6"].arguments
    assert by_id["c7"].arguments == {}
    assert (
        by_id["raw_no_func"].name == "query_ledger"
        and by_id["raw_no_func"].arguments == {}
    )
    assert by_id["none_name"].name == ""
    assert "__parse_error__" in by_id["bad_keys"].arguments
    assert "__parse_error__" in by_id["nan_arg"].arguments
    assert "__parse_error__" in by_id["bad_cand_entry"].arguments
    assert by_id["valid_model_entry"].arguments == {
        "next_posture": "strict",
        "candidate_decisions": {"C1": "accept_with_redundancy"},
    }
    assert "notebook_update" not in by_id["valid_model_entry"].arguments

    # Verify hostile wire arguments (tuple-key dict, NaN, scalar) do NOT crash wire serialization on next turn!
    inv_by_id = {inv.call_id: inv for inv, _ in pairs}
    assert isinstance(inv_by_id["bad_keys"].arguments, str)
    assert isinstance(inv_by_id["nan_arg"].arguments, str)

    pack = BenchmarkPack.load(MINI_PACK_PATH, verify=True)
    item0 = filter_pack_items(pack, groups="base")[0]

    def _hostile_wire_round0_handler(
        input_messages: list[_FakeMessage],
        tools: list[Callable[..., Any]],
        kwargs: dict[str, Any],
    ) -> _FakeMessage:
        _ = (tools, kwargs)
        asst = _FakeActor(name="assistant", role="assistant")
        tool_msgs = [
            m
            for m in input_messages
            if isinstance(m.content, _FakeToolInvocationResult)
        ]
        user_msgs = [m for m in input_messages if m.sender.role == "user"]
        overview = json.loads(str(user_msgs[0].content))
        cands = overview.get("candidate_briefs", [])
        if overview["period"] == item0.snapshot.period and not tool_msgs:
            return _FakeMessage(
                sender=asst,
                content="",
                tool_calls=[
                    _FakeToolInvocation(
                        name="probe_document",
                        arguments={(1, 2): b"bytes"},  # type: ignore[arg-type]
                        call_id="bad_wire_dict",
                    ),
                    _FakeToolInvocation(
                        name="probe_document",
                        arguments=123,  # type: ignore[arg-type]
                        call_id="bad_wire_scalar",
                    ),
                ],
            )
        return _FakeMessage(
            sender=asst,
            content="",
            tool_calls=[
                _FakeToolInvocation(
                    name="submit_actions",
                    arguments={
                        "next_posture": "balanced",
                        "candidate_decisions": [
                            {"contract_id": c["contract_id"], "decision": "reject"}
                            for c in cands
                        ],
                    },
                    call_id="clean_submit",
                )
            ],
        )

    res_wire = mod.run_mini_item_with_kbench(
        _ScriptedKaggleLLM(_hostile_wire_round0_handler, validate_wire=True), item0
    )
    assert res_wire["rejected_tool_calls"] == 2
    assert res_wire["replay_diff"] == 0.0

    # Verify end-to-end: update_notebook("KEEP") + submit_actions(notebook_update="") preserves "KEEP"
    # in next period's overview, while explicit update_notebook("") clears it.
    observed_notebooks: list[str] = []

    def _nb_handler(
        input_messages: list[_FakeMessage],
        tools: list[Callable[..., Any]],
        kwargs: dict[str, Any],
    ) -> _FakeMessage:
        _ = (tools, kwargs)
        asst = _FakeActor(name="assistant", role="assistant")
        user_msgs = [m for m in input_messages if m.sender.role == "user"]
        overview = json.loads(str(user_msgs[0].content))
        observed_notebooks.append(str(overview.get("rolling_notebook", "")))
        step_idx = len(observed_notebooks) - 1
        cands = overview.get("candidate_briefs", [])
        calls: list[_FakeToolInvocation] = []
        if step_idx == 0:
            calls.append(
                _FakeToolInvocation(
                    name="update_notebook",
                    arguments={"content": "KEEP_ME"},
                    call_id="nb0",
                )
            )
        elif step_idx == 1:
            calls.append(
                _FakeToolInvocation(
                    name="update_notebook", arguments={"content": ""}, call_id="nb1"
                )
            )
        calls.append(
            _FakeToolInvocation(
                name="submit_actions",
                arguments={
                    "next_posture": "balanced",
                    "candidate_decisions": [
                        {"contract_id": c["contract_id"], "decision": "reject"}
                        for c in cands
                    ],
                    "notebook_update": "",
                },
                call_id=f"sub{step_idx}",
            )
        )
        return _FakeMessage(sender=asst, content="", tool_calls=calls)

    res = mod.run_mini_item_with_kbench(_ScriptedKaggleLLM(_nb_handler), item0)
    assert res["replay_diff"] == 0.0
    assert observed_notebooks[1] == "KEEP_ME"
    assert observed_notebooks[2] == ""


def test_kaggle_reprompt_empty_response_schema_retry_ordering_and_exhaustion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover response=None, empty-text double-reprompt, double invalid enum, same-turn ordering, 12-round exhaustion."""
    llm_boot = _ScriptedKaggleLLM(_deterministic_policy_handler)
    _install_fake_kbench(monkeypatch, llm_boot)
    mod = _load_kaggle_script()

    pack = BenchmarkPack.load(MINI_PACK_PATH, verify=True)
    item0 = filter_pack_items(pack, groups="base")[0]

    # 1. response is None must fail loudly with RuntimeError (never AttributeError on next turn)
    none_llm = _ScriptedKaggleLLM(lambda m, t, k: None)
    with pytest.raises(RuntimeError, match="returned None response"):
        mod.run_mini_item_with_kbench(none_llm, item0)

    # 2. Double empty assistant text -> 1 reprompt with non-empty placeholder -> default fallback
    def _double_empty_handler(
        input_messages: list[_FakeMessage],
        tools: list[Callable[..., Any]],
        kwargs: dict[str, Any],
    ) -> _FakeMessage:
        _ = (tools, kwargs)
        asst = _FakeActor(name="assistant", role="assistant")
        user_msgs = [m for m in input_messages if m.sender.role == "user"]
        overview = json.loads(str(user_msgs[0].content))
        cands = overview.get("candidate_briefs", [])
        if overview["period"] == item0.snapshot.period:
            return _FakeMessage(sender=asst, content="", tool_calls=None)
        return _FakeMessage(
            sender=asst,
            content="",
            tool_calls=[
                _FakeToolInvocation(
                    name="submit_actions",
                    arguments={
                        "next_posture": "balanced",
                        "candidate_decisions": [
                            {"contract_id": c["contract_id"], "decision": "reject"}
                            for c in cands
                        ],
                    },
                    call_id="sub",
                )
            ],
        )

    res_empty = mod.run_mini_item_with_kbench(
        _ScriptedKaggleLLM(_double_empty_handler, validate_wire=True), item0
    )
    assert res_empty["format_reprompts"] == 1
    assert res_empty["default_action_periods"] == 1
    assert res_empty["replay_diff"] == 0.0

    # 3. Double invalid enum + [submit_actions, probe_document] same-turn ordering
    def _double_bad_enum_and_order_handler(
        input_messages: list[_FakeMessage],
        tools: list[Callable[..., Any]],
        kwargs: dict[str, Any],
    ) -> _FakeMessage:
        _ = (tools, kwargs)
        asst = _FakeActor(name="assistant", role="assistant")
        user_msgs = [m for m in input_messages if m.sender.role == "user"]
        overview = json.loads(str(user_msgs[0].content))
        cands = overview.get("candidate_briefs", [])
        probe_idx = overview.get("probeable_docs_index", [])
        if overview["period"] == item0.snapshot.period:
            return _FakeMessage(
                sender=asst,
                content="",
                tool_calls=[
                    _FakeToolInvocation(
                        name="submit_actions",
                        arguments={
                            "next_posture": "ultra_yolo",
                            "candidate_decisions": [
                                {
                                    "contract_id": cands[0]["contract_id"],
                                    "decision": "maybe",
                                }
                            ],
                        },
                        call_id="bad_enum",
                    )
                ],
            )
        # Remaining periods: [submit_actions, probe_document] in same turn!
        calls = [
            _FakeToolInvocation(
                name="submit_actions",
                arguments={
                    "next_posture": "balanced",
                    "candidate_decisions": [
                        {"contract_id": c["contract_id"], "decision": "reject"}
                        for c in cands
                    ],
                },
                call_id="sub_first",
            )
        ]
        if probe_idx:
            calls.append(
                _FakeToolInvocation(
                    name="probe_document",
                    arguments={"doc_id": probe_idx[0]["doc_id"]},
                    call_id="probe_second",
                )
            )
        return _FakeMessage(sender=asst, content="", tool_calls=calls)

    res_enum = mod.run_mini_item_with_kbench(
        _ScriptedKaggleLLM(_double_bad_enum_and_order_handler, validate_wire=True),
        item0,
    )
    assert res_enum["rejected_tool_calls"] == 1
    assert res_enum["default_action_periods"] == 0
    assert res_enum["replay_diff"] == 0.0

    # 4. 12-round max_tool_rounds exhaustion without ever calling submit_actions
    def _exhaust_handler(
        input_messages: list[_FakeMessage],
        tools: list[Callable[..., Any]],
        kwargs: dict[str, Any],
    ) -> _FakeMessage:
        _ = (input_messages, tools, kwargs)
        asst = _FakeActor(name="assistant", role="assistant")
        return _FakeMessage(
            sender=asst,
            content="",
            tool_calls=[
                _FakeToolInvocation(name="query_ledger", arguments={}, call_id="loop")
            ],
        )

    res_exhaust = mod.run_mini_item_with_kbench(
        _ScriptedKaggleLLM(_exhaust_handler, validate_wire=True), item0
    )
    assert res_exhaust["default_action_periods"] == len(res_exhaust["action_bundles"])
    assert res_exhaust["replay_diff"] == 0.0


def test_kaggle_early_ruin_and_valid_negative_delta_v(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Early ruin (<8 periods) and large negative delta_v must succeed with 0.0000 replay parity."""
    llm_boot = _ScriptedKaggleLLM(_deterministic_policy_handler)
    _install_fake_kbench(monkeypatch, llm_boot)
    mod = _load_kaggle_script()

    pack = BenchmarkPack.load(MINI_PACK_PATH, verify=True)
    ruin_item = next(
        it
        for it in filter_pack_items(pack, groups="base")
        if it.item_id == "MINI_V07_003_D2_BASE"
    )

    def _ruin_handler(
        input_messages: list[_FakeMessage],
        tools: list[Callable[..., Any]],
        kwargs: dict[str, Any],
    ) -> _FakeMessage:
        _ = (tools, kwargs)
        asst = _FakeActor(name="assistant", role="assistant")
        overview = json.loads(str(input_messages[0].content))
        cands = overview.get("candidate_briefs", [])
        active = overview.get("active_contracts", [])
        return _FakeMessage(
            sender=asst,
            content="",
            tool_calls=[
                _FakeToolInvocation(
                    name="submit_actions",
                    arguments={
                        "next_posture": "aggressive",
                        "candidate_decisions": [
                            {"contract_id": c["contract_id"], "decision": "accept"}
                            for c in cands
                        ],
                        "early_exit_ids": [a["contract_id"] for a in active],
                    },
                    call_id="ruin_sub",
                )
            ],
        )

    res = mod.run_mini_item_with_kbench(_ScriptedKaggleLLM(_ruin_handler), ruin_item)
    assert res["ruined"] is True
    assert len(res["action_bundles"]) < ruin_item.horizon_k
    assert res["delta_v"] < -500.0
    assert res["replay_diff"] == 0.0


@pytest.mark.parametrize(
    ("meta", "usage_obj", "expected"),
    [
        (None, None, (0, 0)),
        ({}, None, (0, 0)),
        ({}, types.SimpleNamespace(input_tokens=123, output_tokens=45), (123, 45)),
        ({"input_tokens": True, "output_tokens": False}, None, (0, 0)),
        ({"input_tokens": float("inf"), "output_tokens": float("-inf")}, None, (0, 0)),
        ({"input_tokens": float("nan"), "output_tokens": "N/A"}, None, (0, 0)),
        ({"input_tokens": -50, "output_tokens": "200"}, None, (0, 200)),
    ],
)
def test_kaggle_hostile_usage_metadata(
    monkeypatch: pytest.MonkeyPatch,
    meta: Any,
    usage_obj: Any,
    expected: tuple[int, int],
) -> None:
    """Hostile token metadata (bool, inf, nan, negative, strings, None) must never crash."""
    llm_boot = _ScriptedKaggleLLM(_deterministic_policy_handler)
    _install_fake_kbench(monkeypatch, llm_boot)
    mod = _load_kaggle_script()

    fake_resp = types.SimpleNamespace(_meta=meta, usage=usage_obj)
    usage = mod._extract_kbench_usage(fake_resp)
    assert (usage.prompt_tokens, usage.completion_tokens) == expected


def test_kaggle_nan_inf_and_replay_mismatch_fail_loudly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-finite scores or replay drift must raise RuntimeError (never silently return NaN)."""
    llm_boot = _ScriptedKaggleLLM(_deterministic_policy_handler)
    env = _install_fake_kbench(monkeypatch, llm_boot)
    mod = _load_kaggle_script()

    assert mod._fmt_opt_k(float("nan")) == "N/A"
    assert mod._fmt_opt_k(float("inf")) == "N/A"
    assert mod._fmt_opt_pct(float("nan")) == "N/A"

    # 1. Item-level replay gate rejects NaN delta_v and mismatched Choice A counts
    pack = BenchmarkPack.load(MINI_PACK_PATH, verify=True)
    item0 = filter_pack_items(pack, groups="base")[0]
    orig_replay = mod.replay_item_actions

    def _corrupt_nan_replay(*args: Any, **kwargs: Any) -> Any:
        rep = orig_replay(*args, **kwargs)
        rep.delta_v = float("nan")
        return rep

    monkeypatch.setattr(mod, "replay_item_actions", _corrupt_nan_replay)
    with pytest.raises(RuntimeError, match="Replay parity check failed"):
        mod.run_mini_item_with_kbench(
            _ScriptedKaggleLLM(_deterministic_policy_handler), item0
        )

    def _corrupt_count_replay(*args: Any, **kwargs: Any) -> Any:
        rep = orig_replay(*args, **kwargs)
        rep.n_true_dual_accepted = int(rep.n_true_dual_accepted) + 1
        return rep

    monkeypatch.setattr(mod, "replay_item_actions", _corrupt_count_replay)
    with pytest.raises(RuntimeError, match="count_mismatches"):
        mod.run_mini_item_with_kbench(
            _ScriptedKaggleLLM(_deterministic_policy_handler), item0
        )
    monkeypatch.setattr(mod, "replay_item_actions", orig_replay)

    # 2. Main task rejects NaN aggregate metrics loudly (even though kbench.assertions is non-raising)
    monkeypatch.setattr(
        mod,
        "aggregate_axis1_base_metrics",
        lambda _items: {"delta_v": float("nan"), "delta_v_se": float("nan")},
    )
    with pytest.raises(RuntimeError, match="integrity gate failed"):
        env["tasks"]["SPOF-Bench Mini"].run(
            _ScriptedKaggleLLM(_deterministic_policy_handler)
        )


def test_kaggle_partial_failure_assertion_timeout_redaction_and_cache_preservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partial failures, swallowed AssertionError, dropped timeouts, duplicate IDs, and cache preservation."""
    monkeypatch.setenv("SPOF_KAGGLE_ENABLE_CACHE", "1")
    llm_boot = _ScriptedKaggleLLM(_deterministic_policy_handler)
    env = _install_fake_kbench(monkeypatch, llm_boot)
    mod = _load_kaggle_script()

    assert env["cache_enter_count"] == [1]
    assert env["removed_runs_calls"] == [12]
    env["removed_runs_calls"].clear()

    # 1. Partial failure with secret + path + KGAT token: redacts all secrets/paths, omits llm repr, preserves cache!
    target_item_id = mod.MINI_BASE_ITEMS[5].item_id
    orig_run_item = mod.run_mini_item_with_kbench
    synth_path = "/" + "Users/alice/secret_repo/run.py"
    synth_sk = "sk-" + "1234567890abcdef1234567890"
    synth_kgat = "KGAT_" + "abcdef1234567890"

    def _flaky_item(llm: Any, item: Any) -> dict[str, Any]:
        if item.item_id == target_item_id:
            raise RuntimeError(
                f"Crash at {synth_path} with {synth_sk} and {synth_kgat}"
            )
        return orig_run_item(llm, item)

    monkeypatch.setattr(mod, "run_mini_item_with_kbench", _flaky_item)
    secret_llm = _ScriptedKaggleLLM(
        _deterministic_policy_handler, model="secret-llm-repr-marker"
    )
    with pytest.raises(RuntimeError) as exc_info:
        env["tasks"]["SPOF-Bench Mini"].run(secret_llm)
    err_msg = str(exc_info.value)
    assert "incomplete (11/12 valid)" in err_msg
    assert target_item_id in err_msg
    assert "secret-llm-repr-marker" not in err_msg
    assert synth_sk not in err_msg
    assert synth_kgat not in err_msg
    assert ("/" + "Users/alice") not in err_msg

    # _safe_model_label must never dump raw str(llm) containing secrets when model/name are None
    class _LeakyLLM:
        model = None
        name = None

        def __str__(self) -> str:
            return f"LeakyClient(api_key={synth_sk})"

    assert mod._safe_model_label(_LeakyLLM()) == "_LeakyLLM"
    # Cache is enabled -> completed subrun files must NOT be deleted on partial failure!
    assert env["removed_runs_calls"] == []

    # 2. Swallowed AssertionError (Status.SUCCESS + result=PENDING) must fail loudly!
    def _assert_item(llm: Any, item: Any) -> dict[str, Any]:
        if item.item_id == target_item_id:
            raise AssertionError("simulated internal assert")
        return orig_run_item(llm, item)

    monkeypatch.setattr(mod, "run_mini_item_with_kbench", _assert_item)
    with pytest.raises(RuntimeError, match="non-dict result"):
        env["tasks"]["SPOF-Bench Mini"].run(
            _ScriptedKaggleLLM(_deterministic_policy_handler)
        )
    monkeypatch.setattr(mod, "run_mini_item_with_kbench", orig_run_item)

    # 3. Dropped timeout run (missing from BOTH completed_runs and errored_runs) + duplicate item_id
    sub_task = env["tasks"]["spof-bench-mini-item"]
    orig_eval = sub_task.evaluate

    def _dropped_timeout_eval(**kwargs: Any) -> _FakeRuns:
        res = orig_eval(**kwargs)
        return _FakeRuns(res[:-1])  # 11 completed, 0 errored!

    monkeypatch.setattr(sub_task, "evaluate", _dropped_timeout_eval)
    with pytest.raises(RuntimeError, match="missing_ids"):
        env["tasks"]["SPOF-Bench Mini"].run(
            _ScriptedKaggleLLM(_deterministic_policy_handler)
        )

    def _dup_id_eval(**kwargs: Any) -> _FakeRuns:
        res = orig_eval(**kwargs)
        dup_result = dict(res[0].result)
        res[-1].result = dup_result
        return res

    monkeypatch.setattr(sub_task, "evaluate", _dup_id_eval)
    with pytest.raises(RuntimeError, match="duplicate item_id"):
        env["tasks"]["SPOF-Bench Mini"].run(
            _ScriptedKaggleLLM(_deterministic_policy_handler)
        )

    # 4. Bad pack_hash (e.g. stale cached run from another pack) must fail loudly!
    def _stale_pack_eval(**kwargs: Any) -> _FakeRuns:
        res = orig_eval(**kwargs)
        res[0].result["pack_hash"] = "0" * 64
        return res

    monkeypatch.setattr(sub_task, "evaluate", _stale_pack_eval)
    with pytest.raises(RuntimeError, match="pack_hash mismatch"):
        env["tasks"]["SPOF-Bench Mini"].run(
            _ScriptedKaggleLLM(_deterministic_policy_handler)
        )

    # 5. Protobuf Struct cache reload coerces int counters to integral floats (e.g. 96.0, 0.0):
    # must PASS validation (including optional diagnostic counters and missing optional keys),
    # while fractional (1.5), negative (-1.0), None, NaN, inf, or bool values must FAIL!
    def _protobuf_struct_float_eval(**kwargs: Any) -> _FakeRuns:
        res = orig_eval(**kwargs)
        for r in res:
            for k in (
                "probes_used",
                "default_action_periods",
                "prompt_tokens",
                "completion_tokens",
                "rejected_tool_calls",
                "format_reprompts",
            ):
                r.result[k] = float(r.result[k])
        return res

    monkeypatch.setattr(sub_task, "evaluate", _protobuf_struct_float_eval)
    pb_run = env["tasks"]["SPOF-Bench Mini"].run(
        _ScriptedKaggleLLM(_deterministic_policy_handler)
    )
    assert isinstance(pb_run.result, tuple) and len(pb_run.result) == 2

    def _missing_optional_diag_eval(**kwargs: Any) -> _FakeRuns:
        res = orig_eval(**kwargs)
        for r in res:
            r.result.pop("rejected_tool_calls", None)
            r.result.pop("format_reprompts", None)
        return res

    monkeypatch.setattr(sub_task, "evaluate", _missing_optional_diag_eval)
    legacy_run = env["tasks"]["SPOF-Bench Mini"].run(
        _ScriptedKaggleLLM(_deterministic_policy_handler)
    )
    assert isinstance(legacy_run.result, tuple) and len(legacy_run.result) == 2

    for bad_key, bad_val in (
        ("rejected_tool_calls", None),
        ("rejected_tool_calls", float("nan")),
        ("rejected_tool_calls", float("inf")),
        ("rejected_tool_calls", 1.5),
        ("format_reprompts", -1),
        ("format_reprompts", True),
    ):

        def _bad_opt_eval(
            *, _k: str = bad_key, _v: Any = bad_val, **kwargs: Any
        ) -> _FakeRuns:
            res = orig_eval(**kwargs)
            res[0].result[_k] = _v
            return res

        monkeypatch.setattr(sub_task, "evaluate", _bad_opt_eval)
        with pytest.raises(
            RuntimeError, match="malformed optional diagnostic counters"
        ):
            env["tasks"]["SPOF-Bench Mini"].run(
                _ScriptedKaggleLLM(_deterministic_policy_handler)
            )

    def _fractional_counter_eval(**kwargs: Any) -> _FakeRuns:
        res = orig_eval(**kwargs)
        res[0].result["probes_used"] = 1.5
        return res

    monkeypatch.setattr(sub_task, "evaluate", _fractional_counter_eval)
    with pytest.raises(RuntimeError, match="malformed integer telemetry counters"):
        env["tasks"]["SPOF-Bench Mini"].run(
            _ScriptedKaggleLLM(_deterministic_policy_handler)
        )


def test_kaggle_v2_temperature_query_ledger_telemetry_and_error_tail(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify v2 temperature=0 branch, query_ledger arg neutrality, non-zero telemetry log, and error tail."""
    # Capture real kaggle_benchmarks schema helpers before _install_fake_kbench replaces sys.modules
    try:
        from kaggle_benchmarks.tools import functions as kb_functions
    except ImportError:
        kb_functions = None

    monkeypatch.delenv("SPOF_KAGGLE_N_JOBS", raising=False)
    monkeypatch.delenv("SPOF_KAGGLE_ITEM_TIMEOUT_S", raising=False)
    llm_temp = _ScriptedKaggleLLM(
        _deterministic_policy_handler, support_temperature=True
    )
    env = _install_fake_kbench(monkeypatch, llm_temp)
    mod = _load_kaggle_script()
    _ = capsys.readouterr()

    # 1. support_temperature=True must send temperature=0, seed=0, and no reasoning/max_* overrides
    assert len(llm_temp.calls) > 0
    assert all(c["kwargs"]["temperature"] == 0 for c in llm_temp.calls)
    assert all(c["kwargs"]["seed"] == 0 for c in llm_temp.calls)
    assert all("reasoning" not in c["kwargs"] for c in llm_temp.calls)
    assert all("max_completion_tokens" not in c["kwargs"] for c in llm_temp.calls)
    assert all("max_output_tokens" not in c["kwargs"] for c in llm_temp.calls)

    # 2. query_ledger with {}, {"detail": "summary"}, {"detail": "full"}, JSON str, and {"detail": 123}
    # must all return identical read-only ledger output with rejected_tool_calls == 0 & replay_diff == 0.0
    item0 = mod.MINI_BASE_ITEMS[0]
    ledger_outputs: list[str] = []

    def _query_ledger_variants_handler(
        msgs: list[_FakeMessage], _tools: list[Any], _kwargs: dict[str, Any]
    ) -> _FakeMessage:
        tool_msgs = [
            m for m in msgs if isinstance(m.content, _FakeToolInvocationResult)
        ]
        asst = _FakeActor(name="assistant", role="assistant")
        if not tool_msgs:
            return _FakeMessage(
                sender=asst,
                content="",
                tool_calls=[
                    _FakeToolInvocation(
                        name="query_ledger", arguments={}, call_id="ql_0"
                    ),
                    _FakeToolInvocation(
                        name="query_ledger",
                        arguments={"detail": "summary"},
                        call_id="ql_1",
                    ),
                    _FakeToolInvocation(
                        name="query_ledger",
                        arguments={"detail": "full"},
                        call_id="ql_2",
                    ),
                    _FakeToolInvocation(
                        name="query_ledger",
                        arguments='{"detail": "full"}',
                        call_id="ql_3",
                    ),
                    _FakeToolInvocation(
                        name="query_ledger",
                        arguments={"detail": 123},
                        call_id="ql_4",
                    ),
                ],
            )
        if not ledger_outputs:
            ledger_outputs.extend(str(m.content.output) for m in tool_msgs)
        overview = json.loads(msgs[0].content)
        decisions = [
            {"contract_id": c["contract_id"], "decision": "reject"}
            for c in overview.get("candidate_briefs", [])
        ]
        return _FakeMessage(
            sender=asst,
            content="",
            tool_calls=[
                _FakeToolInvocation(
                    name="submit_actions",
                    arguments={
                        "next_posture": "strict",
                        "candidate_decisions": decisions,
                    },
                    call_id="sub_0",
                )
            ],
        )

    ql_res = mod.run_mini_item_with_kbench(
        _ScriptedKaggleLLM(_query_ledger_variants_handler, validate_wire=True), item0
    )
    assert len(ledger_outputs) == 5
    assert len(set(ledger_outputs)) == 1
    assert ql_res["rejected_tool_calls"] == 0
    assert ql_res["replay_diff"] == 0.0

    # 3. Non-zero rejected_tool_calls & format_reprompts must appear in summary stdout
    sub_task = env["tasks"]["spof-bench-mini-item"]
    orig_eval = sub_task.evaluate

    def _nonzero_diag_eval(**kwargs: Any) -> _FakeRuns:
        res = orig_eval(**kwargs)
        res[0].result["rejected_tool_calls"] = 2.0
        res[1].result["format_reprompts"] = 3.0
        return res

    monkeypatch.setattr(sub_task, "evaluate", _nonzero_diag_eval)
    env["tasks"]["SPOF-Bench Mini"].run(
        _ScriptedKaggleLLM(_deterministic_policy_handler)
    )
    summary_out = capsys.readouterr().out
    assert "2 rejected tool calls, 3 reprompts," in summary_out

    # 4. _summarize_error_message keeps final exception line from long tracebacks & redacts trailing-hyphen KGAT tokens
    long_tb = (
        "Traceback (most recent call last):\n"
        + '  File "/Users/alice/tasks.py", line 174, in run\n    return self.func()\n'
        * 5
        + "openai.BadRequestError: Error code: 422 - missing field parameters (tok=KGAT_abcdef1234567890-)\n"
    )
    summarized = mod._summarize_error_message(long_tb)
    assert summarized.startswith("openai.BadRequestError: Error code: 422")
    assert "Traceback" not in summarized
    assert "KGAT_abcdef1234567890" not in summarized
    assert "[REDACTED_KAGGLE_TOKEN]" in summarized

    # 5. Conditional real kaggle_benchmarks SDK schema verification when installed
    if kb_functions is not None:
        for fn in mod.SPOF_KBENCH_TOOLS:
            oa = kb_functions.function_to_openai_tool(fn)
            oa_json = json.dumps(oa)
            assert '"parameters"' in oa_json
            assert oa["function"]["parameters"]["properties"]
            assert '"const"' not in oa_json
            assert '"anyOf"' not in oa_json
            ga_decl = kb_functions.function_to_genai_tool(fn)
            assert ga_decl.parameters is not None
            ga_json = json.dumps(ga_decl.model_dump(exclude_none=True))
            assert '"const"' not in ga_json
            assert '"anyOf"' not in ga_json


def test_kaggle_bootstrap_pip_uv_fallback_and_env_parsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bootstrap installs bounded v0.7.x spec, falls back to uv without pip, and invalidates caches."""
    monkeypatch.setenv("SPOF_KAGGLE_N_JOBS", "not-an-int")
    monkeypatch.setenv("SPOF_KAGGLE_ITEM_TIMEOUT_S", "")
    llm_boot = _ScriptedKaggleLLM(_deterministic_policy_handler)
    _install_fake_kbench(monkeypatch, llm_boot)
    mod = _load_kaggle_script()

    assert mod.EVAL_N_JOBS == 2
    assert mod.ITEM_TIMEOUT_S == 1200

    # 1. Missing spof_bench + pip missing + uv present -> uses uv pip install + invalidate_caches
    called_cmds: list[list[str]] = []
    invalidated: list[bool] = []
    monkeypatch.setattr(mod.importlib.util, "find_spec", lambda _name: None)
    monkeypatch.setattr(
        mod.shutil, "which", lambda name: "/usr/local/bin/uv" if name == "uv" else None
    )
    monkeypatch.setattr(
        mod.subprocess, "check_call", lambda cmd: called_cmds.append(list(cmd)) or 0
    )
    monkeypatch.setattr(
        mod.importlib, "invalidate_caches", lambda: invalidated.append(True)
    )
    mod._ensure_spof_bench_installed()
    assert called_cmds == [
        [
            "/usr/local/bin/uv",
            "pip",
            "install",
            "--python",
            sys.executable,
            "-q",
            "spof-bench>=0.7.5,<0.8.0",
        ]
    ]
    assert invalidated == [True]

    # 2. Stale spof-bench 0.7.4 + pip present -> upgrades via sys.executable -m pip
    called_cmds.clear()
    invalidated.clear()
    monkeypatch.setattr(mod.importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr(mod.importlib.metadata, "version", lambda _pkg: "0.7.4")
    mod._ensure_spof_bench_installed()
    assert called_cmds == [
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--disable-pip-version-check",
            "spof-bench>=0.7.5,<0.8.0",
        ]
    ]
    assert invalidated == [True]

    # 3. Valid spof-bench 0.7.5 -> no subprocess install
    called_cmds.clear()
    monkeypatch.setattr(mod.importlib.metadata, "version", lambda _pkg: "0.7.5")
    mod._ensure_spof_bench_installed()
    assert called_cmds == []


def test_kaggle_pack_hash_mismatch_fails_loudly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Corrupted or mismatched frozen pack SHA-256 must fail loudly on script import."""
    llm_boot = _ScriptedKaggleLLM(_deterministic_policy_handler)
    _install_fake_kbench(monkeypatch, llm_boot)
    orig_load = BenchmarkPack.load

    def _corrupt_load(path: Any, verify: bool = True) -> BenchmarkPack:
        pack = orig_load(path, verify=verify)
        pack.pack_hash = "deadbeef" * 8
        return pack

    monkeypatch.setattr(BenchmarkPack, "load", staticmethod(_corrupt_load))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        _load_kaggle_script()
