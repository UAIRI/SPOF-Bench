"""Regression tests for safe CLI defaults, action-bundle replay, and worker fault isolation."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

import forkbench.cli as cli_mod
import forkbench.decision_model as dm_mod
from forkbench.benchmark_pack import BenchmarkPack
from forkbench.cli_preflight import (
    default_checkpoint_path,
    default_dm_output_path,
    default_eval_output_path,
)
from forkbench.runner import (
    BenchmarkRunner,
    LLMBackend,
    LLMResponse,
    MockPersonaBackend,
    TokenUsage,
    ToolCallRequest,
)
from forkbench.verify_replay import verify_eval

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FlakyParallelBackend(LLMBackend):
    """Thread-safe test backend that fails on a specific item_id (or first call to it) and otherwise submits valid actions."""

    def __init__(self, fail_once_item_ids: set[str] | None = None, fail_always_item_ids: set[str] | None = None):
        self.model_name = "test/flaky-parallel"
        self._fail_once = set(fail_once_item_ids or ())
        self._fail_always = set(fail_always_item_ids or ())
        self._failed_once_already: set[str] = set()
        self._lock = threading.Lock()
        self.calls_by_item: dict[str, int] = {}

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        # Extract period overview JSON from the user message to identify which item/candidates we are running
        user_msg = next((m["content"] for m in messages if m.get("role") == "user"), "{}")
        ov = json.loads(user_msg)
        cands = ov.get("candidates") or []
        # Deterministic key to distinguish items if needed via current_item_id context (injected by runner hook in test)
        item_tag = getattr(self, "_current_tag", "")
        if item_tag:
            with self._lock:
                self.calls_by_item[item_tag] = self.calls_by_item.get(item_tag, 0) + 1
                if item_tag in self._fail_always:
                    raise RuntimeError(f"HTTP 502 Bad Gateway for {item_tag}")
                if item_tag in self._fail_once and item_tag not in self._failed_once_already:
                    self._failed_once_already.add(item_tag)
                    raise RuntimeError(f"HTTP 502 transient error for {item_tag}")
        decisions = {c["contract_id"]: "reject" for c in cands}
        return LLMResponse(
            tool_calls=[
                ToolCallRequest(
                    call_id="call_submit",
                    name="submit_actions",
                    arguments={
                        "next_posture": "balanced",
                        "candidate_decisions": decisions,
                        "mitigate_active_ids": [],
                        "early_exit_ids": [],
                        "mask_breach_ids": [],
                        "notebook_update": "ok",
                    },
                )
            ],
            text="",
            usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
        )


class _ItemAwareRunner(BenchmarkRunner):
    """Subclass that fails deterministically on specified item_ids while running real `run_item` for others."""

    def __init__(
        self,
        backend: LLMBackend,
        *,
        fail_item_ids: set[str],
        runoff_samples: int = 100,
        save_transcripts: bool = False,
    ):
        super().__init__(backend, runoff_samples=runoff_samples, save_transcripts=save_transcripts)
        self.fail_item_ids = set(fail_item_ids)
        self._lock = threading.Lock()
        self.executed_item_ids: list[str] = []

    def run_item(self, item: Any) -> Any:
        with self._lock:
            self.executed_item_ids.append(item.item_id)
        if item.item_id in self.fail_item_ids:
            raise RuntimeError(f"Simulated 502 error on {item.item_id}")
        return super().run_item(item)


# ---------------------------------------------------------------------------
# 1. Default spof-bench run writes output + sibling checkpoint and passes verify
# ---------------------------------------------------------------------------


def test_spof_bench_default_invocation_writes_output_checkpoint_and_verifies(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            "spof-bench",
            "--pack",
            "mini",
            "--provider",
            "mock",
            "--model",
            "frontier_multihop",
            "--max-items",
            "2",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"

    saved_json = tmp_path / default_eval_output_path("mock", "frontier_multihop")
    saved_ckpt = default_checkpoint_path(saved_json)
    assert saved_json.exists(), f"Expected default output at {saved_json}"
    assert saved_ckpt.exists(), f"Expected sibling checkpoint at {saved_ckpt}"

    payload = json.loads(saved_json.read_text(encoding="utf-8"))
    assert len(payload["items"]) == 2
    for rec in payload["items"]:
        assert len(rec["transcripts"]) >= 1
        assert len(rec["action_bundles"]) >= 1

    # Verify via spof-bench-verify CLI (both standard and --strict-transcripts)
    v_proc = subprocess.run(
        ["spof-bench-verify", "--pack", "mini", "--eval", str(saved_json)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert v_proc.returncode == 0, f"verify stdout:\n{v_proc.stdout}\nstderr:\n{v_proc.stderr}"
    assert verify_eval("mini", saved_json, strict_transcripts=True) == 0


# ---------------------------------------------------------------------------
# 2. All four native entry points with --no-save-transcripts still record
#    action_bundles and pass spof-bench-verify
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "cmd_prefix"),
    [
        ("spof-bench", ["spof-bench", "--provider", "mock", "--model", "frontier_multihop"]),
        ("spof-bench-dm", ["spof-bench-dm", "--provider", "mock"]),
        (
            "eval_model.py",
            [sys.executable, str(REPO_ROOT / "scripts" / "eval_model.py"), "--provider", "mock", "--model", "frontier_multihop"],
        ),
        (
            "run_decision_model.py",
            [sys.executable, str(REPO_ROOT / "scripts" / "run_decision_model.py"), "--provider", "mock"],
        ),
    ],
)
def test_all_four_entrypoints_no_save_transcripts_still_pass_verify(
    label: str,
    cmd_prefix: list[str],
    tmp_path: Path,
) -> None:
    out_json = tmp_path / f"{label.replace('.', '_')}_no_tr.json"
    proc = subprocess.run(
        [
            *cmd_prefix,
            "--pack",
            "mini",
            "--max-items",
            "1",
            "--no-save-transcripts",
            "--out",
            str(out_json),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{label} failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(data["items"]) == 1
    assert data["items"][0]["transcripts"] == []
    assert len(data["items"][0]["action_bundles"]) >= 1
    assert verify_eval("mini", out_json) == 0


# ---------------------------------------------------------------------------
# 3. --no-checkpoint opt-out & scripts/run_decision_model.py defaults
# ---------------------------------------------------------------------------


def test_no_checkpoint_opt_out_skips_ckpt_file(tmp_path: Path) -> None:
    out_llm = tmp_path / "llm_ephemeral.json"
    cli_mod.main(
        [
            "--pack",
            "mini",
            "--provider",
            "mock",
            "--model",
            "frontier_multihop",
            "--max-items",
            "1",
            "--no-checkpoint",
            "--out",
            str(out_llm),
        ]
    )
    assert out_llm.exists()
    assert not default_checkpoint_path(out_llm).exists()

    out_dm = tmp_path / "dm_ephemeral.json"
    dm_mod.cli_main(
        [
            "--pack",
            "mini",
            "--provider",
            "mock",
            "--max-items",
            "1",
            "--no-checkpoint",
            "--out",
            str(out_dm),
        ]
    )
    assert out_dm.exists()
    assert not default_checkpoint_path(out_dm).exists()


def test_run_decision_model_default_without_out_resolves_alias_and_omits_jev_cost(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_decision_model.py"),
            "--pack",
            "mini",
            "--provider",
            "mock",
            "--max-items",
            "2",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "est_jev_cost" not in proc.stdout

    saved_json = tmp_path / default_dm_output_path("mock", "cloudflare/clef-flash")
    saved_ckpt = default_checkpoint_path(saved_json)
    assert saved_json.exists()
    assert saved_ckpt.exists()
    assert verify_eval("mini", saved_json) == 0


# ---------------------------------------------------------------------------
# 4. Backward compatibility of _result_from_dict without action_bundles
# ---------------------------------------------------------------------------


def test_result_from_dict_backward_compat_without_action_bundles() -> None:
    pack = BenchmarkPack.load(REPO_ROOT / "artifacts" / "forkbench_mini_v0.7.json", verify=True)
    it = next(x for x in pack.items if x.group == "base")
    res = BenchmarkRunner(MockPersonaBackend("frontier_multihop"), runoff_samples=100, save_transcripts=False).run_item(it)
    assert len(res.action_bundles) == it.horizon_k

    # Legacy checkpoint dict omitting action_bundles must still deserialize cleanly
    legacy_dict = asdict(res)
    legacy_dict.pop("action_bundles")
    restored = BenchmarkRunner._result_from_dict(legacy_dict)
    assert restored.item_id == res.item_id
    assert restored.delta_v == res.delta_v
    assert restored.action_bundles == []


# ---------------------------------------------------------------------------
# 5. Parallel worker fault isolation, checkpoint preservation & resume
# ---------------------------------------------------------------------------


def test_parallel_run_pack_isolates_worker_exception_and_resumes(tmp_path: Path) -> None:
    pack = BenchmarkPack.load(REPO_ROOT / "artifacts" / "forkbench_mini_v0.7.json", verify=True)
    sub_pack = copy.copy(pack)
    base_items = [x for x in pack.items if x.group == "base"][:2]
    assert len(base_items) == 2
    sub_pack.items = base_items
    item1_id, item2_id = base_items[0].item_id, base_items[1].item_id

    ckpt_path = tmp_path / "parallel.ckpt.jsonl"
    backend = _FlakyParallelBackend()
    runner = _ItemAwareRunner(backend, fail_item_ids={item2_id}, runoff_samples=100, save_transcripts=False)

    report = runner.run_pack(sub_pack, max_workers=2, checkpoint_path=ckpt_path, verbose=False)

    # Item 1 succeeded and was preserved in both returned report and checkpoint file
    assert [r["item_id"] for r in report["items"]] == [item1_id]
    assert len(report["items"][0]["action_bundles"]) >= 1
    assert report["run_metadata"]["n_completed"] == 1
    assert report["run_metadata"]["n_failed"] == 1
    assert report["run_metadata"]["failed_item_ids"] == [item2_id]
    assert report["run_metadata"]["failed_items"][0]["error_type"] == "RuntimeError"
    assert "Simulated 502 error" in report["run_metadata"]["failed_items"][0]["error"]

    assert ckpt_path.exists()
    ckpt_lines = [json.loads(ln) for ln in ckpt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [ln["item_id"] for ln in ckpt_lines] == [item1_id]

    # Resuming from checkpoint skips item 1 and completes item 2
    resume_runner = _ItemAwareRunner(backend, fail_item_ids=set(), runoff_samples=100, save_transcripts=False)
    resumed_report = resume_runner.run_pack(sub_pack, max_workers=2, checkpoint_path=ckpt_path, verbose=False)
    assert resume_runner.executed_item_ids == [item2_id]
    assert [r["item_id"] for r in resumed_report["items"]] == [item1_id, item2_id]
    assert resumed_report["run_metadata"]["n_completed"] == 2
    assert resumed_report["run_metadata"]["n_failed"] == 0
    assert resumed_report["run_metadata"]["failed_item_ids"] == []


def test_library_run_pack_with_checkpoint_none_writes_no_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pack = BenchmarkPack.load(REPO_ROOT / "artifacts" / "forkbench_mini_v0.7.json", verify=True)
    sub_pack = copy.copy(pack)
    sub_pack.items = [x for x in pack.items if x.group == "base"][:1]

    monkeypatch.chdir(tmp_path)
    runner = BenchmarkRunner(MockPersonaBackend("frontier_multihop"), runoff_samples=100, save_transcripts=False)
    report = runner.run_pack(sub_pack, max_workers=1, checkpoint_path=None, verbose=False)
    assert len(report["items"]) == 1
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# 6. CLI exits non-zero on partial failure, preserves output + prints resume cmd
# ---------------------------------------------------------------------------


def test_cli_exits_nonzero_and_prints_resume_command_on_item_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pack = BenchmarkPack.load(REPO_ROOT / "artifacts" / "forkbench_mini_v0.7.json", verify=True)
    base_items = [x for x in pack.items if x.group == "base"][:2]
    item1_id, item2_id = base_items[0].item_id, base_items[1].item_id

    orig_run_item = BenchmarkRunner.run_item

    def _flaky_run_item(self: BenchmarkRunner, item: Any) -> Any:
        if item.item_id == item2_id:
            raise RuntimeError("HTTP 502 upstream timeout")
        return orig_run_item(self, item)

    monkeypatch.setattr(BenchmarkRunner, "run_item", _flaky_run_item)

    out_json = tmp_path / "partial_eval.json"
    with pytest.raises(SystemExit) as exc_info:
        cli_mod.main(
            [
                "--pack",
                "mini",
                "--provider",
                "mock",
                "--model",
                "frontier_multihop",
                "--max-items",
                "2",
                "--out",
                str(out_json),
            ]
        )
    assert exc_info.value.code == 1

    captured = capsys.readouterr()
    assert item2_id in captured.err
    assert "HTTP 502 upstream timeout" in captured.err
    assert "--checkpoint" in captured.err
    assert str(default_checkpoint_path(out_json)) in captured.err

    # Completed item 1 is persisted in both partial JSON and sibling checkpoint
    assert out_json.exists()
    assert default_checkpoint_path(out_json).exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert [r["item_id"] for r in data["items"]] == [item1_id]
    assert data["run_metadata"]["failed_item_ids"] == [item2_id]
