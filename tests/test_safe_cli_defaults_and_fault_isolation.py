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
    """Thread-safe test backend that submits valid actions for every period."""

    def __init__(self) -> None:
        self.model_name = "test/flaky-parallel"

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        user_msg = next((m["content"] for m in messages if m.get("role") == "user"), "{}")
        ov = json.loads(user_msg)
        cands = ov.get("candidates") or []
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
# 1. Default spof-bench run writes output + pack/config-scoped sibling checkpoint,
#    leaves action_bundles=None so default spof-bench-verify audits transcripts
# ---------------------------------------------------------------------------


def test_spof_bench_default_invocation_writes_output_checkpoint_and_audits_transcripts(tmp_path: Path) -> None:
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

    pack = BenchmarkPack.load(REPO_ROOT / "artifacts" / "forkbench_mini_v0.7.json", verify=True)
    saved_json = tmp_path / default_eval_output_path("mock", "frontier_multihop")
    saved_ckpt = default_checkpoint_path(
        saved_json,
        pack_hash=pack.pack_hash,
        model=MockPersonaBackend("frontier_multihop").model_name,
        save_transcripts=True,
        max_tool_rounds=12,
    )
    assert saved_json.exists(), f"Expected default output at {saved_json}"
    assert saved_ckpt.exists(), f"Expected pack/config-scoped sibling checkpoint at {saved_ckpt}"

    payload = json.loads(saved_json.read_text(encoding="utf-8"))
    assert len(payload["items"]) == 2
    for rec in payload["items"]:
        assert len(rec["transcripts"]) >= 1
        assert rec["action_bundles"] is None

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

    # Clearing transcripts on a default run MUST fail default spof-bench-verify (never bypassed by action_bundles)
    tampered = copy.deepcopy(payload)
    tampered["items"][0]["transcripts"] = []
    tampered_path = tmp_path / "tampered_empty_transcripts.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    assert verify_eval("mini", tampered_path) == 1


# ---------------------------------------------------------------------------
# 2. Pack- & config-scoped default sibling checkpoints never collide across
#    packs or incompatible runner configs (respecting PR #48 strict resume guards)
# ---------------------------------------------------------------------------


def test_auto_checkpoint_paths_do_not_collide_across_packs_or_runner_configs(tmp_path: Path) -> None:
    out_shared = tmp_path / "shared_eval.json"

    # Run 1: mini pack, save_transcripts=True, max_tool_rounds=12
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
            "--out",
            str(out_shared),
        ]
    )

    # Run 2: different pack (clean4t0) reusing same --out must NOT trip pack_hash mismatch
    cli_mod.main(
        [
            "--pack",
            "clean4t0",
            "--groups",
            "all",
            "--provider",
            "mock",
            "--model",
            "frontier_multihop",
            "--max-items",
            "1",
            "--out",
            str(out_shared),
        ]
    )

    # Run 3: mini pack with --no-save-transcripts reusing same --out must NOT trip save_transcripts mismatch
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
            "--no-save-transcripts",
            "--out",
            str(out_shared),
        ]
    )

    # Run 4: mini pack with --max-tool-rounds 8 reusing same --out must NOT trip max_tool_rounds mismatch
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
            "--max-tool-rounds",
            "8",
            "--out",
            str(out_shared),
        ]
    )

    ckpt_files = sorted(tmp_path.glob("shared_eval.json.*.ckpt.jsonl"))
    assert len(ckpt_files) == 4, f"Expected 4 distinct scoped checkpoint files, got {ckpt_files}"


# ---------------------------------------------------------------------------
# 3. All four native entry points with --no-save-transcripts still record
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
# 4. --no-checkpoint opt-out & scripts/run_decision_model.py defaults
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
    assert list(tmp_path.glob("llm_ephemeral.json*.ckpt.jsonl")) == []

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
    assert list(tmp_path.glob("dm_ephemeral.json*.ckpt.jsonl")) == []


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
    assert saved_json.exists()
    ckpts = list(saved_json.parent.glob(f"{saved_json.name}*.ckpt.jsonl"))
    assert len(ckpts) == 1
    assert verify_eval("mini", saved_json) == 0


# ---------------------------------------------------------------------------
# 5. Backward compatibility of _result_from_dict without action_bundles
# ---------------------------------------------------------------------------


def test_result_from_dict_backward_compat_without_action_bundles() -> None:
    pack = BenchmarkPack.load(REPO_ROOT / "artifacts" / "forkbench_mini_v0.7.json", verify=True)
    it = next(x for x in pack.items if x.group == "base")
    res = BenchmarkRunner(MockPersonaBackend("frontier_multihop"), runoff_samples=100, save_transcripts=False).run_item(it)
    assert res.action_bundles is not None
    assert len(res.action_bundles) == it.horizon_k

    # Legacy checkpoint dict omitting action_bundles must still deserialize cleanly
    legacy_dict = asdict(res)
    legacy_dict.pop("action_bundles")
    restored = BenchmarkRunner._result_from_dict(legacy_dict)
    assert restored.item_id == res.item_id
    assert restored.delta_v == res.delta_v
    assert restored.action_bundles is None


# ---------------------------------------------------------------------------
# 6. Fail-fast default vs opt-in continue_on_error fault isolation & resume
# ---------------------------------------------------------------------------


def test_run_pack_defaults_to_fail_fast_and_opt_in_continue_on_error_resumes(tmp_path: Path) -> None:
    pack = BenchmarkPack.load(REPO_ROOT / "artifacts" / "forkbench_mini_v0.7.json", verify=True)
    sub_pack = copy.copy(pack)
    base_items = [x for x in pack.items if x.group == "base"][:2]
    assert len(base_items) == 2
    sub_pack.items = base_items
    item1_id, item2_id = base_items[0].item_id, base_items[1].item_id

    backend = _FlakyParallelBackend()

    # Default continue_on_error=False MUST fail fast (preserving PR #48 pool cancellation)
    ff_runner = _ItemAwareRunner(backend, fail_item_ids={item2_id}, runoff_samples=100, save_transcripts=False)
    with pytest.raises(RuntimeError, match="Simulated 502 error"):
        ff_runner.run_pack(sub_pack, max_workers=2, checkpoint_path=None, verbose=False)

    # Opt-in continue_on_error=True isolates worker exception, preserves checkpoint, and resumes cleanly
    ckpt_path = tmp_path / "parallel.ckpt.jsonl"
    runner = _ItemAwareRunner(backend, fail_item_ids={item2_id}, runoff_samples=100, save_transcripts=False)

    report = runner.run_pack(
        sub_pack,
        max_workers=2,
        checkpoint_path=ckpt_path,
        verbose=False,
        continue_on_error=True,
    )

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
# 7. CLI fail-fast default prints resume hint; --continue-on-error saves partial
#    results and prints failure summary + resume command
# ---------------------------------------------------------------------------


def test_cli_fail_fast_default_and_continue_on_error_print_resume_command(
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

    # 1. Default fail-fast raises RuntimeError, preserves completed item in sibling checkpoint, and prints resume command
    out_ff = tmp_path / "fail_fast_eval.json"
    with pytest.raises(RuntimeError, match="HTTP 502 upstream timeout"):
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
                str(out_ff),
            ]
        )
    ff_err = capsys.readouterr().err
    expected_ff_ckpt = default_checkpoint_path(
        out_ff,
        pack_hash=pack.pack_hash,
        model=MockPersonaBackend("frontier_multihop").model_name,
        save_transcripts=True,
        max_tool_rounds=12,
    )
    assert "--checkpoint" in ff_err
    assert str(expected_ff_ckpt) in ff_err
    assert expected_ff_ckpt.exists()
    ff_ckpt_lines = [json.loads(ln) for ln in expected_ff_ckpt.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [ln["item_id"] for ln in ff_ckpt_lines] == [item1_id]

    # 2. --continue-on-error isolates failure, writes partial report + failed_items, and prints resume command
    out_coe = tmp_path / "partial_eval.json"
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
            "--continue-on-error",
            "--out",
            str(out_coe),
        ]
    )
    coe_err = capsys.readouterr().err
    expected_coe_ckpt = default_checkpoint_path(
        out_coe,
        pack_hash=pack.pack_hash,
        model=MockPersonaBackend("frontier_multihop").model_name,
        save_transcripts=True,
        max_tool_rounds=12,
    )
    assert item2_id in coe_err
    assert "HTTP 502 upstream timeout" in coe_err
    assert "--checkpoint" in coe_err
    assert str(expected_coe_ckpt) in coe_err
    assert out_coe.exists()
    assert expected_coe_ckpt.exists()
    data = json.loads(out_coe.read_text(encoding="utf-8"))
    assert [r["item_id"] for r in data["items"]] == [item1_id]
    assert data["run_metadata"]["failed_item_ids"] == [item2_id]
    assert len(data["failed_items"]) == 1
