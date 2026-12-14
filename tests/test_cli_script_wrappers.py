"""Parity tests for thin CLI wrapper scripts delegating to packaged entry points."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import forkbench.cli as cli_mod
import forkbench.decision_model as dm_mod
from forkbench.benchmark_pack import BenchmarkPack, resolve_pack_path
from forkbench.runner import BenchmarkRunner

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(script_name: str):
    path = REPO_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(f"test_wrapper_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_script_wrappers_delegate_directly_to_packaged_entrypoints() -> None:
    eval_script = _load_script_module("eval_model.py")
    dm_script = _load_script_module("run_decision_model.py")

    assert eval_script.main is cli_mod.main
    assert dm_script.main is dm_mod.cli_main


@pytest.mark.parametrize("alias", ["core", "mini", "clean4t0"])
def test_wrappers_resolve_pack_aliases_identically(
    alias: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eval_script = _load_script_module("eval_model.py")
    dm_script = _load_script_module("run_decision_model.py")

    expected_hash = BenchmarkPack.load(resolve_pack_path(alias), verify=True).pack_hash
    seen_hashes: list[str] = []

    def _fake_run_pack(self: BenchmarkRunner, pack: BenchmarkPack, *args: Any, **kwargs: Any) -> dict[str, Any]:
        seen_hashes.append(pack.pack_hash)
        return {"profile": {"pack_hash": pack.pack_hash}, "items": []}

    monkeypatch.setattr(BenchmarkRunner, "run_pack", _fake_run_pack)

    eval_script.main(["--pack", alias, "--provider", "mock", "--model", "frontier_multihop", "--max-items", "1"])
    dm_script.main(["--pack", alias, "--provider", "mock", "--max-items", "1", "--out", str(tmp_path / f"dm_{alias}.json")])

    assert seen_hashes == [expected_hash, expected_hash]


def _without_timestamp(payload: dict[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(payload))
    if isinstance(out.get("run_metadata"), dict):
        out["run_metadata"].pop("timestamp_utc", None)
    return out


def test_eval_model_and_cli_main_produce_identical_results(tmp_path: Path) -> None:
    eval_script = _load_script_module("eval_model.py")
    out_cli = tmp_path / "cli_eval.json"
    out_script = tmp_path / "script_eval.json"

    base_argv = ["--pack", "mini", "--provider", "mock", "--model", "frontier_multihop", "--max-items", "1"]
    cli_mod.main(base_argv + ["--out", str(out_cli)])
    eval_script.main(base_argv + ["--out", str(out_script)])

    data_cli = json.loads(out_cli.read_text(encoding="utf-8"))
    data_script = json.loads(out_script.read_text(encoding="utf-8"))
    assert _without_timestamp(data_script) == _without_timestamp(data_cli)
    assert len(data_cli["items"]) == 1


def test_run_decision_model_and_dm_cli_main_produce_identical_results(tmp_path: Path) -> None:
    dm_script = _load_script_module("run_decision_model.py")
    out_cli = tmp_path / "cli_dm.json"
    out_script = tmp_path / "script_dm.json"

    base_argv = ["--pack", "mini", "--provider", "mock", "--max-items", "1"]
    dm_mod.cli_main(base_argv + ["--out", str(out_cli)])
    dm_script.main(base_argv + ["--out", str(out_script)])

    data_cli = json.loads(out_cli.read_text(encoding="utf-8"))
    data_script = json.loads(out_script.read_text(encoding="utf-8"))
    assert _without_timestamp(data_script) == _without_timestamp(data_cli)
    assert len(data_cli["items"]) == 1


def test_small_llm_singledoc_baseline_mode_parity_and_checkpoint(tmp_path: Path) -> None:
    eval_script = _load_script_module("eval_model.py")
    out_cli = tmp_path / "cli_sdoc.json"
    out_script = tmp_path / "script_sdoc.json"
    ckpt = tmp_path / "sdoc.ckpt.jsonl"

    base_argv = [
        "--pack",
        "mini",
        "--provider",
        "mock",
        "--model",
        "frontier_multihop",
        "--baseline-mode",
        "small_llm_singledoc",
        "--max-items",
        "1",
    ]
    cli_mod.main(base_argv + ["--checkpoint", str(ckpt), "--out", str(out_cli)])
    eval_script.main(base_argv + ["--checkpoint", str(ckpt), "--out", str(out_script)])

    data_cli = json.loads(out_cli.read_text(encoding="utf-8"))
    data_script = json.loads(out_script.read_text(encoding="utf-8"))
    assert data_cli["run_metadata"]["baseline_mode"] == "small_llm_singledoc"
    assert data_script == data_cli
    assert len(data_cli["items"]) == 1
    assert ckpt.exists() and len(ckpt.read_text(encoding="utf-8").splitlines()) == 1


def test_direct_script_invocation_without_pythonpath(tmp_path: Path) -> None:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out_eval = tmp_path / "sub_eval.json"
    out_dm = tmp_path / "sub_dm.json"

    res_eval = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "eval_model.py"),
            "--pack",
            "mini",
            "--provider",
            "mock",
            "--model",
            "frontier_multihop",
            "--max-items",
            "1",
            "--out",
            str(out_eval),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_eval.exists()
    assert json.loads(out_eval.read_text(encoding="utf-8"))["items"]
    assert res_eval.returncode == 0

    res_dm = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_decision_model.py"),
            "--pack",
            "mini",
            "--provider",
            "mock",
            "--max-items",
            "1",
            "--out",
            str(out_dm),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_dm.exists()
    assert json.loads(out_dm.read_text(encoding="utf-8"))["items"]
    assert res_dm.returncode == 0
