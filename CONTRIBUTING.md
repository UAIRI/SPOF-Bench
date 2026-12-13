# Contributing to SPOF-Bench

We welcome leaderboard submissions, bug reports, adapter improvements, and documentation updates.

## Submitting a Model to the Leaderboard

1. Run the frozen `artifacts/forkbench_core_v0.7.json` pack (`--groups base`, 64 games) with `--save-transcripts` enabled.
2. Verify deterministic offline replay parity locally:
   ```bash
   PYTHONPATH=src python scripts/verify_replay.py \
     --pack artifacts/forkbench_core_v0.7.json \
     --eval path/to/your_eval.json \
     --tol 1e-4
   ```
   Submissions must report `max |ΔV_live - ΔV_replay| == 0.0000`.
3. Open a Pull Request following `.github/PULL_REQUEST_TEMPLATE.md` with:
   - Exact model identifier, provider, and decoding parameters (`temperature`, `reasoning_effort` / thinking config, `max_tokens`, `max_tool_rounds`).
   - Output of `verify_replay.py`.
   - Link to your reproducible transcript archive (or small summary JSON) so maintainers can verify scores offline.
   - Do **not** commit multi-megabyte raw `.ckpt.jsonl` or full transcript JSON blobs directly into the repository root unless requested; host full transcripts as a release attachment or external archive link.

## Held-Out Private-Split Verification

To request evaluation on our contamination-free held-out split (disjoint fictional vendor lexicons and undisclosed seeds), open an issue using the **Held-Out Evaluation Request** template.

## Development & Tests

```bash
pip install -e ".[inspect,dev]"
pytest -q
```

All PRs modifying simulator, harness, scoring, or adapter code must keep the full `pytest` suite passing and preserve `0.0000` replay parity on frozen v0.7.0 packs.
