---
name: tilelang-autopilot
description: Coordinate opt-in bulk TileLang optimization across models and operators using project records, a search ledger, and target-specific measurements.
---

# TileLang Autopilot

Enable Autopilot with `--with-autopilot` when coordinating a batch. Give each model/operator workstream a project slug and a coordinator ID. Run the commands from the workspace root with the installed optimize skill’s `runtime/python` on `PYTHONPATH`.

```sh
project=model-a-attention
owner=batch-coordinator
python -m tilelang_harness.autopilot project --workspace . --project "$project" --owner "$owner" create --title "Model A attention"
python -m tilelang_harness.autopilot search --workspace . --project "$project" --owner "$owner" init \
  --operator attention --task-contract "Match the independent reference on all cases" \
  --hypothesis "Reducing memory traffic lowers latency" --scope "Prefill cases"
```

The project and search ledger live under `.tilelang-harness/<project>/`. Resume with `project --workspace . list` and `search --workspace . --project "$project" show`. For each candidate, set `TILELANG_HARNESS_PROJECT` and `TILELANG_HARNESS_RUN` so the measurements share a run history.

1. Query `tilelang-harness kb` and run the native bench exam against the independent reference.
2. Use paired case measurements, `tilelang-harness roofline`, and target profiling skills on saved artifacts to test the hypothesis.
3. Record decisions and evidence with the same workspace, project and owner. Use a stable `event_id` in each operation JSON so retries are idempotent.
4. For concurrent workers, apply a `queue-enable` operation with the workspace-relative authority file and approved `max_parallel`. Apply `enqueue` records with dependencies, then inspect `search --workspace . --project "$project" ready` before admitting work. Give each writable candidate its own registered worktree.

```sh
record=".tilelang-harness/$project/try-tiling.json"
cat > "$record" <<'JSON'
{"op":"add-node","event_id":"try-tiling","id":"N1","parent":"N0","hypothesis":"Reuse input tiles across outputs","scope":"Prefill cases"}
JSON
python -m tilelang_harness.autopilot search --workspace . --project "$project" --owner "$owner" apply "$record"
python -m tilelang_harness.autopilot search --workspace . --project "$project" check
python -m tilelang_harness.autopilot search --workspace . --project "$project" reconcile
```
