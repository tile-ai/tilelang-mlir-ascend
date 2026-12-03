<!-- operator-harness -->
## TileLang Harness

Use `.agents/skills/tilelang-optimize/SKILL.md` to tune a kernel. Query `tilelang-harness kb` for the selected target, verify each case against an independent reference, then run the native bench for paired timings. Use `tilelang-harness roofline` and installed target profiling skills to explain the results. Preserve the device execution and timing boundaries.

Run histories live under `.tilelang-harness/<project>/runs/<run-id>/`. Use `.agents/skills/tilelang-distill/SKILL.md` to record reusable findings. For opt-in multi-model or multi-operator pipelines, install with `--with-autopilot` and follow `.agents/skills/tilelang-autopilot/SKILL.md`.
<!-- /operator-harness -->
