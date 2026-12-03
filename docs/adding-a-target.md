# Adding a Hardware Target (1-PR Guide)

TileLang Harness discovers hardware backends purely from `targets/<slug>/target.json` without touching `python/tilelang_harness/`. You can contribute a new target (such as `cuda` or `rocm`, or a custom accelerator) in a single self-contained pull request.

See also: [Architecture](architecture.md) · [Custom KB](custom-kb.md) · [Roadmap](ROADMAP.md)

## 1. Scaffold from `targets/_template/`

Copy `targets/_template/` to `targets/<slug>/` (or fill in an existing placeholder slot such as `targets/cuda/` or `targets/rocm/`):

```bash
cp -r targets/_template targets/<slug>
```

> Directories starting with `_` (like `_template`) are ignored by target discovery.

## 2. Configure `targets/<slug>/target.json`

Use schema `tilelang-harness/target@1` (unknown or duplicate keys are rejected):

```json
{
  "schema": "tilelang-harness/target@1",
  "name": "<slug>",
  "display_name": "Readable Target Name",
  "status": "active",
  "adapter": "adapter.py:create_plugin",
  "capabilities": ["runtime", "roofline", "knowledge"],
  "hardware_catalog": "hardware",
  "knowledge_dir": "knowledge",
  "description": "Concise one-line description of this backend"
}
```

- List only the capabilities your adapter actually implements (subset of `runtime`, `roofline`, `knowledge`).
- Keep `"status": "placeholder"` and `"adapter": null` while a target is still a stub—never claim `"active"` with unverified hardware peak numbers or stub runtime hooks.

## 3. Implement the SPI in `targets/<slug>/adapter.py`

Implement `create_plugin(manifest: TargetManifest)` returning a `TargetPlugin` matching `python/tilelang_harness/spi/protocols.py`:

| Plugin field | SPI | Operations |
| --- | --- | --- |
| `runtime` | `DeviceRuntimeHooks` | Environment, synchronization, cache flush, clock readout, one callable timed in ms, separate capture, fallback evidence |
| `hardware` | `HardwareCatalog` | Device lookup and roofline calculation |

Set unsupported roles to `None`. Keep SDK imports inside runtime methods. A third-party distribution can expose a named `tilelang_harness.targets` entry point and include `<slug>/target.json` as package data for discovery.

**Important portability rules:**
- **Do NOT import vendor SDKs at module import time** (e.g., lazy-import `torch`, `cuda`, `triton`, `torch_npu` inside methods). `spi.load_target("<slug>")` and `check_environment()` must work cleanly on CPU-only CI machines.
- Resolve bundled files (such as `hardware/peaks.json`) relative to `manifest.root`.
- Never add vendor names or SDK imports anywhere under `python/tilelang_harness/`.

## 4. Optional Hardware Tables, Knowledge, Skills & Examples

- **`targets/<slug>/hardware/`**: Verified device specs and peak throughput/bandwidth tables (cite official specs or measured ceilings—never guess).
- **`targets/<slug>/knowledge/`**: Target-specific pattern cards (`patterns/*.md`) and falsified directions (`patterns/falsified/*.md`) following `knowledge/templates/`. `tilelang-harness kb --target <slug>` automatically merges `knowledge/` with your target's `knowledge_dir`.
- **`targets/<slug>/skills/`**: Optional hardware-specific agent skills automatically installed when users run `npx github:tile-ai/tilelang-harness init --target <slug>`.
- **`targets/<slug>/examples/`**: Optional target-specific kernel examples and reference benchmarks.

## 5. Add Conformance Tests & Verify

1. Add a focused test file `tests/targets/test_<slug>_target.py` exercising `load_target("<slug>")` and every advertised capability (with CPU-safe mocks where hardware is absent).
2. Extend `tests/targets/test_target_conformance.py` so discovery checks include `<slug>` as an active target.
3. Run the full verification suite from the repository root:

```bash
python3 -m pytest -q tests/targets/test_target_conformance.py
npm test && python3 -m pytest -q
```
