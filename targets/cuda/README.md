# CUDA target

This directory reserves the `cuda` name for a future CUDA backend.
The target is an unimplemented placeholder. Discovery lists its manifest.
Loading it raises a placeholder error.

No runtime adapter, profiler parser, or hardware peak table is bundled yet.

## Future contribution

- Add `adapter.py` with a plugin factory, measurement backend and verifier.
- Add trace collection and a tested parser before advertising profiling.
- Add `hardware.json` with sourced device peaks and bandwidths for roofline analysis.
- Add `knowledge/` for target-specific reference material.

## Activation

Use the scaffold in `targets/_template/` and exercise each implemented
capability in the target conformance suite. Set the adapter and resource
paths in `target.json` when their files exist. Activate the target once the
runtime adapter works, and advertise only the capabilities covered by tests.
