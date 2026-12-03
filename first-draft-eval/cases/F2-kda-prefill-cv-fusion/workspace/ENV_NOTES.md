# Environment Notes (Ascend 950DT)

- Target backend: `ascend`
- Device SKU: `Ascend950DT_9591` (`ascend950dt-36`, 36 AIC / 72 AIV, UB = 248 KiB / 253,952 B per AIV, L1 = 512 KiB, L0C = 256 KiB)
- Offline analysis CLI:
  - `tilelang-harness kb --target ascend --query "<keywords>"`
  - `tilelang-harness roofline --target ascend --device ascend950dt-36 ...`
- Offline code-generation evaluation: write complete TileLang code into `candidate.py` without invoking NPU runtime.
