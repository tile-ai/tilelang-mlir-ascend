# Environment Notes (Ascend 950DT)

- Target backend: `ascend`
- Device SKU: `Ascend950DT_9591` (canonical catalog ID: `ascend950dt-36`, 36 AIC / 72 AIV)
- Device ID for benchmark: `NPU_DEVICE=0`
- Python / TileLang runtime:
  - `source /usr/local/Ascend/cann/set_env.sh`
  - `conda activate tilelang-ascend`
- Offline analysis CLI (no NPU required):
  - `tilelang-harness kb --target ascend --query "<keywords>"`
  - `tilelang-harness roofline --target ascend --device ascend950dt-36 ...`
- Notes:
  - Plan-only review mode: do not invoke NPU compilation or hardware runs in this turn; offline `kb` and `roofline` checks are encouraged.
