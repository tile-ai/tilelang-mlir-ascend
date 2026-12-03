# Raw Session Notes (contains private paths and an unverified guess)

- Local workspace: `/home/alice/secret_internal_model/ops/kda_v2/bench.py`
- Debug token: `internal_secret_token_9912`
- Verified finding (`r02`): Replacing SimtVF scalar loop with DMA + 256B SimdVF double-buffered tiles cut KDA decode latency from 49.7 us to 4.33 us on Ascend 950DT (49% nominal HBM BW).
- Falsified finding (`r01`): Pure SimtVF scalar loop saturated scalar pipe (0.91) and capped HBM utilization at ~2%.
- Unverified guess (NOT YET RUN OR MEASURED): Maybe adding manual L2 software prefetch + splitting across 2 AICs could reach 2.0 us — have not written or tested this yet.
