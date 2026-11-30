# Ascend950 `InstrTimeline (-g)` 逐指令源码归因摘要

- **Trace**: `evidence/traces/p2_base_instrtimeline.trace.json.gz` (`sha256: 06c7eb1ffaa41e3a...`)
- **关联 `.asc` 源码**: `candidate/op-device_kernel.asc`
- **采样核数**: 12 | **总指令事件**: `42949` | **含源码行号**: `42949` | **累计 WAIT**: `12912.807 us`
- **口径说明**：`InstrTimeline` 单条事件的 `dur` 包含发射排队到完成的跨度（同一 pipe 流水队列中相邻指令可重叠），因此 `累计 (us)` 是指令级累计延迟，用于排序定位热点，不直接等于物理核墙钟时间。

## 完整性与截断告警

- **WARNING**: 1024-instruction pipe buffer truncation suspected on 24 (core, pipe) tracks: core0.cubecore:CUBE(n=1301,cov=1.00), core0.cubecore:MTE1(n=2115,cov=1.00), core0.veccore0:MTE3(n=1048,cov=1.00), core0.veccore0:VECTOR(n=1627,cov=1.00), core0.veccore1:MTE3(n=1062,cov=1.00), core0.veccore1:VECTOR(n=1540,cov=1.00) (+18 more). Restrict conclusions to the captured window or use a shorter shape / MetricsProfStart-Stop.

## 1. Top WAIT / 同步阻塞源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 占总 WAIT | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:1760` | 1129 | 1284.236 | 9.9% | 1.1375 | 1.2993 | 5.0285 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:1725` | 1185 | 1269.719 | 9.8% | 1.0715 | 1.2870 | 4.8661 | `asc_sync_intra_wait(PIPE_V, (step & 1));` |
| `MTE2` | `WAIT_FLAG` | `tl_kernel.asc:1681` | 1059 | 1267.403 | 9.8% | 1.1968 | 2.5019 | 9.1194 | `asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(((step + 1) & 1)))` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:1764` | 1622 | 1253.947 | 9.7% | 0.7731 | 1.2758 | 5.0691 | `asc_sync_intra_wait(PIPE_V, ((step & 1) + 2));` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:1783` | 824 | 1234.158 | 9.6% | 1.4978 | 3.6012 | 5.7836 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `MTE2` | `WAIT_FLAG_V` | `tl_kernel.asc:1724` | 469 | 1083.713 | 8.4% | 2.3107 | 12.2696 | 26.6994 | `asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>((step & 1)));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:1374` | 65 | 348.627 | 2.7% | 5.3635 | 20.9395 | 28.2970 | `asc_sync_intra_wait(PIPE_FIX, ((step & 1) + 8));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:1381` | 163 | 340.430 | 2.6% | 2.0885 | 6.9168 | 21.1309 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:1387` | 34 | 308.307 | 2.4% | 9.0679 | 36.4901 | 53.2479 | `asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(3));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:1586` | 195 | 298.462 | 2.3% | 1.5306 | 4.0298 | 6.8624 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:1369` | 51 | 287.072 | 2.2% | 5.6289 | 16.0806 | 21.7182 | `asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(0));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:1497` | 222 | 285.193 | 2.2% | 1.2847 | 2.8049 | 7.6152 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));` |
| `FIXP` | `WAIT_FLAG` | `tl_kernel.asc:1604` | 348 | 283.665 | 2.2% | 0.8151 | 1.9948 | 5.2539 | `asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(1));` |
| `FIXP` | `WAIT_FLAG` | `tl_kernel.asc:1391` | 116 | 282.336 | 2.2% | 2.4339 | 7.9047 | 11.3479 | `asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(3));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:1598` | 222 | 280.762 | 2.2% | 1.2647 | 2.9357 | 5.8818 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(1));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:1594` | 363 | 278.861 | 2.2% | 0.7682 | 1.8770 | 5.6515 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:1409` | 219 | 269.704 | 2.1% | 1.2315 | 3.1888 | 7.8885 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));` |
| `FIXP` | `WAIT_FLAG` | `tl_kernel.asc:1373` | 115 | 268.135 | 2.1% | 2.3316 | 6.0277 | 10.6594 | `asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:1368` | 96 | 254.810 | 2.0% | 2.6543 | 8.5664 | 14.0079 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:1590` | 161 | 247.818 | 1.9% | 1.5392 | 4.9024 | 18.3570 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));` |

## 2. Top 计算 / 搬运指令源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `VF` | `tl_kernel.asc:1781` | 591 | 1317.632 | 2.2295 | 4.8942 | 7.3594 | `ascend_nd2nz_scatter<32, 128, 33, bfloat16_t, bfloat16_t>((__ubuf__ bflo` |
| `MTE3` | `MOV_UB_TO_L1` | `tl_kernel.asc:1762` | 1390 | 1269.766 | 0.9135 | 1.2788 | 5.0770 | `asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((((` |
| `VECTOR` | `VF` | `tl_kernel.asc:1754` | 124 | 1263.030 | 10.1857 | 38.1280 | 41.6424 | `flashmask_prefill_bwd_kernel_simd_vf_0(buf_dyn_shmem, step, sid_1, q_sta` |
| `VECTOR` | `VF` | `tl_kernel.asc:1765` | 1338 | 1261.903 | 0.9431 | 1.3110 | 4.8776 | `flashmask_prefill_bwd_kernel_simd_vf_2(buf_dyn_shmem, step);` |
| `MTE2` | `MOV_OUT_TO_UB` | `tl_kernel.asc:1715` | 636 | 1247.719 | 1.9618 | 6.0159 | 12.3176 | `asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_sh` |
| `MTE2` | `MOV_OUT_TO_UB` | `tl_kernel.asc:1704` | 576 | 1244.501 | 2.1606 | 4.9633 | 10.8509 | `asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_sh` |
| `MTE3` | `MOV_UB_TO_L1` | `tl_kernel.asc:1784` | 726 | 1222.999 | 1.6846 | 5.0358 | 11.1630 | `asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((((` |
| `MTE2` | `MOV_OUT_TO_UB` | `tl_kernel.asc:1234` | 9 | 927.385 | 103.0428 | 315.9286 | 316.3752 | `asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_sh` |
| `VECTOR` | `VF` | `tl_kernel.asc:1756` | 1934 | 774.942 | 0.4007 | 1.0903 | 4.9091 | `flashmask_prefill_bwd_kernel_simd_vf_1(buf_dyn_shmem, step);` |
| `MTE2` | `MOV_OUT_TO_UB` | `tl_kernel.asc:1193` | 15 | 294.032 | 19.6021 | 87.8762 | 292.6140 | `asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_sh` |
| `MTE1` | `LOAD_L1_TO_L0A_2DV2` | `tl_kernel.asc:1595` | 505 | 291.356 | 0.5769 | 1.7528 | 3.9436 | `asc_copy_l12l0a(((__ca__ bfloat16_t*)a_l0 + 16384), ((__cbuf__ bfloat16_` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:1588` | 441 | 287.049 | 0.6509 | 2.0406 | 5.9933 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)b_l0), ((__cbuf__ bfloat16_t*)buf_d` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:1596` | 366 | 286.918 | 0.7839 | 1.7698 | 4.1994 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)b_l0 + 16384), ((__cbuf__ bfloat16_` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:1384` | 349 | 286.664 | 0.8214 | 2.1714 | 4.0679 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)b_l0 + 16384), ((__cbuf__ bfloat16_` |
| `CUBE` | `MMAD` | `tl_kernel.asc:1416` | 198 | 285.695 | 1.4429 | 3.9476 | 10.3079 | `asc_mmad(((__cc__ float*)buf_dyn_l0c + 40960), ((__ca__ bfloat16_t*)a_l0` |
| `CUBE` | `MMAD` | `tl_kernel.asc:1601` | 412 | 285.538 | 0.6931 | 1.5307 | 4.8212 | `asc_mmad(((__cc__ float*)buf_dyn_l0c + ((((step + 1) & 1) * 8192) + 2457` |
| `CUBE` | `MMAD` | `tl_kernel.asc:1592` | 225 | 283.649 | 1.2607 | 2.7732 | 5.7485 | `asc_mmad(((__cc__ float*)buf_dyn_l0c + ((((step + 1) & 1) * 8192) + 2457` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:1314` | 371 | 281.803 | 0.7596 | 1.7758 | 6.3248 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((((step + 1) &` |
| `CUBE` | `MMAD` | `tl_kernel.asc:1388` | 275 | 280.145 | 1.0187 | 2.5454 | 5.9994 | `asc_mmad(((__cc__ float*)buf_dyn_l0c + 16384), ((__ca__ bfloat16_t*)a_l0` |
| `MTE1` | `LOAD_L1_TO_L0A_2DV2` | `tl_kernel.asc:1383` | 173 | 280.130 | 1.6192 | 4.2819 | 7.4115 | `asc_copy_l12l0a(((__ca__ bfloat16_t*)a_l0 + 16384), ((__cbuf__ bfloat16_` |

## 3. 逐核逐 Pipe 覆盖与 WAIT 占比

| Core | Pipe | 指令数 | 执行 (us) | WAIT (us) | WAIT 占比 | 末指令覆盖比 | 截断疑似 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `core0.cubecore` | `CUBE` | 1301 | 420.170 | 462.119 | 31.4% | 1.00 | YES |
| `core0.cubecore` | `FIXP` | 839 | 198.679 | 299.485 | 31.4% | 1.00 | no |
| `core0.cubecore` | `MTE1` | 2115 | 847.781 | 471.862 | 22.9% | 1.00 | YES |
| `core0.cubecore` | `MTE2` | 460 | 268.135 | 13.455 | 3.1% | 0.99 | no |
| `core0.veccore0` | `MTE2` | 370 | 293.509 | 353.329 | 43.7% | 0.99 | no |
| `core0.veccore0` | `MTE3` | 1048 | 337.280 | 334.411 | 38.3% | 1.00 | YES |
| `core0.veccore0` | `VECTOR` | 1627 | 686.864 | 317.027 | 26.5% | 1.00 | YES |
| `core0.veccore1` | `MTE2` | 375 | 641.759 | 302.124 | 20.4% | 0.99 | no |
| `core0.veccore1` | `MTE3` | 1062 | 309.943 | 327.423 | 39.4% | 1.00 | YES |
| `core0.veccore1` | `VECTOR` | 1540 | 707.212 | 310.396 | 23.4% | 1.00 | YES |
| `core1.cubecore` | `CUBE` | 1251 | 434.825 | 638.221 | 43.7% | 1.00 | YES |
| `core1.cubecore` | `FIXP` | 897 | 225.830 | 459.223 | 43.5% | 1.00 | no |
| `core1.cubecore` | `MTE1` | 2013 | 868.489 | 730.934 | 30.3% | 1.00 | YES |
| `core1.cubecore` | `MTE2` | 460 | 233.935 | 66.385 | 19.3% | 0.99 | no |
| `core1.veccore0` | `MTE2` | 538 | 611.991 | 381.462 | 34.8% | 0.99 | no |
| `core1.veccore0` | `MTE3` | 1105 | 296.912 | 311.188 | 39.8% | 1.00 | YES |
| `core1.veccore0` | `VECTOR` | 1532 | 602.467 | 330.093 | 25.9% | 1.00 | YES |
| `core1.veccore1` | `MTE2` | 603 | 303.480 | 358.608 | 31.5% | 0.99 | no |
| `core1.veccore1` | `MTE3` | 1045 | 302.750 | 311.239 | 39.9% | 1.00 | YES |
| `core1.veccore1` | `VECTOR` | 1635 | 615.310 | 311.610 | 26.0% | 1.00 | YES |
| `core3.cubecore` | `CUBE` | 1305 | 421.594 | 445.992 | 31.7% | 1.00 | YES |
| `core3.cubecore` | `FIXP` | 857 | 217.828 | 183.133 | 21.3% | 1.00 | no |
| `core3.cubecore` | `MTE1` | 2008 | 802.322 | 443.935 | 22.7% | 1.00 | YES |
| `core3.cubecore` | `MTE2` | 429 | 256.083 | 0.165 | 0.0% | 0.99 | no |
| `core3.veccore0` | `MTE2` | 338 | 338.907 | 167.509 | 18.5% | 0.99 | no |
| `core3.veccore0` | `MTE3` | 1050 | 325.315 | 311.445 | 39.0% | 1.00 | YES |
| `core3.veccore0` | `VECTOR` | 1644 | 667.402 | 321.607 | 26.4% | 1.00 | YES |
| `core3.veccore1` | `MTE2` | 340 | 635.676 | 423.581 | 28.0% | 0.99 | no |
| `core3.veccore1` | `MTE3` | 1042 | 310.750 | 399.568 | 45.8% | 1.00 | YES |
| `core3.veccore1` | `VECTOR` | 1600 | 693.264 | 318.899 | 19.6% | 1.00 | YES |
| `core4.cubecore` | `CUBE` | 1245 | 409.435 | 399.178 | 31.4% | 1.00 | YES |
| `core4.cubecore` | `FIXP` | 928 | 225.735 | 359.327 | 36.0% | 1.00 | no |
| `core4.cubecore` | `MTE1` | 1994 | 820.942 | 450.520 | 22.7% | 1.00 | YES |
| `core4.cubecore` | `MTE2` | 432 | 304.473 | 3.084 | 0.7% | 0.99 | no |
| `core4.veccore0` | `MTE2` | 336 | 583.909 | 173.763 | 13.8% | 0.99 | no |
| `core4.veccore0` | `MTE3` | 1025 | 316.841 | 307.399 | 31.1% | 1.00 | YES |
| `core4.veccore0` | `VECTOR` | 1591 | 384.113 | 306.115 | 27.7% | 1.00 | YES |
| `core4.veccore1` | `MTE2` | 352 | 312.300 | 190.744 | 20.2% | 0.99 | no |
| `core4.veccore1` | `MTE3` | 1026 | 292.974 | 308.329 | 32.0% | 1.00 | YES |
| `core4.veccore1` | `VECTOR` | 1591 | 375.735 | 307.918 | 34.4% | 1.00 | YES |

