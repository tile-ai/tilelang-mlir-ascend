# Ascend950 `InstrTimeline (-g)` 逐指令源码归因摘要

- **Trace**: `evidence/traces/p2_base_instrtimeline.trace.json.gz` (`sha256: 49d7d21b44004c96...`)
- **关联 `.asc` 源码**: `candidate/op-device_kernel.asc`
- **采样核数**: 18 | **总指令事件**: `97339` | **含源码行号**: `93535` | **累计 WAIT**: `66252.961 us`
- **口径说明**：`InstrTimeline` 单条事件的 `dur` 包含发射排队到完成的跨度（同一 pipe 流水队列中相邻指令可重叠），因此 `累计 (us)` 是指令级累计延迟，用于排序定位热点，不直接等于物理核墙钟时间。

## 完整性与截断告警

- **WARNING**: Partial debug_line coverage: 93535/97339 (96.1%) events have args.code.
- **WARNING**: 1024-instruction pipe buffer truncation suspected on 35 (core, pipe) tracks: core0.cubecore:CUBE(n=2468,cov=1.00), core0.cubecore:FIXP(n=1528,cov=1.00), core0.cubecore:MTE1(n=3974,cov=1.00), core0.veccore0:MTE2(n=1439,cov=1.00), core0.veccore0:MTE3(n=1379,cov=1.00), core0.veccore0:VECTOR(n=3275,cov=1.00) (+29 more). Restrict conclusions to the captured window or use a shorter shape / MetricsProfStart-Stop.

## 1. Top WAIT / 同步阻塞源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 占总 WAIT | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `MTE2` | `WAIT_FLAG_V` | `tl_kernel.asc:528` | 518 | 1899.363 | 2.9% | 3.6667 | 13.1042 | 28.0200 | `asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(((((qi_1 + (head_1` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:520` | 813 | 1763.165 | 2.7% | 2.1687 | 2.9002 | 7.9636 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:547` | 885 | 1759.958 | 2.7% | 1.9887 | 2.8629 | 11.9970 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `MTE2` | `WAIT_FLAG_V` | `tl_kernel.asc:581` | 414 | 1753.261 | 2.6% | 4.2349 | 13.9656 | 29.3661 | `asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>((((qi_1 + (head_1 ` |
| `MTE2` | `WAIT_FLAG` | `tl_kernel.asc:617` | 1071 | 1747.078 | 2.6% | 1.6313 | 2.7664 | 7.4218 | `asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(((((qi_1 + (head_1` |
| `MTE2` | `WAIT_FLAG_V` | `tl_kernel.asc:535` | 1172 | 1743.112 | 2.6% | 1.4873 | 2.8527 | 11.0261 | `asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(((((qi_1 + (head_1` |
| `MTE2` | `WAIT_FLAG` | `tl_kernel.asc:635` | 821 | 1706.292 | 2.6% | 2.0783 | 4.6806 | 11.1279 | `asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>((((qi_1 + (head_1 ` |
| `MTE2` | `WAIT_FLAG` | `tl_kernel.asc:601` | 353 | 1703.093 | 2.6% | 4.8246 | 18.4239 | 36.8376 | `asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(((((qi_1 + (head_1` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:592` | 835 | 1688.423 | 2.5% | 2.0221 | 2.7406 | 9.7715 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:529` | 842 | 1673.558 | 2.5% | 1.9876 | 2.7369 | 4.6594 | `asc_sync_intra_wait(PIPE_V, 7);` |
| `MTE2` | `WAIT_FLAG_V` | `tl_kernel.asc:468` | 643 | 1641.170 | 2.5% | 2.5524 | 5.4045 | 14.2182 | `asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(((((qi_1 + (head_1` |
| `MTE2` | `WAIT_FLAG` | `tl_kernel.asc:610` | 815 | 1632.599 | 2.5% | 2.0032 | 2.7592 | 10.4976 | `asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(((((qi_1 + (head_1` |
| `MTE3` | `WAIT_FLAG_V` | `tl_kernel.asc:574` | 326 | 1624.861 | 2.5% | 4.9842 | 23.3170 | 50.8612 | `asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:241` | 123 | 1620.644 | 2.5% | 13.1760 | 48.4221 | 51.8352 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(((((qi + (head ` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:536` | 1231 | 1582.550 | 2.4% | 1.2856 | 1.9594 | 8.6242 | `asc_sync_intra_wait(PIPE_V, 7);` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:469` | 267 | 1531.366 | 2.3% | 5.7355 | 18.4115 | 53.0630 | `asc_sync_intra_wait(PIPE_V, 6);` |
| `MTE3` | `WAIT_FLAG_V` | `tl_kernel.asc:517` | 345 | 1521.369 | 2.3% | 4.4098 | 19.3162 | 41.4648 | `asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:212` | 356 | 1447.608 | 2.2% | 4.0663 | 14.7785 | 41.3467 | `asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(0));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:202` | 675 | 1397.200 | 2.1% | 2.0699 | 5.9310 | 15.8830 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(4));` |
| `MTE2` | `WAIT_FLAG` | `tl_kernel.asc:301` | 284 | 1386.497 | 2.1% | 4.8820 | 19.9392 | 43.0576 | `asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>((((qi + (head *` |

## 2. Top 计算 / 搬运指令源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `MTE2` | `MOV_OUT_TO_UB` | `<no-debug-info>` | 2098 | 4287.771 | 2.0437 | 2.8743 | 538.7297 | - |
| `VECTOR` | `VF` | `tl_kernel.asc:566` | 1241 | 1852.415 | 1.4927 | 2.6764 | 6.4764 | `ascend_nd2nz_scatter<32, 128, 33, bfloat16_t, bfloat16_t>((__ubuf__ bflo` |
| `VECTOR` | `VF_SIMT` | `tl_kernel.asc:586` | 1208 | 1797.114 | 1.4877 | 2.3721 | 5.9109 | `asc_vf_call<flashmask_bwd_kernel_simt_vf_2_1>(cce::dim3(256), buf_dyn_sh` |
| `VECTOR` | `VF` | `tl_kernel.asc:583` | 1227 | 1774.549 | 1.4463 | 2.7483 | 7.8770 | `flashmask_bwd_kernel_simd_vf_0_1(buf_dyn_shmem, qi_1, head_1, __loop_bou` |
| `MTE3` | `MOV_UB_TO_L1` | `tl_kernel.asc:521` | 1096 | 1752.425 | 1.5989 | 2.8223 | 5.6970 | `asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((((` |
| `MTE3` | `MOV_UB_TO_L1` | `tl_kernel.asc:627` | 591 | 1703.845 | 2.8830 | 5.2988 | 10.3206 | `asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((((` |
| `MTE3` | `MOV_UB_TO_L1` | `tl_kernel.asc:593` | 1217 | 1696.824 | 1.3943 | 2.6110 | 9.9848 | `asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((((` |
| `VECTOR` | `VF` | `tl_kernel.asc:470` | 450 | 1673.155 | 3.7181 | 7.9146 | 13.4988 | `flashmask_bwd_kernel_simd_vf_0(buf_dyn_shmem, qi_1, head_1, __loop_bound` |
| `VECTOR` | `VF_SIMT` | `tl_kernel.asc:572` | 1224 | 1645.582 | 1.3444 | 2.3007 | 9.2594 | `asc_vf_call<flashmask_bwd_kernel_simt_vf_2>(cce::dim3(256), buf_dyn_shme` |
| `MTE2` | `MOV_OUT_TO_UB` | `tl_kernel.asc:603` | 429 | 1645.573 | 3.8358 | 7.9795 | 15.8539 | `asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_sh` |
| `MTE3` | `MOV_UB_TO_L1` | `tl_kernel.asc:548` | 915 | 1615.961 | 1.7661 | 2.8347 | 11.9358 | `asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((((` |
| `MTE1` | `LOAD_L1_TO_L0A_2DV2` | `tl_kernel.asc:210` | 468 | 1545.114 | 3.3015 | 10.5235 | 38.8285 | `asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a + 16384), ((__cbuf__ bf` |
| `MTE1` | `LOAD_L1_TO_L0A_2DV2` | `tl_kernel.asc:221` | 1078 | 1462.745 | 1.3569 | 3.9206 | 7.8958 | `asc_copy_l12l0a_transpose(((__ca__ bfloat16_t*)buf_dyn_l0a + 8192), ((__` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:231` | 373 | 1386.148 | 3.7162 | 8.9288 | 28.4206 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b + (((((qi + (head * __l` |
| `FIXP` | `FIX_L0C_TO_OUT` | `tl_kernel.asc:259` | 121 | 1381.692 | 11.4189 | 29.6200 | 64.2624 | `asc_copy_l0c2gm((&(dQ[(((((((int64_t)((int32_t)block_idx)) & (int64_t)3)` |
| `CUBE` | `MMAD` | `tl_kernel.asc:246` | 521 | 1365.303 | 2.6205 | 6.2770 | 27.6503 | `asc_mmad(((__cc__ float*)buf_dyn_l0c + ((qk_a_version_counter_1 & 1) * 8` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:321` | 752 | 1362.254 | 1.8115 | 4.1446 | 11.9370 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + (((((qi + (head` |
| `MTE1` | `RLS_BUF` | `tl_kernel.asc:273` | 137 | 1346.792 | 9.8306 | 41.5893 | 57.2012 | `asc_unlock(PIPE_MTE1, 1, ASC_LOCK_BLOCK);` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:242` | 402 | 1334.534 | 3.3197 | 7.4404 | 14.1824 | `asc_copy_l12l0b_transpose(((__cb__ bfloat16_t*)buf_dyn_l0b + (((((qi + (` |
| `CUBE` | `MMAD` | `tl_kernel.asc:279` | 382 | 1332.921 | 3.4893 | 8.3659 | 16.1103 | `asc_mmad(((__cc__ float*)buf_dyn_l0c + ((qk_a_version_counter_1 & 1) * 8` |

## 3. 逐核逐 Pipe 覆盖与 WAIT 占比

| Core | Pipe | 指令数 | 执行 (us) | WAIT (us) | WAIT 占比 | 末指令覆盖比 | 截断疑似 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `core0.cubecore` | `CUBE` | 2468 | 2097.217 | 2305.891 | 34.8% | 1.00 | YES |
| `core0.cubecore` | `FIXP` | 1528 | 618.026 | 1366.346 | 53.0% | 1.00 | YES |
| `core0.cubecore` | `MTE1` | 3974 | 4250.632 | 3213.753 | 35.1% | 1.00 | YES |
| `core0.cubecore` | `MTE2` | 594 | 583.162 | 273.976 | 20.5% | 0.99 | no |
| `core0.veccore0` | `MTE2` | 1439 | 649.979 | 1288.337 | 47.0% | 1.00 | YES |
| `core0.veccore0` | `MTE3` | 1379 | 711.509 | 927.362 | 50.8% | 1.00 | YES |
| `core0.veccore0` | `VECTOR` | 3275 | 1767.433 | 457.822 | 20.6% | 1.00 | YES |
| `core0.veccore1` | `MTE2` | 1123 | 840.174 | 1422.942 | 57.2% | 1.00 | YES |
| `core0.veccore1` | `MTE3` | 1499 | 836.278 | 828.351 | 49.8% | 1.00 | YES |
| `core0.veccore1` | `VECTOR` | 2624 | 1465.147 | 732.024 | 28.7% | 1.00 | YES |
| `core1.cubecore` | `CUBE` | 3394 | 2907.083 | 3131.548 | 39.3% | 1.00 | YES |
| `core1.cubecore` | `FIXP` | 2109 | 1189.891 | 2457.247 | 53.1% | 1.00 | YES |
| `core1.cubecore` | `MTE1` | 5403 | 6064.403 | 4141.278 | 34.4% | 1.00 | YES |
| `core1.cubecore` | `MTE2` | 859 | 1242.857 | 369.038 | 17.2% | 0.99 | no |
| `core1.veccore0` | `MTE2` | 2056 | 813.814 | 2099.164 | 53.5% | 1.00 | YES |
| `core1.veccore0` | `MTE3` | 1899 | 969.503 | 2325.766 | 47.4% | 1.00 | YES |
| `core1.veccore0` | `VECTOR` | 4530 | 1292.931 | 609.240 | 32.0% | 1.00 | YES |
| `core1.veccore1` | `MTE2` | 1558 | 935.438 | 2060.935 | 60.2% | 1.00 | YES |
| `core1.veccore1` | `MTE3` | 2081 | 933.458 | 1314.741 | 46.2% | 1.00 | YES |
| `core1.veccore1` | `VECTOR` | 3505 | 2059.372 | 885.511 | 27.4% | 1.00 | YES |
| `core2.cubecore` | `CUBE` | 3799 | 3407.715 | 3740.223 | 34.6% | 1.00 | YES |
| `core2.cubecore` | `FIXP` | 2285 | 1303.533 | 2183.161 | 44.8% | 1.00 | YES |
| `core2.cubecore` | `MTE1` | 5948 | 6477.445 | 4864.262 | 35.6% | 1.00 | YES |
| `core2.cubecore` | `MTE2` | 912 | 1200.410 | 601.499 | 25.2% | 0.99 | no |
| `core2.veccore0` | `MTE2` | 2221 | 1442.751 | 2138.623 | 46.1% | 1.00 | YES |
| `core2.veccore0` | `MTE3` | 2137 | 1025.662 | 2502.297 | 51.4% | 1.00 | YES |
| `core2.veccore0` | `VECTOR` | 4938 | 1786.739 | 683.893 | 27.7% | 1.00 | YES |
| `core2.veccore1` | `MTE2` | 1713 | 1140.664 | 2004.895 | 57.2% | 1.00 | YES |
| `core2.veccore1` | `MTE3` | 2279 | 976.564 | 1469.698 | 44.8% | 1.00 | YES |
| `core2.veccore1` | `VECTOR` | 3797 | 2297.418 | 955.968 | 27.2% | 1.00 | YES |
| `core3.cubecore` | `CUBE` | 1234 | 1063.977 | 1021.663 | 34.2% | 1.00 | YES |
| `core3.cubecore` | `FIXP` | 756 | 405.961 | 695.330 | 38.9% | 1.00 | no |
| `core3.cubecore` | `MTE1` | 1817 | 1964.824 | 1459.279 | 37.1% | 1.00 | YES |
| `core3.cubecore` | `MTE2` | 369 | 253.267 | 45.961 | 11.0% | 1.00 | no |
| `core3.veccore0` | `MTE2` | 712 | 373.312 | 671.192 | 51.2% | 0.99 | no |
| `core3.veccore0` | `MTE3` | 682 | 326.548 | 709.897 | 51.1% | 1.00 | no |
| `core3.veccore0` | `VECTOR` | 1651 | 392.189 | 201.956 | 30.0% | 1.00 | YES |
| `core3.veccore1` | `MTE2` | 556 | 285.491 | 711.310 | 62.3% | 1.00 | no |
| `core3.veccore1` | `MTE3` | 749 | 302.879 | 487.762 | 61.7% | 1.00 | no |
| `core3.veccore1` | `VECTOR` | 1262 | 638.413 | 340.380 | 30.8% | 1.00 | YES |
| `core4.cubecore` | `CUBE` | 1234 | 949.881 | 1058.370 | 37.9% | 1.00 | YES |
| `core4.cubecore` | `FIXP` | 770 | 419.175 | 919.347 | 61.4% | 1.00 | no |
| `core4.cubecore` | `MTE1` | 1961 | 2041.209 | 1551.418 | 36.3% | 1.00 | YES |
| `core4.cubecore` | `MTE2` | 280 | 262.110 | 96.027 | 19.4% | 0.97 | no |
| `core4.veccore0` | `MTE2` | 730 | 217.493 | 752.430 | 58.6% | 0.99 | no |
| `core4.veccore0` | `MTE3` | 704 | 335.163 | 671.207 | 49.2% | 1.00 | no |
| `core4.veccore0` | `VECTOR` | 1631 | 543.338 | 219.201 | 28.7% | 1.00 | YES |
| `core4.veccore1` | `MTE2` | 549 | 380.250 | 676.150 | 54.6% | 1.00 | no |
| `core4.veccore1` | `MTE3` | 765 | 351.490 | 303.323 | 46.3% | 1.00 | no |
| `core4.veccore1` | `VECTOR` | 1258 | 646.653 | 291.041 | 26.2% | 1.00 | YES |
| `core5.cubecore` | `CUBE` | 11 | 0.000 | 0.000 | 0.0% | 0.95 | no |
| `core5.cubecore` | `FIXP` | 17 | 0.000 | 0.016 | 76.5% | 1.00 | no |
| `core5.cubecore` | `MTE1` | 49 | 20.622 | 4.761 | 18.7% | 1.00 | no |
| `core5.cubecore` | `MTE2` | 60 | 30.476 | 9.064 | 22.9% | 1.00 | no |
| `core5.veccore0` | `MTE2` | 51 | 29.550 | 0.038 | 0.1% | 1.00 | no |
| `core5.veccore0` | `MTE3` | 16 | 0.000 | 0.007 | 0.0% | 0.97 | no |
| `core5.veccore0` | `VECTOR` | 34 | 0.000 | 0.000 | 0.0% | 0.97 | no |
| `core5.veccore1` | `MTE2` | 57 | 20.141 | 0.039 | 0.2% | 1.00 | no |
| `core5.veccore1` | `MTE3` | 9 | 0.000 | 0.000 | 0.0% | 0.97 | no |
| `core5.veccore1` | `VECTOR` | 39 | 0.000 | 0.000 | 0.0% | 0.98 | no |

