# Ascend950 `InstrTimeline (-g)` 逐指令源码归因摘要

- **Trace**: `evidence/traces/p2_base_instrtimeline.trace.json.gz` (`sha256: 5ce9c9c5662e17bb...`)
- **关联 `.asc` 源码**: `candidate/op-device_kernel.asc`
- **采样核数**: 12 | **总指令事件**: `71149` | **含源码行号**: `71149` | **累计 WAIT**: `45326.149 us`
- **口径说明**：`InstrTimeline` 单条事件的 `dur` 包含发射排队到完成的跨度（同一 pipe 流水队列中相邻指令可重叠），因此 `累计 (us)` 是指令级累计延迟，用于排序定位热点，不直接等于物理核墙钟时间。

## 完整性与截断告警

- **WARNING**: 1024-instruction pipe buffer truncation suspected on 32 (core, pipe) tracks: core0.cubecore:CUBE(n=2237,cov=1.00), core0.cubecore:FIXP(n=1298,cov=1.00), core0.cubecore:MTE1(n=3501,cov=1.00), core0.cubecore:MTE2(n=1028,cov=0.99), core0.veccore0:MTE3(n=1428,cov=1.00), core0.veccore0:VECTOR(n=2476,cov=1.00) (+26 more). Restrict conclusions to the captured window or use a shorter shape / MetricsProfStart-Stop.

## 1. Top WAIT / 同步阻塞源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 占总 WAIT | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `MTE3` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:490` | 129 | 3734.747 | 8.2% | 28.9515 | 73.0777 | 238.5830 | `asc_sync_intra_wait(PIPE_MTE3, (slot_3 + 10));` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:455` | 1178 | 2296.010 | 5.1% | 1.9491 | 2.6296 | 6.8582 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:427` | 1936 | 2294.378 | 5.1% | 1.1851 | 2.0652 | 6.5103 | `asc_sync_intra_wait(PIPE_V, (step & 1));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:459` | 1588 | 2278.235 | 5.0% | 1.4347 | 2.6794 | 6.9533 | `asc_sync_intra_wait(PIPE_V, ((step & 1) + 2));` |
| `MTE2` | `WAIT_FLAG` | `tl_kernel.asc:471` | 460 | 2271.825 | 5.0% | 4.9387 | 10.9757 | 19.3018 | `asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:464` | 1452 | 2246.658 | 5.0% | 1.5473 | 2.6270 | 6.7933 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `MTE2` | `WAIT_FLAG_V` | `tl_kernel.asc:426` | 1733 | 2149.148 | 4.7% | 1.2401 | 4.1539 | 7.6303 | `asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));` |
| `MTE3` | `WAIT_FLAG_V` | `tl_kernel.asc:469` | 551 | 1684.225 | 3.7% | 3.0567 | 12.5821 | 67.6133 | `asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:482` | 24 | 1063.663 | 2.4% | 44.3193 | 326.2051 | 370.2933 | `asc_sync_intra_wait(PIPE_FIX, (slot_2 + 8));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:311` | 802 | 973.459 | 2.1% | 1.2138 | 3.2373 | 8.5442 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:223` | 5 | 907.724 | 2.0% | 181.5448 | 345.3627 | 384.8376 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));` |
| `MTE1` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:364` | 435 | 893.332 | 2.0% | 2.0536 | 7.1404 | 14.4952 | `asc_sync_intra_wait(PIPE_MTE1, (((step + 1) & 1) + 22));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:478` | 20 | 881.021 | 1.9% | 44.0511 | 102.7975 | 115.0715 | `asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(1));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:384` | 283 | 867.808 | 1.9% | 3.0665 | 10.2499 | 27.9576 | `asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(1));` |
| `MTE2` | `WAIT_FLAG` | `tl_kernel.asc:290` | 263 | 856.145 | 1.9% | 3.2553 | 7.8545 | 19.1212 | `asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>((step & 1)));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:328` | 437 | 853.620 | 1.9% | 1.9534 | 3.8543 | 8.3915 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:362` | 427 | 851.988 | 1.9% | 1.9953 | 3.9590 | 6.6673 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:387` | 450 | 850.950 | 1.9% | 1.8910 | 4.2689 | 10.0412 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:379` | 638 | 846.316 | 1.9% | 1.3265 | 2.5010 | 6.6976 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:368` | 542 | 838.913 | 1.9% | 1.5478 | 3.2278 | 6.6673 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));` |

## 2. Top 计算 / 搬运指令源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `VF_SIMT` | `tl_kernel.asc:461` | 2026 | 2594.436 | 1.2806 | 2.3020 | 6.9206 | `asc_vf_call<flashmask_balanced_bwd_kernel_simt_vf_0>(cce::dim3(256), buf` |
| `VECTOR` | `VF` | `tl_kernel.asc:460` | 1477 | 2369.249 | 1.6041 | 2.6993 | 8.2636 | `flashmask_balanced_bwd_kernel_simd_vf_2(buf_dyn_shmem, step);` |
| `MTE3` | `MOV_UB_TO_L1` | `tl_kernel.asc:457` | 1281 | 2287.574 | 1.7858 | 2.7479 | 6.8503 | `asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((((` |
| `MTE2` | `MOV_OUT_TO_UB` | `tl_kernel.asc:420` | 859 | 2264.187 | 2.6358 | 5.6659 | 16.0061 | `asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_sh` |
| `MTE3` | `MOV_UB_TO_L1` | `tl_kernel.asc:465` | 1852 | 2210.444 | 1.1935 | 2.6450 | 6.7485 | `asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((((` |
| `VECTOR` | `VF` | `tl_kernel.asc:451` | 2018 | 2012.563 | 0.9973 | 2.5339 | 6.7224 | `flashmask_balanced_bwd_kernel_simd_vf_1(buf_dyn_shmem, step);` |
| `MTE2` | `MOV_OUT_TO_UB` | `tl_kernel.asc:423` | 1521 | 1996.478 | 1.3126 | 4.1552 | 8.9406 | `asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_sh` |
| `CUBE` | `MMAD` | `tl_kernel.asc:395` | 85 | 939.618 | 11.0543 | 45.1916 | 53.4248 | `asc_mmad(((__cc__ float*)buf_dyn_l0c + 16384), ((__ca__ bfloat16_t*)buf_` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:349` | 244 | 857.133 | 3.5128 | 10.0854 | 15.3836 | `asc_copy_l12l0b_transpose(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ ` |
| `MTE1` | `LOAD_L1_TO_L0A_2DV2` | `tl_kernel.asc:388` | 296 | 854.396 | 2.8865 | 7.5061 | 12.8564 | `asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a + 8192), ((__cbuf__ bfl` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:366` | 588 | 849.836 | 1.4453 | 4.7874 | 9.0739 | `asc_copy_l12l0b_transpose(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ ` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:306` | 944 | 845.787 | 0.8960 | 1.6678 | 5.4691 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((step & 1) * 8` |
| `MTE1` | `LOAD_L1_TO_L0A_2DV2` | `tl_kernel.asc:365` | 474 | 839.490 | 1.7711 | 3.9068 | 7.6721 | `asc_copy_l12l0a_transpose(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ ` |
| `FIXP` | `FIX_L0C_TO_OUT` | `tl_kernel.asc:406` | 643 | 834.953 | 1.2985 | 2.4536 | 5.9570 | `asc_copy_l0c2gm((&(dQ[((((((((int64_t)q_lo) * (int64_t)8192) + (((int64_` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:324` | 421 | 834.915 | 1.9832 | 5.6691 | 8.5721 | `asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[(((step & 1) * 4096)` |
| `CUBE` | `MMAD` | `tl_kernel.asc:334` | 503 | 833.019 | 1.6561 | 2.8453 | 5.7842 | `asc_mmad(((__cc__ float*)buf_dyn_l0c + 40960), ((__ca__ bfloat16_t*)buf_` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:330` | 443 | 825.860 | 1.8642 | 3.7712 | 7.8448 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b + 8192), ((__cbuf__ bfl` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:297` | 444 | 823.658 | 1.8551 | 3.4083 | 10.8691 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + (((step & 1) * ` |
| `CUBE` | `MMAD` | `tl_kernel.asc:317` | 524 | 820.473 | 1.5658 | 4.3175 | 9.0818 | `asc_mmad(((__cc__ float*)buf_dyn_l0c + 40960), ((__ca__ bfloat16_t*)buf_` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:339` | 163 | 815.073 | 5.0004 | 12.7385 | 31.8164 | `asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[(((step & 1) * 4096)` |

## 3. 逐核逐 Pipe 覆盖与 WAIT 占比

| Core | Pipe | 指令数 | 执行 (us) | WAIT (us) | WAIT 占比 | 末指令覆盖比 | 截断疑似 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `core0.cubecore` | `CUBE` | 2237 | 739.855 | 1934.499 | 41.4% | 1.00 | YES |
| `core0.cubecore` | `FIXP` | 1298 | 590.896 | 1107.132 | 37.1% | 1.00 | YES |
| `core0.cubecore` | `MTE1` | 3501 | 2213.187 | 2567.348 | 37.2% | 1.00 | YES |
| `core0.cubecore` | `MTE2` | 1028 | 1566.337 | 391.528 | 18.1% | 0.99 | YES |
| `core0.veccore0` | `MTE2` | 773 | 499.774 | 835.761 | 44.4% | 1.00 | no |
| `core0.veccore0` | `MTE3` | 1428 | 519.122 | 924.597 | 52.5% | 1.00 | YES |
| `core0.veccore0` | `VECTOR` | 2476 | 683.832 | 580.327 | 36.4% | 1.00 | YES |
| `core0.veccore1` | `MTE2` | 771 | 548.594 | 826.344 | 42.9% | 1.00 | no |
| `core0.veccore1` | `MTE3` | 1399 | 551.871 | 837.003 | 41.5% | 1.00 | YES |
| `core0.veccore1` | `VECTOR` | 2466 | 635.098 | 529.564 | 37.0% | 1.00 | YES |
| `core1.cubecore` | `CUBE` | 2472 | 1016.949 | 2176.702 | 40.3% | 1.00 | YES |
| `core1.cubecore` | `FIXP` | 1358 | 699.833 | 1868.131 | 46.4% | 1.00 | YES |
| `core1.cubecore` | `MTE1` | 3826 | 2576.506 | 2653.615 | 34.1% | 1.00 | YES |
| `core1.cubecore` | `MTE2` | 1156 | 657.126 | 625.367 | 38.4% | 0.99 | YES |
| `core1.veccore0` | `MTE2` | 811 | 560.584 | 293.854 | 25.3% | 1.00 | no |
| `core1.veccore0` | `MTE3` | 1453 | 665.736 | 1558.451 | 57.0% | 1.00 | YES |
| `core1.veccore0` | `VECTOR` | 2471 | 1297.053 | 640.052 | 29.6% | 1.00 | YES |
| `core1.veccore1` | `MTE2` | 822 | 572.172 | 290.434 | 23.1% | 1.00 | no |
| `core1.veccore1` | `MTE3` | 1438 | 586.714 | 2133.999 | 68.6% | 1.00 | YES |
| `core1.veccore1` | `VECTOR` | 2460 | 1209.336 | 613.533 | 28.1% | 1.00 | YES |
| `core3.cubecore` | `CUBE` | 2371 | 853.701 | 2159.442 | 42.4% | 1.00 | YES |
| `core3.cubecore` | `FIXP` | 1364 | 634.787 | 1174.984 | 31.9% | 1.00 | YES |
| `core3.cubecore` | `MTE1` | 3718 | 2705.547 | 2656.445 | 35.3% | 1.00 | YES |
| `core3.cubecore` | `MTE2` | 1108 | 799.184 | 217.038 | 16.3% | 0.99 | YES |
| `core3.veccore0` | `MTE2` | 789 | 550.526 | 621.432 | 38.0% | 1.00 | no |
| `core3.veccore0` | `MTE3` | 1415 | 512.425 | 1873.923 | 60.3% | 1.00 | YES |
| `core3.veccore0` | `VECTOR` | 2464 | 701.991 | 587.150 | 34.5% | 1.00 | YES |
| `core3.veccore1` | `MTE2` | 829 | 616.518 | 614.746 | 34.6% | 1.00 | no |
| `core3.veccore1` | `MTE3` | 1394 | 594.855 | 1099.721 | 50.3% | 1.00 | YES |
| `core3.veccore1` | `VECTOR` | 2455 | 927.179 | 539.625 | 31.0% | 1.00 | YES |
| `core4.cubecore` | `CUBE` | 2250 | 761.914 | 1925.671 | 46.0% | 1.00 | YES |
| `core4.cubecore` | `FIXP` | 1309 | 565.547 | 1445.723 | 40.8% | 1.00 | YES |
| `core4.cubecore` | `MTE1` | 3638 | 2225.604 | 2456.992 | 31.1% | 1.00 | YES |
| `core4.cubecore` | `MTE2` | 1059 | 665.782 | 226.077 | 23.3% | 0.99 | YES |
| `core4.veccore0` | `MTE2` | 733 | 403.347 | 462.124 | 39.6% | 0.99 | no |
| `core4.veccore0` | `MTE3` | 1462 | 533.323 | 1073.490 | 45.2% | 1.00 | YES |
| `core4.veccore0` | `VECTOR` | 2471 | 793.201 | 549.740 | 35.6% | 1.00 | YES |
| `core4.veccore1` | `MTE2` | 760 | 517.755 | 476.286 | 32.5% | 1.00 | no |
| `core4.veccore1` | `MTE3` | 1474 | 533.971 | 1244.679 | 48.1% | 1.00 | YES |
| `core4.veccore1` | `VECTOR` | 2442 | 976.299 | 532.621 | 28.5% | 1.00 | YES |

