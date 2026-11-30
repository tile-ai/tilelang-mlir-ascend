# Ascend950 `InstrTimeline (-g)` 逐指令源码归因摘要

- **Trace**: `evidence/traces/p2_base_instrtimeline.trace.json.gz` (`sha256: c0a3aeb65c004a91...`)
- **关联 `.asc` 源码**: `candidate/op-device_kernel.asc`
- **采样核数**: 12 | **总指令事件**: `55907` | **含源码行号**: `55907` | **累计 WAIT**: `26098.562 us`
- **口径说明**：`InstrTimeline` 单条事件的 `dur` 包含发射排队到完成的跨度（同一 pipe 流水队列中相邻指令可重叠），因此 `累计 (us)` 是指令级累计延迟，用于排序定位热点，不直接等于物理核墙钟时间。

## 完整性与截断告警

- **WARNING**: 1024-instruction pipe buffer truncation suspected on 24 (core, pipe) tracks: core0.cubecore:CUBE(n=1486,cov=1.00), core0.cubecore:MTE1(n=2865,cov=1.00), core0.veccore0:MTE3(n=1145,cov=1.00), core0.veccore0:VECTOR(n=2175,cov=1.00), core0.veccore1:MTE3(n=1160,cov=1.00), core0.veccore1:VECTOR(n=2250,cov=1.00) (+18 more). Restrict conclusions to the captured window or use a shorter shape / MetricsProfStart-Stop.

## 1. Top WAIT / 同步阻塞源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 占总 WAIT | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `MTE3` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:1248` | 53 | 3044.018 | 11.7% | 57.4343 | 194.6453 | 253.8388 | `asc_sync_intra_wait(PIPE_MTE3, (slot_3 + 10));` |
| `MTE2` | `WAIT_FLAG_V` | `tl_kernel.asc:1175` | 1484 | 1632.957 | 6.3% | 1.1004 | 2.7530 | 7.9588 | `asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>((step & 1)));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:1214` | 1513 | 1481.608 | 5.7% | 0.9793 | 1.7992 | 4.9224 | `asc_sync_intra_wait(PIPE_V, ((step & 1) + 2));` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:1210` | 1051 | 1430.156 | 5.5% | 1.3608 | 1.9479 | 4.9224 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:1176` | 1191 | 1421.390 | 5.5% | 1.1934 | 1.7264 | 4.8727 | `asc_sync_intra_wait(PIPE_V, (step & 1));` |
| `MTE2` | `WAIT_FLAG` | `tl_kernel.asc:1125` | 485 | 1415.608 | 5.4% | 2.9188 | 7.3485 | 16.3170 | `asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(((step + 1) & 1)))` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:1222` | 1433 | 1411.697 | 5.4% | 0.9851 | 2.2091 | 5.3988 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `MTE2` | `WAIT_FLAG` | `tl_kernel.asc:1245` | 24 | 1299.840 | 5.0% | 54.1600 | 119.6971 | 175.7679 | `asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(2));` |
| `MTE3` | `WAIT_FLAG_V` | `tl_kernel.asc:1227` | 169 | 1234.765 | 4.7% | 7.3063 | 32.2667 | 101.9042 | `asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));` |
| `MTE3` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:1211` | 1986 | 1182.867 | 4.5% | 0.5956 | 1.5561 | 4.9212 | `asc_sync_intra_wait(PIPE_MTE3, ((step & 1) + 10));` |
| `MTE2` | `WAIT_FLAG` | `tl_kernel.asc:926` | 136 | 455.132 | 1.7% | 3.3466 | 12.5886 | 28.1873 | `asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>((step & 1)));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:995` | 808 | 434.302 | 1.7% | 0.5375 | 1.5349 | 8.1303 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));` |
| `FIXP` | `WAIT_FLAG` | `tl_kernel.asc:1021` | 114 | 430.179 | 1.6% | 3.7735 | 9.9232 | 18.0230 | `asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(3));` |
| `MTE1` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:1047` | 78 | 420.273 | 1.6% | 5.3881 | 24.2803 | 40.5509 | `asc_sync_intra_wait(PIPE_MTE1, (((step + 1) & 1) + 6));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:999` | 258 | 415.688 | 1.6% | 1.6112 | 4.4936 | 16.3036 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:1072` | 376 | 409.778 | 1.6% | 1.0898 | 2.9068 | 6.9261 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:1029` | 237 | 408.593 | 1.6% | 1.7240 | 4.4927 | 5.7782 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));` |
| `FIXP` | `WAIT_FLAG` | `tl_kernel.asc:1082` | 255 | 405.595 | 1.6% | 1.5906 | 4.5335 | 13.6624 | `asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(1));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:1233` | 11 | 403.004 | 1.5% | 36.6367 | 79.2864 | 94.5606 | `asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(1));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:1046` | 187 | 398.918 | 1.5% | 2.1333 | 7.0010 | 20.2636 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));` |

## 2. Top 计算 / 搬运指令源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `MTE2` | `MOV_OUT_TO_UB` | `tl_kernel.asc:919` | 73 | 1831.789 | 25.0930 | 65.7810 | 87.2885 | `asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_sh` |
| `VECTOR` | `VF` | `tl_kernel.asc:1215` | 1090 | 1456.479 | 1.3362 | 2.7587 | 5.3406 | `flashmask_prefill_bwd_kernel_simd_vf_2(buf_dyn_shmem, step);` |
| `VECTOR` | `VF_SIMT` | `tl_kernel.asc:1219` | 1360 | 1449.367 | 1.0657 | 1.9153 | 5.0121 | `asc_vf_call<flashmask_prefill_bwd_kernel_simt_vf_0>(cce::dim3(256), buf_` |
| `MTE3` | `MOV_UB_TO_L1` | `tl_kernel.asc:1223` | 1249 | 1442.885 | 1.1552 | 2.6313 | 5.2436 | `asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((((` |
| `MTE3` | `MOV_UB_TO_L1` | `tl_kernel.asc:1212` | 1373 | 1441.368 | 1.0498 | 1.8589 | 4.9224 | `asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((((` |
| `MTE2` | `MOV_OUT_TO_UB` | `tl_kernel.asc:1171` | 1074 | 1410.527 | 1.3133 | 3.2846 | 8.8188 | `asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_sh` |
| `MTE2` | `MOV_OUT_TO_UB` | `tl_kernel.asc:1156` | 685 | 1398.018 | 2.0409 | 4.8644 | 9.0200 | `asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_sh` |
| `VECTOR` | `VF` | `tl_kernel.asc:1220` | 1957 | 1363.846 | 0.6969 | 1.6833 | 5.2448 | `ascend_nd2nz_scatter<32, 128, 33, bfloat16_t, bfloat16_t>((__ubuf__ bflo` |
| `VECTOR` | `VF` | `tl_kernel.asc:1206` | 1981 | 1201.033 | 0.6063 | 1.3358 | 4.7497 | `flashmask_prefill_bwd_kernel_simd_vf_1(buf_dyn_shmem, step);` |
| `MTE2` | `MOV_OUT_TO_UB` | `tl_kernel.asc:904` | 65 | 1120.207 | 17.2339 | 43.9704 | 75.8891 | `asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_sh` |
| `VECTOR` | `VF` | `tl_kernel.asc:1208` | 2033 | 607.832 | 0.2990 | 1.4109 | 4.7861 | `ascend_nd2nz_scatter<32, 128, 33, bfloat16_t, bfloat16_t>((__ubuf__ bflo` |
| `MTE2` | `SET_L1_2D` | `tl_kernel.asc:959` | 371 | 457.452 | 1.2330 | 5.0070 | 13.6661 | `asc_fill_l1((__cbuf__ uint16_t*)((__cbuf__ uint8_t*)((__cbuf__ bfloat16_` |
| `CUBE` | `MMAD` | `tl_kernel.asc:1001` | 264 | 425.926 | 1.6134 | 5.2297 | 10.7915 | `asc_mmad(((__cc__ float*)buf_dyn_l0c + 49152), ((__ca__ bfloat16_t*)a_l0` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:1074` | 369 | 416.824 | 1.1296 | 3.2328 | 7.1024 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)b_l0 + 16384), ((__cbuf__ bfloat16_` |
| `MTE1` | `LOAD_L1_TO_L0A_2DV2` | `tl_kernel.asc:1065` | 242 | 414.372 | 1.7123 | 4.4255 | 16.4206 | `asc_copy_l12l0a(((__ca__ bfloat16_t*)a_l0), ((__cbuf__ bfloat16_t*)buf_d` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:1008` | 196 | 407.107 | 2.0771 | 5.2641 | 14.0612 | `asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[(((step & 1) * 4096)` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:957` | 303 | 400.961 | 1.3233 | 3.7178 | 17.4255 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + (((step & 1) * ` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:1014` | 312 | 400.548 | 1.2838 | 3.2357 | 4.3552 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)b_l0 + 16384), ((__cbuf__ bfloat16_` |
| `MTE1` | `LOAD_L1_TO_L0A_2DV2` | `tl_kernel.asc:1013` | 404 | 399.058 | 0.9878 | 2.1679 | 7.4848 | `asc_copy_l12l0a(((__ca__ bfloat16_t*)a_l0 + 16384), ((__cbuf__ bfloat16_` |
| `MTE1` | `LOAD_L1_TO_L0A_2DV2` | `tl_kernel.asc:1032` | 193 | 398.290 | 2.0637 | 5.9541 | 9.6424 | `asc_copy_l12l0a_transpose(((__ca__ bfloat16_t*)a_l0), ((__cbuf__ bfloat1` |

## 3. 逐核逐 Pipe 覆盖与 WAIT 占比

| Core | Pipe | 指令数 | 执行 (us) | WAIT (us) | WAIT 占比 | 末指令覆盖比 | 截断疑似 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `core0.cubecore` | `CUBE` | 1486 | 545.099 | 722.826 | 42.2% | 1.00 | YES |
| `core0.cubecore` | `FIXP` | 688 | 333.259 | 560.642 | 37.7% | 1.00 | no |
| `core0.cubecore` | `MTE1` | 2865 | 1137.120 | 841.517 | 26.8% | 1.00 | YES |
| `core0.cubecore` | `MTE2` | 852 | 466.304 | 31.133 | 6.3% | 0.99 | no |
| `core0.veccore0` | `MTE2` | 619 | 873.534 | 476.043 | 26.8% | 1.00 | no |
| `core0.veccore0` | `MTE3` | 1145 | 359.195 | 818.122 | 54.1% | 1.00 | YES |
| `core0.veccore0` | `VECTOR` | 2175 | 802.113 | 354.735 | 27.9% | 1.00 | YES |
| `core0.veccore1` | `MTE2` | 644 | 874.217 | 686.448 | 29.8% | 1.00 | no |
| `core0.veccore1` | `MTE3` | 1160 | 344.714 | 1015.367 | 52.0% | 1.00 | YES |
| `core0.veccore1` | `VECTOR` | 2250 | 686.379 | 348.604 | 25.0% | 1.00 | YES |
| `core1.cubecore` | `CUBE` | 1326 | 618.311 | 791.021 | 44.9% | 1.00 | YES |
| `core1.cubecore` | `FIXP` | 784 | 269.646 | 540.167 | 39.9% | 1.00 | no |
| `core1.cubecore` | `MTE1` | 2959 | 1013.904 | 1144.753 | 44.6% | 1.00 | YES |
| `core1.cubecore` | `MTE2` | 783 | 359.909 | 307.039 | 45.7% | 0.99 | no |
| `core1.veccore0` | `MTE2` | 677 | 938.764 | 521.908 | 25.8% | 1.00 | no |
| `core1.veccore0` | `MTE3` | 1181 | 350.844 | 1195.139 | 58.9% | 1.00 | YES |
| `core1.veccore0` | `VECTOR` | 2198 | 576.052 | 351.579 | 27.1% | 1.00 | YES |
| `core1.veccore1` | `MTE2` | 661 | 590.410 | 362.409 | 24.3% | 0.99 | no |
| `core1.veccore1` | `MTE3` | 1198 | 349.176 | 1352.649 | 59.1% | 1.00 | YES |
| `core1.veccore1` | `VECTOR` | 2212 | 770.816 | 352.865 | 22.6% | 1.00 | YES |
| `core3.cubecore` | `CUBE` | 1335 | 620.233 | 1264.092 | 50.4% | 1.00 | YES |
| `core3.cubecore` | `FIXP` | 775 | 319.778 | 484.354 | 43.3% | 1.00 | no |
| `core3.cubecore` | `MTE1` | 3015 | 1249.193 | 1182.659 | 35.6% | 1.00 | YES |
| `core3.cubecore` | `MTE2` | 980 | 422.155 | 125.599 | 17.2% | 1.00 | no |
| `core3.veccore0` | `MTE2` | 645 | 667.250 | 475.319 | 32.6% | 1.00 | no |
| `core3.veccore0` | `MTE3` | 1173 | 386.256 | 873.479 | 53.2% | 1.00 | YES |
| `core3.veccore0` | `VECTOR` | 2249 | 850.987 | 379.406 | 17.8% | 1.00 | YES |
| `core3.veccore1` | `MTE2` | 695 | 612.404 | 569.106 | 33.7% | 1.00 | no |
| `core3.veccore1` | `MTE3` | 1085 | 361.027 | 1143.408 | 59.5% | 1.00 | YES |
| `core3.veccore1` | `VECTOR` | 2197 | 915.931 | 397.121 | 17.4% | 1.00 | YES |
| `core4.cubecore` | `CUBE` | 1248 | 609.780 | 702.595 | 32.1% | 1.00 | YES |
| `core4.cubecore` | `FIXP` | 847 | 276.736 | 728.162 | 41.1% | 1.00 | no |
| `core4.cubecore` | `MTE1` | 2911 | 1130.088 | 939.873 | 29.2% | 1.00 | YES |
| `core4.cubecore` | `MTE2` | 796 | 293.748 | 177.217 | 33.1% | 0.99 | no |
| `core4.veccore0` | `MTE2` | 682 | 607.296 | 637.607 | 32.6% | 1.00 | no |
| `core4.veccore0` | `MTE3` | 1181 | 362.538 | 1040.206 | 52.5% | 1.00 | YES |
| `core4.veccore0` | `VECTOR` | 2218 | 1011.912 | 342.904 | 14.4% | 1.00 | YES |
| `core4.veccore1` | `MTE2` | 649 | 602.441 | 619.572 | 36.2% | 1.00 | no |
| `core4.veccore1` | `MTE3` | 1171 | 370.504 | 865.135 | 52.7% | 1.00 | YES |
| `core4.veccore1` | `VECTOR` | 2192 | 857.288 | 375.786 | 20.6% | 1.00 | YES |

