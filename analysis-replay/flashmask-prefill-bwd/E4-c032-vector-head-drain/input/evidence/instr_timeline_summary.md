# Ascend950 `InstrTimeline (-g)` 逐指令源码归因摘要

- **Trace**: `evidence/traces/p2_base_instrtimeline.trace.json.gz` (`sha256: fba5cd1ffcb9fe8b...`)
- **关联 `.asc` 源码**: `candidate/op-device_kernel.asc`
- **采样核数**: 12 | **总指令事件**: `52197` | **含源码行号**: `52197` | **累计 WAIT**: `20482.847 us`
- **口径说明**：`InstrTimeline` 单条事件的 `dur` 包含发射排队到完成的跨度（同一 pipe 流水队列中相邻指令可重叠），因此 `累计 (us)` 是指令级累计延迟，用于排序定位热点，不直接等于物理核墙钟时间。

## 完整性与截断告警

- **WARNING**: 1024-instruction pipe buffer truncation suspected on 24 (core, pipe) tracks: core0.cubecore:CUBE(n=1378,cov=1.00), core0.cubecore:MTE1(n=2230,cov=1.00), core0.veccore0:MTE3(n=1215,cov=1.00), core0.veccore0:VECTOR(n=2257,cov=1.00), core0.veccore1:MTE3(n=1231,cov=1.00), core0.veccore1:VECTOR(n=2266,cov=1.00) (+18 more). Restrict conclusions to the captured window or use a shorter shape / MetricsProfStart-Stop.

## 1. Top WAIT / 同步阻塞源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 占总 WAIT | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `MTE3` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:1527` | 33 | 1526.313 | 7.5% | 46.2519 | 154.8207 | 196.9600 | `asc_sync_intra_wait(PIPE_MTE3, (slot_3 + 10));` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:1418` | 1416 | 1285.045 | 6.3% | 0.9075 | 2.0208 | 5.2006 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:1372` | 1173 | 1282.228 | 6.3% | 1.0931 | 1.4257 | 2.5236 | `asc_sync_intra_wait(PIPE_V, (step & 1));` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:1406` | 1066 | 1277.721 | 6.2% | 1.1986 | 1.5932 | 4.8030 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `MTE2` | `WAIT_FLAG` | `tl_kernel.asc:1315` | 641 | 1250.196 | 6.1% | 1.9504 | 4.8873 | 9.3515 | `asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(((step + 1) & 1)))` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:1410` | 1460 | 1243.053 | 6.1% | 0.8514 | 1.3345 | 4.7570 | `asc_sync_intra_wait(PIPE_V, ((step & 1) + 2));` |
| `MTE2` | `WAIT_FLAG_V` | `tl_kernel.asc:1371` | 1174 | 1071.128 | 5.2% | 0.9124 | 2.5424 | 8.2939 | `asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>((step & 1)));` |
| `MTE3` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:1407` | 1977 | 1063.618 | 5.2% | 0.5380 | 1.3339 | 4.8533 | `asc_sync_intra_wait(PIPE_MTE3, ((step & 1) + 10));` |
| `MTE3` | `WAIT_FLAG_V` | `tl_kernel.asc:1423` | 233 | 1016.206 | 5.0% | 4.3614 | 15.8648 | 51.2921 | `asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));` |
| `MTE2` | `WAIT_FLAG` | `tl_kernel.asc:1524` | 26 | 945.867 | 4.6% | 36.3795 | 77.6692 | 78.7345 | `asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(2));` |
| `MTE1` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:1169` | 306 | 325.174 | 1.6% | 1.0627 | 3.6921 | 8.6030 | `asc_sync_intra_wait(PIPE_MTE1, (((step + 1) & 1) + 6));` |
| `FIXP` | `WAIT_FLAG` | `tl_kernel.asc:1077` | 139 | 323.481 | 1.6% | 2.3272 | 5.8288 | 11.8394 | `asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(3));` |
| `MTE1` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:1088` | 111 | 323.294 | 1.6% | 2.9126 | 11.9006 | 21.0976 | `asc_sync_intra_wait(PIPE_MTE1, (((step + 1) & 1) + 20));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:1054` | 93 | 320.192 | 1.6% | 3.4429 | 9.5392 | 15.9897 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:1068` | 118 | 310.812 | 1.5% | 2.6340 | 7.6138 | 12.9261 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(1));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:1250` | 190 | 302.238 | 1.5% | 1.5907 | 4.1244 | 5.4024 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:1050` | 102 | 302.215 | 1.5% | 2.9629 | 10.5191 | 41.0212 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:1067` | 182 | 301.946 | 1.5% | 1.6590 | 6.1695 | 8.7412 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));` |
| `FIXP` | `WAIT_FLAG` | `tl_kernel.asc:1059` | 98 | 301.917 | 1.5% | 3.0808 | 11.2732 | 14.6606 | `asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));` |
| `FIXP` | `WAIT_FLAG` | `tl_kernel.asc:1268` | 332 | 300.597 | 1.5% | 0.9054 | 2.7076 | 4.9406 | `asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(1));` |

## 2. Top 计算 / 搬运指令源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `MTE2` | `MOV_OUT_TO_UB` | `tl_kernel.asc:942` | 46 | 1378.725 | 29.9723 | 73.5341 | 78.2855 | `asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_sh` |
| `MTE2` | `MOV_OUT_TO_UB` | `tl_kernel.asc:1350` | 855 | 1291.812 | 1.5109 | 3.3867 | 6.9309 | `asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_sh` |
| `MTE2` | `MOV_OUT_TO_UB` | `tl_kernel.asc:1367` | 937 | 1280.921 | 1.3670 | 3.3644 | 7.0855 | `asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_sh` |
| `VECTOR` | `VF_SIMT` | `tl_kernel.asc:1415` | 1469 | 1278.724 | 0.8705 | 1.3067 | 4.5079 | `asc_vf_call<flashmask_prefill_bwd_kernel_simt_vf_0>(cce::dim3(256), buf_` |
| `MTE3` | `MOV_UB_TO_L1` | `tl_kernel.asc:1419` | 1413 | 1272.079 | 0.9003 | 2.0110 | 4.9970 | `asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((((` |
| `VECTOR` | `VF` | `tl_kernel.asc:1411` | 1195 | 1262.613 | 1.0566 | 2.3758 | 4.9352 | `flashmask_prefill_bwd_kernel_simd_vf_2(buf_dyn_shmem, step);` |
| `MTE3` | `MOV_UB_TO_L1` | `tl_kernel.asc:1408` | 1447 | 1261.284 | 0.8717 | 1.3553 | 6.2297 | `asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((((` |
| `VECTOR` | `VF` | `tl_kernel.asc:1416` | 1963 | 1199.966 | 0.6113 | 1.2915 | 4.9988 | `ascend_nd2nz_scatter<32, 128, 33, bfloat16_t, bfloat16_t>((__ubuf__ bflo` |
| `VECTOR` | `VF` | `tl_kernel.asc:1400` | 93 | 1115.333 | 11.9928 | 38.8727 | 41.6727 | `flashmask_prefill_bwd_kernel_simd_vf_0(buf_dyn_shmem, step, q_lo, local_` |
| `MTE2` | `MOV_OUT_TO_UB` | `tl_kernel.asc:959` | 55 | 1069.704 | 19.4492 | 39.9542 | 74.7170 | `asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_sh` |
| `VECTOR` | `VF` | `tl_kernel.asc:1402` | 1929 | 1032.411 | 0.5352 | 1.1464 | 4.5006 | `flashmask_prefill_bwd_kernel_simd_vf_1(buf_dyn_shmem, step);` |
| `CUBE` | `MMAD` | `tl_kernel.asc:1256` | 74 | 330.054 | 4.4602 | 13.7812 | 23.5945 | `asc_mmad(((__cc__ float*)buf_dyn_l0c + 24576), ((__ca__ bfloat16_t*)a_l0` |
| `MTE2` | `MOV_OUT_TO_UB` | `tl_kernel.asc:876` | 15 | 321.030 | 21.4020 | 95.9970 | 319.7285 | `asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_sh` |
| `MTE2` | `SET_L1_2D` | `tl_kernel.asc:1044` | 106 | 314.116 | 2.9634 | 11.3403 | 19.0188 | `asc_fill_l1((__cbuf__ uint16_t*)((__cbuf__ uint8_t*)((__cbuf__ bfloat16_` |
| `CUBE` | `MMAD` | `tl_kernel.asc:1265` | 348 | 312.889 | 0.8991 | 2.4386 | 8.7830 | `asc_mmad(((__cc__ float*)buf_dyn_l0c + 24576), ((__ca__ bfloat16_t*)a_l0` |
| `MTE1` | `LOAD_L1_TO_L0A_2DV2` | `tl_kernel.asc:1089` | 207 | 311.193 | 1.5033 | 4.0285 | 9.7303 | `asc_copy_l12l0a_transpose(((__ca__ bfloat16_t*)a_l0), ((__cbuf__ bfloat1` |
| `CUBE` | `MMAD` | `tl_kernel.asc:1074` | 279 | 309.303 | 1.1086 | 3.1693 | 4.4000 | `asc_mmad(((__cc__ float*)buf_dyn_l0c + 16384), ((__ca__ bfloat16_t*)a_l0` |
| `MTE1` | `LOAD_L1_TO_L0A_2DV2` | `tl_kernel.asc:1259` | 471 | 309.053 | 0.6562 | 2.0094 | 6.3733 | `asc_copy_l12l0a(((__ca__ bfloat16_t*)a_l0 + 16384), ((__cbuf__ bfloat16_` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:1079` | 145 | 307.044 | 2.1175 | 5.9385 | 10.1497 | `asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[(((step & 1) * 4096)` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:1063` | 182 | 301.615 | 1.6572 | 5.1822 | 6.5733 | `asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[(((step & 1) * 4096)` |

## 3. 逐核逐 Pipe 覆盖与 WAIT 占比

| Core | Pipe | 指令数 | 执行 (us) | WAIT (us) | WAIT 占比 | 末指令覆盖比 | 截断疑似 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `core0.cubecore` | `CUBE` | 1378 | 449.911 | 753.338 | 42.8% | 1.00 | YES |
| `core0.cubecore` | `FIXP` | 888 | 217.956 | 385.507 | 34.7% | 1.00 | no |
| `core0.cubecore` | `MTE1` | 2230 | 884.074 | 886.258 | 34.8% | 1.00 | YES |
| `core0.cubecore` | `MTE2` | 450 | 407.831 | 69.342 | 11.1% | 0.99 | no |
| `core0.veccore0` | `MTE2` | 573 | 719.509 | 449.013 | 24.6% | 1.00 | no |
| `core0.veccore0` | `MTE3` | 1215 | 317.193 | 710.616 | 53.3% | 1.00 | YES |
| `core0.veccore0` | `VECTOR` | 2257 | 682.949 | 319.513 | 23.8% | 1.00 | YES |
| `core0.veccore1` | `MTE2` | 589 | 716.134 | 387.779 | 27.9% | 1.00 | no |
| `core0.veccore1` | `MTE3` | 1231 | 316.201 | 722.764 | 48.2% | 1.00 | YES |
| `core0.veccore1` | `VECTOR` | 2266 | 723.366 | 309.716 | 21.5% | 1.00 | YES |
| `core1.cubecore` | `CUBE` | 1303 | 485.919 | 628.257 | 34.3% | 1.00 | YES |
| `core1.cubecore` | `FIXP` | 877 | 249.697 | 452.936 | 37.1% | 1.00 | no |
| `core1.cubecore` | `MTE1` | 2209 | 896.091 | 1065.827 | 39.4% | 1.00 | YES |
| `core1.cubecore` | `MTE2` | 457 | 568.412 | 88.591 | 10.7% | 0.99 | no |
| `core1.veccore0` | `MTE2` | 589 | 622.559 | 456.305 | 28.3% | 1.00 | no |
| `core1.veccore0` | `MTE3` | 1227 | 319.078 | 606.896 | 39.8% | 1.00 | YES |
| `core1.veccore0` | `VECTOR` | 2294 | 901.635 | 308.303 | 18.6% | 1.00 | YES |
| `core1.veccore1` | `MTE2` | 573 | 612.982 | 486.403 | 30.6% | 0.99 | no |
| `core1.veccore1` | `MTE3` | 1268 | 311.206 | 951.942 | 54.2% | 1.00 | YES |
| `core1.veccore1` | `VECTOR` | 2303 | 887.065 | 321.769 | 16.9% | 1.00 | YES |
| `core3.cubecore` | `CUBE` | 1376 | 454.676 | 613.124 | 37.4% | 1.00 | YES |
| `core3.cubecore` | `FIXP` | 914 | 205.119 | 492.539 | 41.8% | 1.00 | no |
| `core3.cubecore` | `MTE1` | 2131 | 856.712 | 929.173 | 35.9% | 1.00 | YES |
| `core3.cubecore` | `MTE2` | 429 | 499.844 | 75.611 | 9.8% | 0.99 | no |
| `core3.veccore0` | `MTE2` | 611 | 678.421 | 233.672 | 15.8% | 1.00 | no |
| `core3.veccore0` | `MTE3` | 1236 | 343.912 | 712.818 | 47.0% | 1.00 | YES |
| `core3.veccore0` | `VECTOR` | 2227 | 674.484 | 335.271 | 22.5% | 1.00 | YES |
| `core3.veccore1` | `MTE2` | 579 | 628.040 | 346.057 | 20.5% | 1.00 | no |
| `core3.veccore1` | `MTE3` | 1225 | 314.272 | 758.558 | 48.2% | 1.00 | YES |
| `core3.veccore1` | `VECTOR` | 2237 | 703.684 | 308.713 | 23.4% | 1.00 | YES |
| `core4.cubecore` | `CUBE` | 1331 | 436.507 | 678.806 | 39.1% | 1.00 | YES |
| `core4.cubecore` | `FIXP` | 882 | 250.876 | 386.065 | 34.0% | 1.00 | no |
| `core4.cubecore` | `MTE1` | 2206 | 886.428 | 957.604 | 37.2% | 1.00 | YES |
| `core4.cubecore` | `MTE2` | 414 | 438.791 | 58.489 | 8.7% | 0.99 | no |
| `core4.veccore0` | `MTE2` | 575 | 754.336 | 490.495 | 26.7% | 1.00 | no |
| `core4.veccore0` | `MTE3` | 1266 | 294.738 | 675.683 | 48.3% | 1.00 | YES |
| `core4.veccore0` | `VECTOR` | 2253 | 601.696 | 302.464 | 20.4% | 1.00 | YES |
| `core4.veccore1` | `MTE2` | 563 | 613.504 | 417.473 | 26.7% | 0.99 | no |
| `core4.veccore1` | `MTE3` | 1292 | 316.763 | 1029.624 | 58.2% | 1.00 | YES |
| `core4.veccore1` | `VECTOR` | 2273 | 828.414 | 319.533 | 21.0% | 1.00 | YES |

