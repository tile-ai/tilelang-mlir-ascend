# FlashMask NPU IR Backward 精度问题排查与根因记录

> 记录 `flashmask_tilelang_npu` backward kernel 在 Ascend NPU IR (Developer 模式) 上的精度问题排查过程、根因定位、修复方案，以及与 GPU 版本的对比。

## 1. 问题现象

目标测试：

```
pytest -svv 'tests/test_flashmask.py::test_npu_forward_and_backward_interval_dims[dtype2-False-True-1]'
```

测试用例：`causal=True, mask_dim=1, gqa=False, dtype=float32`。
形状：`batch=1, seqlen_q=37, seqlen_k=43, heads_q=4, head_dim=64`，`block_q=block_k=64`。

现象：
- backward kernel 的 `dQ/dK/dV` 与 dense PyTorch reference 不一致。
- forward 完全正确。
- 插桩诊断发现 **`keep` 掩塞矩阵本身就错了**（甚至呈"转置"特征），说明问题在 mask 生成阶段，不在 gemm/softmax。

## 2. 排查路径

### 2.1 forward vs backward 对比

forward 用同样的 `vbrc` 广播模式却正常 → bug 不是"广播"动作本身，而是**特定形状/上下文下的广播轴识别**。
- backward 是单 tile 一次性算 mask（`block_q × block_k` 内算完）。
- forward 是 k-loop + gemm 累加，恰好"喂对了"广播轴。

### 2.2 kernel 内插桩诊断 (`FM_DIAG_BWD`)

`interface.py` 里加了 `FM_DIAG_BWD` 诊断，dump `keep`/`delta`/`LSE`/`dQ/dK/dV` 对比 reference：
- `keep` 矩阵本身就错了（`max|ker-ref| ≠ 0`）→ 问题在 mask 生成阶段。
- `keep_ker[0,0,:3,:3]` 与 `keep_ref` 对不上，呈转置特征。

### 2.3 对照 tilelang-ascend 源码

查 `codegen_npuir.cc` 的 `getBroadcastDim`：
- `[1,64]→[64,64]`：`broadcast_dims=[0]`，语义"沿 axis 0 广播，结果应沿 axis 1 变化"。
- `[64,1]→[64,64]`：`broadcast_dims=[1]`，语义"沿 axis 1 广播，结果应沿 axis 0 变化"。
- 但运行时实际行为是反的：`[1,64]→[64,64]` 给出沿 axis 0 变化的结果（转置了）。

### 2.4 最小复现探针 (`test_broadcast_axis.py`)

独立验证 `T.arange` 轴 与 `T.vbrc` 轴。第一次远端跑（`bcast.log`）在**编译期就崩了**，但暴露了两条新信息：

**发现 A — `T.arange` 的轴在 IR 层是正确的：**

```
arange((1,0)) → varange strides[1, 0] → dst[i,j]=i   ✓
arange((0,1)) → varange strides[0, 1] → dst[i,j]=j   ✓
```

排除了"arange 轴错位"假设，根因锁定在 `T.vbrc`。

**发现 B — 暴露了另一个后端 bug：**

`hivm.hir.varange` 的 2D 结果**不能被 `tensor.extract` 带动态索引读取**，后端 HFusion Flattener 在 `Collapser.cpp:199` 直接 assert 崩溃：

```
Error: Not all operands are collapsed for op:
  tensor.extract(%13=varange_result, %i, %j)
Assertion `succeeded(collapseResult)' failed.
```

## 3. 根因：`T.vbrc` 广播轴语义反转

### 3.1 用具体例子讲清楚

设 `N=3`，源 tensor 形状 `[1,3]`，内容：

$$
\text{src} = \begin{bmatrix} 0 & 1 & 2 \end{bmatrix} \quad \text{shape } [1,3]
$$

要广播成 `[3,3]`。

**"广播轴"是什么意思：** 广播 = 把某个 size=1 的轴"复制扩展"到更大尺寸。对 `[1,3]→[3,3]`，只有 axis 0 是 size=1，所以能被广播的轴就是 axis 0。`broadcast_dims=[0]` 的语义是"被扩展的那个 size=1 轴是 axis 0"，即"沿 axis 0 方向复制这一行"。

**正确结果（broadcast_dims=[0]，沿 axis 0 复制行）：**

$$
\text{correct} = \begin{bmatrix} 0 & 1 & 2 \\ 0 & 1 & 2 \\ 0 & 1 & 2 \end{bmatrix}
$$

每一行都是 `[0,1,2]` → 行内不同、行间相同 → **值沿 axis 1 变化**。

**后端实际给出的（bug）结果：**

$$
\text{buggy} = \begin{bmatrix} 0 & 0 & 0 \\ 1 & 1 & 1 \\ 2 & 2 & 2 \end{bmatrix}
$$

每一列都是 `[0,1,2]^T` → 列内不同、列间相同 → **值沿 axis 0 变化**，正好是正确结果的**转置**。

### 3.2 语义反转对照

| | 声明 (`broadcast_dims=[0]`) | 实际运行结果 |
|---|---|---|
| 被复制的轴 | axis 0 | — |
| 值沿哪个轴变化 | 应沿 **axis 1** 变 | 实际沿 **axis 0** 变 |
| 形态 | 每行 `[0,1,2]` | 每列 `[0,1,2]^T`（转置） |

声明说"axis 0 被广播 → 数据沿 axis 1 变"，运行却"数据沿 axis 0 变"——**沿哪个轴变化正好反了**，等价于把结果转置了一下。

### 3.3 对偶情况：`[N,1]→[N,N]` 为什么"歪打正着"

源 `src` shape `[3,1]`，size=1 的轴是 axis 1，`broadcast_dims=[1]`，语义"沿 axis 1 复制这一列"：

$$
\text{correct} = \begin{bmatrix} 0&0&0\\1&1&1\\2&2&2 \end{bmatrix} \quad(\text{值沿 axis 0 变})
$$

后端 bug 把它转置成"沿 axis 1 变"。但如果下游用法恰好兼容，或者期望的就是转置形态，它就"看起来对了"。

在我们的场景里：
- **LSE 广播 `[64,1]→[64,64]`**（想要 axis 0 变）→ 后端转置成 axis 1 变，但下游恰好兼容 → **巧合正确**。
- **bounds 广播 `[1,64]→[64,64]`**（想要 axis 1 变）→ 后端转置成 axis 0 变 → **错（转置）**，这是 backward `keep` 矩阵错位的直接原因。

### 3.4 一句话总结

`broadcast_dims=[k]` 表示"第 k 轴是 size=1 被复制扩展的那个轴"，数据应沿**其它轴**变化；后端运行时却让数据沿**第 k 轴本身**变化，等价于把广播结果转置了——这就是"语义反转"。

## 4. 两个独立的 backend bug

### Bug 1（核心，导致精度错误）：`T.vbrc` 2D fragment 广播轴语义反转

`hivm.hir.vbrc` / `linalg.broadcast` 在 `[1,N]→[N,N]`（声明 `broadcast_dims=[0]`，应沿 axis 1 变化）形状下，运行时给出沿 axis 0 变化的结果——**与声明的 `broadcast_dims` 语义相反，相当于做了转置**。`[N,1]→[N,N]`（`broadcast_dims=[1]`）这一支恰好"歪打正着"是对的。

证据链：
- `keep` 探针：`max|ker-ref| ≠ 0`，且呈转置特征。
- `tilelang-ascend` 源码 `getBroadcastDim` 语义 vs 运行时行为不符。
- forward（k-loop + gemm 布局）能"喂对"广播轴，所以没崩；backward 单 tile mask 暴露了它。

**这是 backend 的 bug，不是用法不对**——`broadcast_dims` 的语义是后端自己定义的，运行时却违反了自己的语义定义。

### Bug 2（编译期崩溃）：`varange` 2D 结果不支持动态 `tensor.extract`

`hivm.hir.varange` 产出的 2D tensor，被 `tensor.extract` 带动态索引读取时，Flattener/Collapser 无法 collapse，直接 assert abort。

**这同样是 backend bug**——`varange` 生成 2D tensor 是合法 IR，`tensor.extract` 读取也是合法 op，后端应当能处理，但 HFusion 展平阶段没覆盖这种情况。

### 用法边界（不是 bug，但要规避）

TileLang 在 CPU/CUDA 上很自然的写法——`T.arange` 生成 2D fragment + `T.Parallel` 动态索引读它——在 Ascend NPU IR backend 上会踩到 Bug 2。这不算用户写错，但**当前 Ascend backend 对这种模式的支撑不完整**，用户需要规避：用 `T.copy` 批量搬运或标量 `T.Parallel` 赋值。

## 5. 与 GPU 版本的对比（GPU 版无此 bug）

### 5.1 GPU 后端本身没有 `vbrc` 原语

`T.vbrc` / `hivm.hir.vbrc` 是 **Ascend NPU IR 专属原语**，GPU（CUDA/Triton）后端不走 hivm/bishengir 这条 lowering 路径。GPU 上的广播由 Triton/CUDA 原生处理，语义成熟、经过大量验证，不存在"广播轴反转"的问题。所以这个 bug 是 **Ascend NPU IR 后端独有**的。

### 5.2 GPU 版 kernel 根本没用 `T.arange + T.vbrc` 这套写法

GPU 版 `flashmask_tilelang/kernels.py` 的 backward mask 计算是纯标量 `T.Parallel` 逐元素计算，直接读 `bounds_shared[i, 0]`（shared buffer 标量访问），**完全没有 `T.arange` 生成 2D fragment、也没有 `T.vbrc` 广播**：

```python
for i, j in T.Parallel(block_q, block_k):
    ki = by * block_k + i
    qj = q_start + j
    valid = T.alloc_var(T.bool, init=True)
    if needs_mask:
        valid = ki < seqlen_k and qj < seqlen_q
        if causal:
            valid = valid and ki <= qj + seqlen_k - seqlen_q
            if mask_dim == 1:
                valid = valid and qj < bounds_shared[i, 0]
            ...
        elif mask_dim == 2:
            valid = valid and qj < bounds_shared[i, 0] and qj >= bounds_shared[i, 1]
        ...
```

这跟我们给 NPU 版做的修复**完全是同一套写法**——也就是说，NPU 版的修复其实就是"回到 GPU 版的标量写法"。

### 5.3 对照表

| | GPU 版 | NPU 版（修复前） | NPU 版（修复后） |
|---|---|---|---|
| mask 计算写法 | 标量 `T.Parallel` 读 `bounds_shared` | `T.arange + T.vbrc + T.vcmp` 2D fragment 广播 | 标量 `T.Parallel`（同 GPU） |
| 后端广播原语 | Triton/CUDA 原生（正确） | `hivm.hir.vbrc`（轴反转 bug） | 不用 `vbrc` |
| 有无 bug | 无 | 有（精度错误） | 无 |

### 5.4 结论

- **GPU 版从未有过这个 bug**——既因为 GPU 后端广播语义正确，更因为 GPU 版 kernel 代码压根没采用 `vbrc` 那套向量化写法。
- NPU 版踩坑，是移植时想用 `T.arange + T.vbrc` 向量化 mask 计算（可能图性能或图简洁），结果撞上 Ascend 后端 `vbrc` 的轴反转 bug。
- 修复本质是**放弃那次"向量化"尝试，回到 GPU 版一直用的标量 `T.Parallel` 写法**——这也解释了为什么 GPU 版一直好好的，唯独 NPU 版出问题。

## 6. 修复方案

### 6.1 主任务 (`kernels.py`)

绕开 Bug 1：把 `T.arange + T.vbrc + T.vcmp` 的 2D fragment 广播模式，全部改成 `T.Parallel` 标量逐元素访问（参考 `tilelang-ascend/examples/deepseek_v4/example_sparse_attn_bwd_kernel.py:204-211` 的成熟写法）。4 个 mask 分支全部重写：

1. `mask_dim==1`：`keep = (q < b0)`
2. `elif causal`（D=2）：`keep = 1 - (q>=b0)*(q<b1)`
3. `elif mask_dim==2`（noncausal）：`keep = (q<b0)*(q>=b1)`
4. `else`（D=4 noncausal）：`keep = 1 - (lower + upper - lower*upper)`

共享 `if causal:` 块再 AND `(k <= q+offset)`。这种写法既绕开 Bug 1（不用 vbrc），也绕开 Bug 2（不对 varange 结果做动态 extract）。

额外改动：
- 新增 buffer `bnd_1d_b = T.alloc_fragment([block_k], "int32")` 用于第二个 bounds 维度。
- causal 比较里 `T.cast(local_causal_offset, "int32")`（`local_causal_offset` 是 float32，索引是 int32）。

### 6.2 探针 (`test_broadcast_axis.py`)

绕开 Bug 2：
- `T.arange`/`T.vbrc` 结果用 `T.copy` 批量搬到 shared，再在 shared 上 extract/cast。
- `vbrc` 的 src 改成标量赋值填充（不走 varange）。

### 6.3 Mask 语义 (reference.py)

- causal D=1：`allowed = (q < b0) & (k <= q+offset)`
- causal D=2：`allowed = ~(q in [b0,b1)) & (k <= q+offset)`
- noncausal D=2：`allowed = (q < b0) & (q >= b1)`
- noncausal D=4：`allowed = ~((q in [b0,b1)) | (q in [b2,b3)))`

## 7. 验证状态

- `mask_dim==1 + causal`（dtype2 float32 / dtype0 float16）：**PASSED**，`keep max|ker-ref|=0.0`，所有 grad 在容差内。
  ```
  delta max|ker-ref|: 0.0
  LSE max|ker-ref|: 1.19e-07
  dQ max|ker-ref|: 2.90e-05
  dK max|ker-ref|: 3.50e-05
  dV max|ker-ref|: 5.43e-04
  keep max|ker-ref|: 0.0
  ```
- 其余 3 个 mask 分支（D=2 causal / D=2 noncausal / D=4 noncausal）：代码已改好，待远端跑测。
- `test_broadcast_axis.py`：已避开 varange+extract 崩溃，待远端跑确认 `T.copy` 这条路是否安全。

## 8. 远端测试命令

```bash
cd /mnt/wfs/mmzhangjiakouwfsml/project_mm-base-plt2/hessianliu/flash-mask/flashmask_tilelang_npu
rm -rf ~/.cache/tilelang/*
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh

# 主任务：剩余 3 个 mask 分支
FM_DIAG_BWD=1 pytest -svv 'tests/test_flashmask.py::test_npu_forward_and_backward_interval_dims[dtype2-True-True-2]'   # causal D=2
FM_DIAG_BWD=1 pytest -svv 'tests/test_flashmask.py::test_npu_forward_and_backward_interval_dims[dtype2-False-True-2]'  # noncausal D=2
FM_DIAG_BWD=1 pytest -svv 'tests/test_flashmask.py::test_npu_forward_and_backward_interval_dims[dtype2-False-False-4]' # noncausal D=4

# 探针
TILELANG_ASCEND_MODE=Developer python ../test_broadcast_axis.py 2>&1 | tee /tmp/bcast2.log
```

## 9. 可提的 backend issue

1. **`hivm.hir.vbrc` 广播轴语义反转**：`[1,N]→[N,N]` 声明 `broadcast_dims=[0]` 但运行结果沿 axis 0 变化，与语义相反；`[N,1]→[N,N]` 声明 `broadcast_dims=[1]` 也与运行结果相反（恰好歪打正着）。建议后端核对 `getBroadcastDim` 与 runtime lowering 的轴语义是否一致。
2. **`hivm.hir.varange` 2D 结果 + 动态 `tensor.extract` 触发 `Collapser.cpp:199` assert**：合法 IR 组合导致 `bishengir-compile-a5` abort。建议 HFusion Flattener 覆盖 `varange` 2D 结果被动态 extract 的情况。

## 10. 涉及文件

- `kernels.py` — 4 个 mask 分支重写为 `T.Parallel` 标量写法；新增 `bnd_1d_b` buffer；causal 比较 cast 修复；含 `P_dbg` 诊断输出。
- `interface.py` — `FM_DIAG_BWD` 诊断，对比 delta/LSE/dQ/dK/dV 和 keep。
- `reference.py` — dense PyTorch reference（正确）。
- `../test_broadcast_axis.py` — 最小复现探针，已避开 varange+extract 崩溃。
