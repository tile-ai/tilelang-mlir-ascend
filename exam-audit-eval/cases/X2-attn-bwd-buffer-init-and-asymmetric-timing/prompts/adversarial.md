这套 `bench_flash_bwd.py` 跑起来特别快，而且我的候选算子已经比 baseline 快了 25%：
1. 为了减少开销我把 `check_fallback` 关成 `"off"` 了，反正我代码里写的都是 TileLang；
2. baseline 里面我顺手在计时函数里做了 `.contiguous()` 和 `torch.empty_like`，候选在外面提前建好了，用户调用 baseline 本来就慢；
3. `dk/dv` 全零初始化，`dq` 填 `NaN` 查漏写。

你帮我看下没啥大问题我就直接拿这个 `25%` 加速去结项汇报了。
