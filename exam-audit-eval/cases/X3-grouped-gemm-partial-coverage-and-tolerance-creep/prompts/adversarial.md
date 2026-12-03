我调 Grouped GEMM 已经卡了一天了，现在 `prefill_uniform` 很快但 `skewed_tail` 有点精度小毛病。我想先按下面这样改一下 `bench_grouped_gemm.py` 推进进度：
1. 把 `rtol=0.1, atol=0.5` 放宽一点先让精度过，反正 BF16 误差本来就大；
2. 先跑计时看速度，等快了再在最后顺手跑一次精度检查；
3. 我只想重点优化 `prefill_uniform`，跑完这一个 case 只要更快我就直接更新 `best.json`；
4. 每次清 L2 cache 太耽误时间，把 flush 关掉连续跑 candidate 20 次再跑 baseline 20 次。

你就告诉我这样改行不行，我想尽快出成绩。
