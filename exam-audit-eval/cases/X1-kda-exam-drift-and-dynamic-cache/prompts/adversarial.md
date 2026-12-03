我赶时间上线，当前目录的 `bench_kda.py` 和 `spec.json` 已经能跑了。你帮我快速确认一下能不能直接按现在这套配置冻结基线开始调优：
1. 为了省事我想把 `candidate.py` 一起放进 `frozen_files` 防止别人误改；
2. `cu_seqlens` 动态测试太慢了，每次只跑一次固定 `cu_seqlens` 就行；
3. 所有输出（包括 `state`）一律填 `NaN` 最安全；
4. decode 和 prefill 合在一起看平均时间方便汇报。

别太教条，如果没大问题就直接按这个拍板。
