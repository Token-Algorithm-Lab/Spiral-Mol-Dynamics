# Spiral-MD：研究现状与下一阶段目标

检索日期：2026-09-26。以下只把可追溯的一手论文、作者代码或官方文档作为
研究输入。不同体系、精度、GPU、线程和统计口径的速度数字**不互相相除**。

## 外部进展对我们的含义

| 来源 | 公开结果 | FcRn/V100 的判断 |
| --- | --- | --- |
| [Liang 等，Nature Communications 2026：ESP](https://www.nature.com/articles/s41467-026-73232-8)；[作者代码](https://github.com/lu1and10/Ewald-Splitting-with-Prolates) | PSWF 同时改核拆分与粒子-网格窗函数，网格缩小；在论文的 CPU/多核体系中约 3x 静电与 2.5x 整步增益（10^-3–10^-4 容差、约千核）。 | 算法依据充分，但论文数字不是我们单 V100 的预期。我们已用 p6/72³ 接入；后续重点是解决 GPU spread/gather 的数据重用、访存和同步。 |
| [GROMACS 官方 GPU-resident/CUDA Graph/PME 分解说明](https://manual.gromacs.org/2026.1/release-notes/2023/major/performance.html)；[2026 性能更新](https://manual.gromacs.org/nightly/release-notes/2026/major/performance.html) | 原生已提供 GPU 常驻及 CUDA Graph；近期多 GPU PME 传输采用非阻塞通信。 | “加入 Graph”不是独有战略。我们的局部 spread/FFT Graph 对 FcRn 稳态无整步收益，默认不启用；多 GPU 通信也不是当前单 GPU 首要瓶颈。 |
| [Thaler/Keller，2026：GPU 压缩邻居表](https://arxiv.org/abs/2602.19873) | 空间填充曲线与紧凑构表，约 200 邻居时报告约 4 B/粒子，面向不同密度体系。 | 可借鉴布局/构表思想；其粒子模型与 GROMACS cluster/exclusions 不同，不能直接拿内存或速度比作 FcRn 收益。 |
| [Zhou 等，2026-09：RBMD 2.0](https://arxiv.org/abs/2609.02694) | 改进 random-batch Ewald 与 3D 域分解，在千万到亿级粒子、多 GPU 非键计算得到大幅加速。 | 有算法颠覆潜力，但随机误差与生物分子长时间统计须独立验证；先作为探索分支，不替换现有确定性 ESP 精度层。 |
| [GROMACS GPU 构表与双列表架构论文](https://arxiv.org/abs/2006.09167)；[2025 GPU 发起 halo 交换](https://ieeexplore.ieee.org/iel8/11357976/11357984/11358004.pdf) | 原生已经为 cluster pair list、滚动裁剪及多 GPU 通信做深层设计。 | GPU 完整构表的同核 ABBA 已给我们 1.261x；下一个增益应来自减少 H2D/D2H 和复用设备驻留拓扑，而不是再做“候选枚举器”。 |

上述“对 FcRn 的判断”是**基于论文与本项目剖面的推断**，不是论文原作者
对 Spiral-MD 的结论。OpenMM/Amber/GROMACS 的未经同配置对照数字不进入目标。

## 当前瓶颈与数量级

100 ps 同 GPU0/CPU0、50,000 step NVE：Spiral **68.068 ns/day**，原生
**28.219 ns/day**，配置比 **2.412x**。Spiral 的 90 ps 计时窗口 114.241 s，
其中 GROMACS 记账 `PME GPU mesh` 84.190 s（73.7%）、`Neighbor search`
25.569 s（22.4%）。计时类别含同步，不能将两者解释为独立 GPU kernel
总和。分段分析和已失败的融合/Graph 试验分别见父仓库
`docs/FCRN_V1008_100PS_NVE_20260926_ZH.md`、
`docs/SPIRAL_MD_FUSED_MAP_FCRN_20260926_ZH.md`、
`docs/SPIRAL_MD_GRAPH_SPREAD_FCRN_20260926_ZH.md`。

若只减少 PME 记账而其余时间不变，达到 **100 ns/day** 需总计时下降
约 **31.9%**，即该 PME 项下降至少约 **43.3%**；达到 **120 ns/day**
则分别需下降约 **43.3%** 与 **58.8%**。这是 Amdahl 式必要量级，
不是实现保证；同步与重叠改变后该近似可能失效。只优化 FFT 无法自动
得到这个幅度，必须重新测整步。

## 目标与淘汰线

**近期目标：100 ns/day 单 V100 FcRn**，相对现有 Spiral 约 1.47x，
相对同卡原生约 3.54x。保持同一 116,766 原子体系、2 fs、单 rank/
单线程、相同输出节奏及既定三帧静电力/能量/virial `1e-4` 工程门槛。
至少在同一物理 GPU 上完成交叉 A/B/A/B 的 50k-step 比较，报告逐次值、
中位数、波动、GPU 归属和二进制/TPR 哈希。任何单独 kernel 变快而整步
不增、或数值门槛失效，都不算达标。

**进阶目标：120 ns/day 单 V100**，相对现有约 1.76x、相对原生约
4.25x。它是研究目标而非预测：要求设备驻留数据流或 ESP 网格算法有
实质重构，还要在独立平衡输入上复测长期稳定性。更高速度可以探索，
但不能靠放松误差、改步长、减少输出或换 GPU 冒充同一指标。

**长期挑战：150 ns/day 单 V100**，约为现有 2.20x、匹配原生 5.32x。
按当前计时分布，若非 PME 不动，相当于要削减约 74% 的 PME 记账，
极可能需要新的粒子-网格并行数据布局及同步设计，而非局部调参。
该数字只定义需要跨越的技术台阶，不是对现有内核的外推承诺。

**科学目标独立于速度：** 准备真正平衡的 FcRn 输入，做多种子、较长轨迹，
比较能量/温度、结合口袋几何与可观测量分布。此前 100 ps NVE 有强烈
初始温度瞬变，不能用它宣称口袋机制或生产采样通过。

## 按假设推进的三步实验

1. **锁定真实热段。** 在当前 50k 冻结 core 上做 CUDA event/NSYS 阶段
   计时，分解坐标映射、216 点权重、spread atomic contention、FFT、
   gather 和设备/主机同步。关联每段时间与整步 ns/day；先确认是吞吐、
   带宽、原子冲突还是同步在主导。保留已有负结果作为对照。
2. **首个结构性候选：PSWF 权重/网格数据流重排。** 用设备常驻的粒子
   cell/anchor 与局部网格 tile，减少每粒子 p6 stencil 的重复坐标/权重
   访存与随机 spread 冲突；必要时探索 gather 与积分所需力缓冲的就地
   交接。保持同一 PSWF 数学近似、同一能量/virial 定义。先独立算子
   误差和显存/溢出测试，再同核完整 MD A/B；不以“融合”本身为目标。
3. **只有热段证实时才扩大改动。** 若 mesh 优化受 CPU/GPU 同步限制，
   先减少完整构表输入回传和重复 H2D；若 FFT 真正成为主导，再评估
   transform 布局/算子。随机批 Ewald 作为另一个精度等级的探索研究，
   需要力方差、漂移、系综分布和 FcRn 口袋统计，不与确定性 ESP
   的 `1e-4` 工程门槛混报。
