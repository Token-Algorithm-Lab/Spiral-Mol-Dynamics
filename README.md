# Spiral-MD

**基于 GROMACS-ESP 的 CUDA 分子动力学加速算法。**


## 【综述】

Spiral-MD 是 **Token & Algorithm Lab** 基于 GROMACS-ESP 开发的分子动力学加速研究项目，可用于药物分子设计、新材料分子设计等科学研究领域。

<br />

Spiral-MD 是以通用性和误差约束为优先级的 CUDA 分子动力学研究分支，目标是在药物分子设计、新材料分子设计等科学研究场景中提升端到端 MD 吞吐，同时把每次改动都约束在明确的力 / 能量 / virial 误差门槛之内。Spiral-MD 的核心是提供不同的静电拆分方案与 GPU 执行调度算法，以提升运行效率。

它**不是**独立 MD 引擎，也**不是**官方 GROMACS 发行版：TPR/拓扑、积分、键合、约束与大部分调度仍由 GROMACS 负责；Spiral-MD 在其上提供不同的静电拆分方案与 GPU 执行调度。

---

## 目录

- [核心改进](#核心改进)
- [架构](#架构)
- [运行效果](#运行效果)
- [支持边界](#支持边界)
- [仓库结构](#仓库结构)
- [构建](#构建)
- [运行](#运行)
- [验收门槛](#验收门槛)
- [发展计划](#发展计划)
- [许可证与致谢](#许可证与致谢)
- [申明边界](#申明边界)
- [参与贡献](#参与贡献)
- [免责声明](#免责声明)

---

## 核心改进

Spiral-MD 已构建完成五个可溶体系、15 个独立构象的误差门和同卡 ABBA 性能矩阵。核心改进点如下：

| # | 改进                                                   | 意义                                                                                                                                                                                                               |
| - | ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1 | **短程 ESP 库仑能量多项式及其解析导数力**        | 力直接取能量多项式的导数（`uP′(u) − P(u)`），消除独立拟合力与能量失配。1UOU 双精度带电减中性有限差分门中，选定分量的能量-力残差从 `2.17e-3` 降至 `2.54e-6 kJ mol⁻¹ nm⁻¹`，新旧路径全部能量项逐帧一致。 |
| 2 | **p6 / 72³ PSWF-ESP 倒空间计算及 GPU 常驻接口** | 长椭球波函数（PSWF）窗函数同时改进核拆分与粒子-网格映射，网格显著缩小；常驻求解器让数据留在设备端，压缩占主导的 "PME GPU mesh" 记账项。                                                                            |
| 3 | **GPU 端生成完整 pair list（含 exclusions）**    | NBNxM 构表整体下放 GPU（3×3 周期盒、截断过滤、装包、排除项），替换特定 CPU 构表路径；随后用动态位宽 bitonic 网络替代每源固定 512 槽排序。不支持的 rank/FEP/网格/容量配置自动回退原生 GROMACS 构表器。             |
| 4 | **环境变量显式启用的实验路径**                   | 历史 FcRn 实验仅通过显式环境变量启用，普通代码路径的默认含义不变。                                                                                                                                                 |
| 5 | **纯力步延迟设备状态回读**                       | 移除逐步主机 `cudaStreamSynchronize()`；能量/virial 输出、首末回执与销毁点仍保留数值错误检查。任何回执的延迟步数必须全部闭合。                                                                                   |

---

## 架构

```
 官方 GROMACS 2026.3 源码包（固定 SHA-256）
        │
        ├── source/gromacs2026p3_release/   ← 完整的 19 文件源码覆盖层
        ├── source/gromacs2026p3_release_plugin/ ← 8 个 CUDA 插件源文件
        ├── patches/                         ← 辅助补丁
        │
        └── gmx + libspiralesp.so + libspiralpairlist.so
                    ▲                  ▲
      ESP/PSWF 倒空间求解器        GPU 完整邻接表构建器
                    └────────┬─────────┘
                 GPU 非键（短程 ESP 多项式）
                 GPU PME / GPU update ── CPU bonded
```

仓库同时保留两条源码基线：

- **GROMACS 2026.3 移植版**（`source/gromacs2026p3_release/` +
  `source/gromacs2026p3_release_plugin/`，由
  [`tools/build_2026p3.py`](spiral_md/tools/build_2026p3.py) 构建）——当前五靶点权威基线。
- **历史 GROMACS-ESP 2026.0 派生分支**（`source/gromacs_overlay/` +
  `source/plugins/`，由 [`tools/build.py`](spiral_md/tools/build.py) 构建）——历史 FcRn 实验所用。

两个 ESP CUDA 动态库都不是通用插件 ABI：它们是固定上游的版本化派生翻译单元，每台新机器都必须从源码重建并重新验收。

---

## 运行效果

### 五靶点等误差基准（GROMACS 2026.3）

单卡 V100 PCIe 16 GB、单核 CPU、单 rank、2 fs 步长，GPU nonbonded/PME/update、CPU bonded。双方先通过同一带电减中性静电（力/能量/virial）三帧屏幕，再计时。
双方使用**各自独立鉴定、互不相同的 TPR**（原生 P4 / 288³、`ewald-rtol=1e-6`；Spiral SWF/ESP P6 / 72³、`ewald-rtol=1e-5`），每条臂以 stock–Spiral–Spiral–stock（ABBA）顺序各跑两次、每次 10,000 步。

| 体系 |  原子数 | 原生 ns/day | Spiral ns/day | Spiral / 原生 |
| ---- | ------: | ----------: | ------------: | ------------: |
| 1S3V |  33,420 |     126.081 |       189.411 |        1.502x |
| 3PTB |  31,578 |     128.449 |       203.352 |        1.583x |
| 1OF6 |  57,275 |      81.133 |       119.214 |        1.469x |
| 1HSG |  35,945 |     109.423 |       177.321 |        1.621x |
| 9NWY | 129,347 |      24.014 |        54.900 |        2.286x |

上表所示，Spiral-MD 与原生 GROMACS 相比，ns/day 提高倍数的几何平均值为 **1.66892x**（最低 1.46937x，1OF6）。从固定官方 2026.3 源码包加完整覆盖层干净重建后，15 帧静态屏幕全部再次通过，重跑五靶点 ABBA 几何平均 **1.68549x**（区间 1.481x–2.308x）；其中 14/15 帧通过更严格的 nominal virial 密度阈值（一帧 9NWY 为 `0.005179` 对阈值 `0.005 kJ mol⁻¹ nm⁻³`，该例外保持可见）。

### 历史 FcRn 100 ps NVE（旧 2026.0 派生分支）

同 GPU0/CPU0、50,000 步 NVE、单 V100：Spiral-MD **68.068 ns/day**，原生 GROMACS **28.219 ns/day**，比值 **2.412x**。该轨迹存在强烈的初始温度瞬变，只能作为吞吐与数值存活结论，**不能**宣称 FcRn 口袋平衡采样。90 ps 计时窗口内 GROMACS 记账 `PME GPU mesh` 84.190 s（73.7%）、`Neighbor search` 25.569 s（22.4%）；计时类别包含同步，不能解释为相互独立的 GPU kernel 之和。

### GPU 邻接表后续优化（2026.3 移植版，五靶点）

- 完整 GPU 最终构表开/关 ABBA：整步几何平均 **+12.48%**，5/5 靶点正向（保守对外数字）。
- 固定宽度 vs 动态位宽 bitonic 排序：在此基础上再 **+2.67%** 几何平均增量，5/5 靶点正向。动态排序实现见 [`experiments/esp_cuda_general/`](experiments/esp_cuda_general/README.md)。


---

## 支持边界

### 已验证

| 维度     | 覆盖范围                                                              |
| -------- | --------------------------------------------------------------------- |
| 体系     | 1S3V、3PTB、1OF6、1HSG、9NWY（31,578–129,347 原子）；1UOU 分量级检查 |
| 执行方式 | 单 rank、单 V100 PCIe 16 GB、单 OpenMP 线程、2 fs 步长                |
| 分工     | GPU nonbonded / PME / update，CPU bonded                              |
| 系综     | NVE / 短窗口 NPT 工程门槛（见 `configs/`）；长时间系综等价性未认证  |


---

## 仓库结构

```
├── README.md                       本文件（中文）
├── COPYING                         LGPL-2.1 许可证正文
├── .gitignore
├── spiral_md/                      自包含、哈希封闭的源码与移交包
│   ├── MANUAL_ZH.md / PROVENANCE_ZH.md / RESEARCH_ROADMAP_ZH.md
│   ├── manifest.json               发布包全文件 SHA-256 清单
│   ├── source/                     19 文件 2026.3 覆盖层、插件源码、2026.0 覆盖层
│   ├── patches/                    3 个基础补丁（CPU 短程 / solver / CUDA 短程）
│   ├── tools/                      check_release.py · verify_release.py · build.py · build_2026p3.py
│   ├── evidence/                   精选精度 / 吞吐 / 构建回执（不含轨迹）
│   ├── public/                     BENCHMARKS.md · NOTICE.md · RELEASE_NOTES.md · 公告
│   └── licenses/GROMACS-ESP-COPYING
├── experiments/esp_cuda_general/   通用 GPU 最终邻接表 CUDA 实现（动态排序）
├── patches/                        针对成熟 2026.3 源码的辅助补丁
└── configs/                        2026-10-15 跨类别实验的门控契约 JSON
```


---

## 构建

### 先决条件

Linux 主机：GCC（C++17）、CUDA **12.3**、CMake（≥ 3.28）、单精度 **FFTW 3.3.x**、`muparser`（旧上游路径需要）。已测构建环境使用 AVX2 与 CUDA `sm_70`（V100）。

### 校验包完整性

```sh
cd spiral_md
python3 tools/check_release.py        # 每个文件必须与 manifest.json 一致
```

### 主路径 —— GROMACS 2026.3 移植版（五靶点权威）

先获取官方 GROMACS 2026.3 源码包（SHA-256 `1094b7bbc6a3960223827114626657110b40096cdf9598a727935fc84ebf8aa0`），然后：

```sh
cd spiral_md
python3 tools/verify_release.py
python3 tools/build_2026p3.py --upstream-tar /path/to/gromacs-2026.3.tar.gz \
  --output /path/to/new-build \
  --cuda-root /usr/local/cuda-12.3 \
  --cmake /path/to/cmake-3.31/bin/cmake \
  --fftw-include /path/to/fftw/include \
  --fftw-library /path/to/fftw/lib/libfftw3f.so
```

`--prepare-only` 只校验源码包并组装精确源码覆盖层、不编译。脚本校验本包哈希，只写入新的输出目录，不修改上游压缩包；`prepare-receipt.json` 与 `build-receipt.json` 记录产物身份。构建成功或冒烟通过**不等于**物理正确 —— 每个新二进制都必须重新做数值与性能验收。

### 历史路径 —— GROMACS-ESP 2026.0 派生分支（FcRn 实验）

准备固定上游提交的干净 checkout 后：

```sh
cd spiral_md
python3 tools/build.py \
  --upstream /path/to/Ewald-Splitting-with-Prolates \
  --output /path/to/new-spiral-md-build \
  --cuda-root /usr/local/cuda-12.3 \
  --cmake /path/to/cmake \
  --fftw-include /path/to/fftw/include \
  --fftw-library /path/to/fftw/lib/libfftw3f.so
```

脚本验证上游提交与本包源码哈希，先应用三个基础补丁，再复制冻结覆盖层，编译两个 CUDA 库并构建 `gmx`。`--prepare-only` 只审计补丁应用、不编译。

---

## 运行

### 环境变量

所有实验路径均为显式开关。历史 FcRn 完整 PME/MD 基准路径：

```sh
SPIRAL_GPU_NATIVE=1
SPIRAL_GPU_SHORT_RANGE=1
SPIRAL_GPU_FAST_WRAP=1
SPIRAL_MD_GPU_FULL_LIST=1
SPIRAL_GPU_MD_EXPERIMENT=1
SPIRAL_GPU_FCRN_EXPERIMENT=1
SPIRAL_GPU_BENCHMARK_STEPS=50000
SPIRAL_GPU_NATIVE_DIR=/path/to/run-directory
SPIRAL_GPU_AUDIT_DIR=/path/to/run-directory
```

仅启用已通用化的 CUDA 短程核（系数从 TPR 的 PSWF 多项式读取；多项式阶数 ≤ 32，Coulomb/VDW 截断为正）：

```sh
SPIRAL_GPU_SHORT_RANGE=1
SPIRAL_GPU_SHORT_RANGE_GENERAL=1
```

2026.3 移植版的延迟设备状态回读：

```sh
SPIRAL_GPU_DEFER_READBACK=1
```

只有纯力步转为异步；标量步与生命周期边界仍然同步检查。回执中 `deferred_steps` 与 `checked_deferred_steps` 必须相等，否则该运行不得验收。

### 公平基准规则

对照测试必须使用同一物理 GPU/CPU、单 rank、单 OpenMP 线程、同一积分器与输出节奏，交叉轮换运行，确认进程确实落在指定 GPU，并留存 `mdrun` 日志、能量、末态、TPR 与二进制哈希。历史命令为：

```sh
gmx mdrun -nsteps 50000 -ntmpi 1 -ntomp 1 -nb gpu -pme gpu -bonded gpu \
  -update gpu -gpu_id 0 -pin off -notunepme -nstlist 20 -resetstep 5000
```

核心评价指标是**整步 ns/day**：不是单独的 FFT/kernel 时间，也不是八张卡同跑八条轨迹的合计吞吐。


---

## 验收门槛

- **静态误差门：** 按全体系 / 蛋白口袋 / 水 / 离子分组，静电力、静电能量与 force virial 相对 L2 不超过 `1e-4`（对照收敛参考），每体系三帧。
- **静态屏幕：** 历史与干净重建两轮均为 15/15 帧通过工程门槛；14/15 通过更严的 nominal virial 密度阈值（1 帧 9NWY 例外，见[运行效果](#运行效果)）。
- **延迟检查闭合：** 每个正式计时臂闭合 9,900/9,900 次延迟检查；发布轮另在五靶点各 50,000 步长时门中合计闭合 `247,500` 次。
- **保守短程力硬门：** 1UOU 双精度 analytical-Ewald 带电减中性 Richardson 梯度硬门（见 `spiral_md/MANUAL_ZH.md` §5）。
- **候选纪律：** 数值门槛失败的候选即使更快也直接淘汰；负结果（Estrin 多项式 −16.47%、融合坐标映射/权重 0.987x、spread/FFT CUDA Graph 无收益）全部留档。

以上是静态构型与短轨迹上的工程门槛，不证明轨迹同一性、平衡可观测量或对任意生物分子体系的适用性。

---

## 发展计划

- **近期目标：100 ns/day 单 V100 FcRn**（约为现有 1.47x、相对同卡原生 3.54x）：保持 116,766 原子体系、2 fs、单 rank/单线程、相同输出节奏与 `1e-4` 三帧门槛；至少在同一物理 GPU 完成交叉 A/B/A/B 的 50,000 步比较，报告逐次值、中位数、波动、GPU 归属与二进制/TPR 哈希。单 kernel 变快而整步不增、或门槛失效都不算数。
- **进阶目标：120 ns/day**：需要设备驻留数据流或 ESP 网格算法的实质重构，并在独立平衡输入上复测长期稳定性。
- **长期挑战：150 ns/day**：按当前计时分布相当于削减约 74% 的 PME 记账，需要新的粒子-网格并行数据布局与同步设计，而非局部调参。
- **科学目标独立于速度：** 准备真正平衡的 FcRn 输入，做多种子、较长轨迹，比较能量/温度、结合口袋几何与可观测量分布。

---

## 许可证与致谢

Spiral-MD 是研究项目，不是官方 GROMACS 发行版。GROMACS 派生文件保留原有版权与许可证头文件。GROMACS 派生修改与 Spiral-MD 原创贡献（含 CUDA 插件源码与构建工具）以 **GNU LGPL-2.1-or-later** 提供。正文见 [`COPYING`](COPYING) 与 [`spiral_md/licenses/GROMACS-ESP-COPYING`](spiral_md/licenses/GROMACS-ESP-COPYING)。权属细节见 [`spiral_md/public/NOTICE.md`](spiral_md/public/NOTICE.md)；源码与二进制身份记录 [`spiral_md/PROVENANCE_ZH.md`](spiral_md/PROVENANCE_ZH.md)。

固定上游：[`Ewald-Splitting-with-Prolates`](https://github.com/lu1and10/Ewald-Splitting-with-Prolates) 提交 `3a14fbb441cf06d7af50e03a6d9eb424915b7aff`。发表基于本代码的工作时，请致谢 GROMACS 与 GROMACS-ESP 作者，并引用 ESP 方法论文：

> Liang et al., *Accelerating Fast Ewald Summation with Prolates for Molecular Dynamics Simulations*, [arXiv:2505.09727](https://arxiv.org/abs/2505.09727)。

请勿将 Spiral-MD 描述为得到 GROMACS 或 GROMACS-ESP 团队背书或支持的产品。项目相关的支持与缺陷反馈请提交给 Spiral-MD 维护者（本仓库）。

---

## 申明边界

**引用本 README 任何数字之前请先读本节。**

- 这是研究原型。未认证任意靶点、任意硬件、长时间系综等价性、临床决策或商业生产。
- 所有加速比都是**同物理 V100 硬件上、通过同一误差包络后的配置级对比**，不是通用加速，也不是单 kernel 加速。
- 实测优势混合了算法、参数选择与 GPU 调度，未经独立消融不能全部归因于 ESP、小网格或延迟回读。
- 构建成功或通过冒烟测试**不等于**对新体系的物理正确性证明。
- 未经误差审计的候选数字（见[运行效果](#运行效果)）不得作为受支持声明引用。

---

## 参与贡献

欢迎以明确范围的补丁形式提交改进构建可复现性、正确性测试、误差门实现或 GPU 可移植性的贡献。提交性能改动前请先重跑数值门槛：更快但门槛失败的候选会被拒绝。较大改动请先开 issue 讨论。

---

## 免责声明

本软件为研究用途。未认证任意靶点、任意硬件、长时间系综等价性、临床决策或商业生产。使用者自担风险；每个新二进制与新体系都必须按上述门槛重新验收。
