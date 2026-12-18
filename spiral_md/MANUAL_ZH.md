# Spiral-MD 技术说明书

## 1. 定位与结构

Spiral-MD 当前是一条 GROMACS-ESP 派生的、以通用性和误差约束为优先级的
CUDA MD 研究路径。GROMACS 仍负责 TPR/拓扑、积分、键合、约束及大部分
调度。2026-10-07 的当前构建已完成五个可溶体系、15 个独立构象的误差门和
同卡 ABBA 性能矩阵。这里的改动是：

1. 短程 ESP 库仑能量多项式及其解析导数力，避免独立拟合力与能量失配；
2. p6/72³ PSWF-ESP 倒空间计算及 GPU 常驻接口；
3. GPU 端生成完整 pair list（含 exclusions），替换特定 CPU 构表路径；
4. 通过明确环境变量启用历史 FcRn 实验路径，不改变普通路径的默认含义。
5. 纯力步延迟设备状态回读，移除逐步主机 `cudaStreamSynchronize()`，同时在
   energy/virial、首末回执和销毁点保留数值错误检查。

`source/gromacs_overlay/` 是已经运行 100 ps 基准的最终翻译单元快照。
`source/gromacs2026p3_overlay/` 是当前五靶点构建使用的 2026.3 版本化覆盖层。
`source/plugins/esp/` 与 `source/plugins/pairlist/` 是两个 CUDA 动态库源码。
它们不是可直接链接到任意新版 GROMACS 的通用插件 ABI。所有源码哈希见
`manifest.json`，上游与二进制关系见 `PROVENANCE_ZH.md`；本包 `evidence/`
保留关键原始回执，完整实验历史仍在父仓库。

## 2. 支持边界

当前通用性能范围覆盖 1S3V、3PTB、1OF6、1HSG、9NWY，31,578 到 129,347
原子，单 rank、单 V100 PCIe 16GB、单 OpenMP 线程、2 fs 步长。运行分工为
GPU nonbonded/PME/update、CPU bonded。没有认证多 rank、三斜盒、FEP、
LJ-PME、长期系综量、H100/3090 或多 GPU 单体系的同等表现。

短程解析力另在 1UOU 上通过了双精度、单线程、CPU、强制 analytical-Ewald
的带电减中性有限差分门。它验证通用代码路径中的一个物理一致性缺陷已修复，
但还没有替代多构象、多靶点、完整轨迹的验收。

## 3. 构建

在 Linux/CUDA 主机上准备固定上游提交的**干净** checkout、GCC/C++17、
CUDA 12.3、CMake、单精度 FFTW 和上游 GROMACS-ESP 所需的 muparser。
已测构建环境使用 AVX2、CUDA `sm_70`。本包不自动下载上游，也不修改
提供的 checkout。先验证文件清单：

```sh
python3 tools/check_release.py
```

然后在本目录运行（路径按机器实际安装修改）：

```sh
python3 tools/build.py \
  --upstream /path/to/Ewald-Splitting-with-Prolates \
  --output /path/to/new-spiral-md-build \
  --cuda-root /usr/local/cuda-12.3 \
  --cmake /path/to/cmake \
  --fftw-include /path/to/fftw/include \
  --fftw-library /path/to/fftw/lib/libfftw3f.so
```

脚本验证上游提交与本包源码哈希，只创建新输出目录，先应用三个基础补丁，
再复制冻结覆盖层（含 `nbnxm/simd_coulomb_functions.h` 的保守短程力），
编译两个 CUDA 库并构建 `gmx`。若只审计补丁应用，使用
`--prepare-only`。产物在输出目录下；`prepare-receipt.json` 和
`build-receipt.json` 记录身份。该入口已于 2026-09-26 在 V100-4 用干净
上游 checkout 完成全量构建、动态库解析、`gmx --version` 和 20-step
FcRn GPU 烟测；见 `evidence/build/fresh-build-smoke-v1004.json`。
**尚未对新构建重跑三帧精度门槛和 50k-step 性能**。历史 100 ps 实测
二进制由分段重链接流程生成，身份参见 `PROVENANCE_ZH.md`。构建成功
不等于生产级物理正确。

## 4. 运行与公平基准

FcRn 原生/Spiral 两套 TPR 是根据同一体系、同一三帧静电工程门槛确定的，
不是互换的同一 TPR：原生 GPU PME 为 p4/288³、`rtol=1e-6`，Spiral-MD
为 ESP p6/72³、`rtol=1e-5`。在父仓库重现已有基准时，使用
`scripts/benchmark_spiral_md_v1008_50k.py` 与
`evidence/spiral-md-full-list-20260926/v1008-50k-v1/report.json`
核对 TPR/core 哈希、线程与 GPU 归属。脚本含原远端绝对路径，迁移机器时
必须参数化这些路径，不能原样运行并宣称复现。

Spiral 分支所需环境变量：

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

上面是历史 FcRn 完整 PME/MD 基准路径。只启用已通用化的 CUDA 短程核时，
使用独立开关，不再伪装成 FcRn 或复用 PME 审计状态：

```sh
SPIRAL_GPU_SHORT_RANGE=1
SPIRAL_GPU_SHORT_RANGE_GENERAL=1
```

该路径从 TPR 的 PSWF 能量多项式读取系数，要求多项式存在、阶数不超过 32，
且 Coulomb/VDW 截断为正；不再硬编码 `rcoulomb=rvdw=1 nm`。完整 ESP PME、
GPU 常驻及历史全构表实验仍有各自 guard，不能因短程核通过而自动解锁。

当前 2026.3 延迟回读路径还需要：

```sh
SPIRAL_GPU_DEFER_READBACK=1
```

该开关只允许纯力步异步回读状态；标量步和生命周期边界仍同步检查。回执中的
`deferred_steps` 与 `checked_deferred_steps` 必须相等，否则该运行不得验收。

对照测试必须同物理 GPU/CPU、单 rank、单 OpenMP 线程、同积分与输出节奏，
依次交叉运行，确认 PID 确实落在指定 GPU，并留存 `mdrun` 日志、能量、
末态、TPR 和二进制哈希。历史命令为 `-nsteps 50000 -ntmpi 1 -ntomp 1
-nb gpu -pme gpu -bonded gpu -update gpu -gpu_id 0 -pin off -notunepme
-nstlist 20 -resetstep 5000`，无连续坐标输出。主要指标是**整步 ns/day**，
不是单独 FFT/kernel 时间，也不是八张卡同时跑八条轨迹的合计吞吐。

## 5. 验收门槛与已知结果

- 冻结的 `em/10 ps/100 ps` 三帧，按全体系、蛋白/口袋、水、离子等分组
  的静电力相对 L2、静电能量与 force virial，均要求不超过 `1e-4`。
  这是工程上限，不代表两种算法误差逐项相等。
- 改动局部 CUDA 算子时，先做同坐标力/能量/virial 和差分检查，再做
  20-step 一致性、memcheck、长轨迹数值存活；错误或越界直接淘汰。
- 保守短程力硬门：1UOU 蛋白原子 97-y 的双精度 analytical-Ewald
  charged-minus-neutral Richardson 梯度为 `-489.6708129552`，旧独立拟合力
  的残差为 `-2.1696e-3`，解析导数力残差为 `2.5411e-6 kJ mol^-1 nm^-1`；
  两版 10 个扰动/中心状态的全部能量项逐帧一致。证据见
  `evidence/accuracy/conservative-short-force-gradient-report.json`。
- CUDA 接通门：在同一 1UOU 帧上，旧力/解析导数力各做两次 charged/neutral
  GPU 非键、CPU PME 重算。新 GPU 力相对已验证 CPU 解析导数力的非水相对
  L2 最差为 `5.7494e-6`；新旧 GPU 非水力 L2 至少相差
  `2318.562 kJ/mol/nm`。单次能量 A/B 受 GPU 归约非确定性影响，故用两次
  同二进制重复区间验收；每个能量项的新旧区间均重叠，最大可辨别间隔为 0。
  见 `evidence/accuracy/gpu-conservative-repeat-envelope-report.json`。
- 100 ps 的 V100 单卡结果：Spiral **68.068 ns/day**，原生
  **28.219 ns/day**，比值 **2.412x**；两条轨迹均无 LINCS warning。
- 八卡交叉、每卡独立 10 ps：Spiral 中位 **65.826 ns/day**，原生
  **28.0595 ns/day**，同卡配对中位 **2.345x**；不是一条轨迹八卡加速。
- 同核只切换 GPU 完整构表的 ABBA，中位比值 **1.261x**。
- GROMACS 2026.3 五靶点等误差 ABBA：Spiral/stock 几何平均
  **1.66892x**，单靶点范围 **1.46937x--2.28621x**。五个靶点双方各有
  三个独立静态误差构象；正式 Spiral 臂的延迟状态检查全部闭合。
- 五靶点各自完成 50,000-step 长时门，总计 `247,500` 个延迟状态全部回收；
  该轮只授权数值存活与状态环闭合，不另行授权性能倍率。

可独立检查的核心数据为
`evidence/throughput/v1008-50k-v1/report.json`、
`evidence/throughput/v1008-crossed-v4-report.json`、
`evidence/throughput/v1008-same-core-abba-v1-report.json`；
当前五靶点汇总为
`evidence/throughput/gmx2026p3-five-target-deferred-summary.json`；
50k 长时门为
`evidence/throughput/gmx2026p3-five-target-long50k-summary.json`；
静态精度筛选的原始回执在 `evidence/accuracy/`。后者来自前置候选验收，
**不应误称为对新重建二进制的重新验收**；每次发布新二进制都须重跑。

详见父仓库 `docs/FCRN_V1008_100PS_NVE_20260926_ZH.md`、
`docs/FCRN_V1008_SPIRAL_MD_BENCHMARK_20260926_ZH.md` 与
`docs/FCRN_V1008_SAME_CORE_ABBA_20260926_ZH.md`。融合 map 与局部 CUDA
Graph 尝试没有整步收益，保持非默认且不计入上述冻结基准。

## 6. 故障判断

- 上游提交或清单哈希不匹配：停止构建，先核对输入身份。
- `git apply` 失败：不要强行调整上下文；检查是否拿错上游提交或已有修改。
- CUDA/FFTW/muparser 动态库找不到：用 `ldd` 核对实际链接路径，再配置
  运行时 `LD_LIBRARY_PATH`；不要用别的版本静默替换。
- 实验 guard 拒绝非 FcRn、非预期 step 数或盒形：这是当前支持边界，
  不要通过环境变量伪造通过；应扩展代码和测试。
- ns/day 变快但门槛失效：拒绝候选，保留失败回执，不更新对外性能结论。
