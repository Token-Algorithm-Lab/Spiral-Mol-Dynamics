# Spiral-MD 源码与权属边界

初始冻结日：2026-09-26；短程保守力更新日：2026-10-02；GROMACS 2026.3
端口与五靶点性能更新日：2026-10-07。上游为 [GROMACS-ESP fork](https://github.com/lu1and10/Ewald-Splitting-with-Prolates)，固定提交
`3a14fbb441cf06d7af50e03a6d9eb424915b7aff`。它本身是 GROMACS 派生代码；
Spiral-MD 是在其上开发的通用化 CUDA 研究分支，不是官方 GROMACS，也不是
从零实现的独立积分引擎。`licenses/GROMACS-ESP-COPYING` 保留上游 LGPL-2.1
许可证正文；继续移交或发布时应保留各源文件版权声明并核查第三方依赖许可。

## 本次冻结选择

| 组件 | 取自 V100-4 构建目录 | 关键 SHA-256 |
| --- | --- | --- |
| PME `pme.cpp`, `pme_gpu.cpp` 和配套头文件 | `spiral-md-long50k-20260926/src/` | `16b5247b...`, `79f73c4a...` |
| PME `pme_gpu_internal.cpp`, `pme_spread.cpp` | `esp-native-resident-p6-hostweights-20260925-v1/` | `556cedc2...`, `087be496...` |
| GPU 构表 `pairlist.cpp`, `nbnxm_gpu_data_mgmt.cpp`, 接口头 | `spiral-md-full-list-runtime-20260926/src/` | `a2c8e39a...`, `068d1b80...` |
| ESP CUDA plugin 源码 | `spiral-md-realfft-20260926/` | `reciprocal.cu` 为 `db56ce2b...` |
| 构表 CUDA plugin 源码 | `spiral-md-final-list-20260926/` | `spiral_pairlist_runtime.cu` 为 `ad33f4cd...` |
| 保守短程力 `simd_coulomb_functions.h` | `conservative-short-double-20261002-a/` | 源文件为 `d6f68662...` |

以上前缀仅用于阅读；`manifest.json` 保存全部源码文件的完整 SHA-256。
用于短程 ESP 与 CPU solver 的三个基础补丁也在其中。`spiral_esp_short.cuh`
由同次本地实验源码复制，和冻结的短程补丁共同参与构建。冻结时逐文件核对
了远端关键翻译单元 SHA-256；旧的 `experiments/esp_cuda/reciprocal.cu` 与
`resident_solver_impl.cuh` 不是此次 100 ps 二进制所用版本。

2026-10-02 的保守短程力只改变 analytical-Ewald 力的求值方式：力由现有
单项式能量的解析导数计算，能量求值器不变。V100-4 上的双精度 1UOU
有限差分 A/B 中，旧力和新力的能量逐帧完全相同；选定蛋白分量的能量-力
残差从 `-2.1696e-3` 降至 `2.5411e-6 kJ mol^-1 nm^-1`。完整报告与输入身份
分别为 `evidence/accuracy/conservative-short-force-gradient-report.json` 和
`evidence/accuracy/conservative-short-force-gradient-inputs.json`。该结果授权
将源码纳入构建资产，不授权沿用旧吞吐结论，也不构成多靶点生产认证。

同日 CUDA 两个非键力调用也改为从 `spiralEspEnergy` 同步计算
`uP'(u)-P(u)`；能量调用保持原样。短程启用 guard 从 FcRn/PME 审计状态中
拆出，改为显式 `SPIRAL_GPU_SHORT_RANGE_GENERAL=1`，并删除 1 nm 截断硬编码。
隔离 V100-4 mixed-precision 构建的 `libgromacs.so.11` 为
`f04380a0...`；它基于此前 fixed-count CUDA 源码树验证兼容性，不是本包从
固定上游的全新重建，边界见 `evidence/build/conservative-gpu-v1004-build.json`。
两轮 1UOU GPU A/B 的最终重复包络报告为
`evidence/accuracy/gpu-conservative-repeat-envelope-report.json`。它证明 CUDA
路径接通并与 CPU 保守力一致，不证明多靶点动力学或既有吞吐保持不变。

## 二进制与实测的关联

100 ps FcRn 运行的 `libgromacs.so.11` SHA-256 为
`1142a3fbaf86be64b9b3ede655bfb2751e74f6299ec2caec1237fd43f94e78ae`；
上一个 5000-step core 为
`60488762d4acf24311bfeb565de9ad1d8bf8729e313143038c043951a6d323fa`。
两者仅因 50k step guard 重新编译了 `pme.cpp`、`pme_gpu.cpp`；
50k 的构建回执在父仓库
`evidence/spiral-md-full-list-20260926/v1004-long50k-build-receipt.json`。
所链接 `libspiralesp.so` 为
`013fe85aa9ca24941e9a27d6b5f27401647d51f45bd873de6a8a15586717e7a5`，
`libspiralpairlist.so` 为
`e77418bea68c4b9b9995f205fad79e9426f3aeca5ed5be5693a47925c651fe7f`。
新机器从源码重建通常不会逐位获得这些二进制哈希，必须重新做数值和性能验收。
本包 `evidence/build/fresh-build-smoke-v1004.json` 记录了一次独立目录的
干净构建和 20-step 运行，验证程序能编译、链接并启用目标路径；该新库的
SHA-256 为 `c11ad8a9c9e8dc7ab4d2ccfc27f747fb40b3e4ff4bc7a17bed7db468c9a656cf`，
与历史 100 ps 库不同，不能沿用其精度和吞吐收据。

原生比较对象是 **GROMACS 2026.3**，而 Spiral-MD 的底座是
**GROMACS-ESP 2026.0 派生版本**。2.412x 是两套同硬件、同线程、已过同一
静态精度工程门槛的 FcRn 配置的端到端比较；不是单独 ESP 算子的因果增益，
也不等于生产轨迹等价。

## GROMACS 2026.3 当前构建

版本化源码位于 `source/gromacs2026p3_overlay/`。V100-4 实测构建身份为：

- `gmx`：`a9175d259054638610b1376e606b361379b4c39d2fdd8491a3552fed35fcf6ad`；
- `libgromacs.so.11`：`cfe96b91009500bbb9141dda5498ec1bf665550f9f78bb2dfb4eefd6f4a39e66`；
- ESP plugin：`fa27b212b9543ce0d0b9f8863b6c58c3dfc69d4cbc1e04050471dffe23cc80e7`。

该构建用显式 `SPIRAL_GPU_DEFER_READBACK=1` 将纯力步设备状态检查移入 8 槽
pinned-memory 环。五靶点每个正式候选臂均记录 9,900 个延迟步和 9,900 个已
检查步。完整 ABBA 原件在父仓库，紧凑、带哈希的发布权威为
`evidence/throughput/gmx2026p3-five-target-deferred-summary.json`。

五靶点几何平均 `1.66892x` 是双方分别通过同一误差包络后的端到端比较；
不是同 TPR 比较，也不能外推到未验证硬件、长时间系综或多 GPU 单体系。
同一构建随后完成五靶点各 50,000-step 长时门，总计 `247,500` 个延迟状态
全部回收；紧凑回执为
`evidence/throughput/gmx2026p3-five-target-long50k-summary.json`。
