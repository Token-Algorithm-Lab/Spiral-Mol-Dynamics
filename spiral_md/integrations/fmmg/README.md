# Spiral MD 的 FMMG MCP 接入

Spiral-MD 作为 FMMG 的一个服务端 Skill 和 MCP 工具提供，不是让用户通过 SSH
执行脚本。客户端理解研究目的并解释结果，服务端负责输入核验、算力排队、执行和交付。
分子生成后的候选编号、靶点档案和坐标来源保持连续，MD 结果可以回到同一研究任务。

## 已实现能力

| 入口 | 实现范围 |
|---|---|
| 客户端 Skill `$spiral-md` | 自然语言任务路由；读取实时接口契约；解释结果与研究限制 |
| MCP 工具 `spiral_md` | `describe`、`preflight`、`simulate`、`analyze`、`status` |
| 执行适配器 | 复用 FMMG 的任务账本、GPU 队列、幂等请求、campaign 和文件交付 |
| 运行配置 | 管理员登记可执行文件、实际链接的 libgromacs 和插件及哈希；不允许客户端传 shell 命令 |
| 模拟回执 | TPR 原子数、PME 阶数与网格、积分设置、步数、native 调用完成证据、能量有限性和输入来源 |
| 轨迹分析 | 周期边界处理、对齐后 RMSD、逐选中原子的 RMSF、采样覆盖和限制说明 |

MD 作业使用现有 GPU broker 的独占模式：不会与已登记的生成任务同卡并发。
只有 `simulate` 占用 GPU；预检和分析在 CPU。生成任务原有共享策略不变。
设备记录是调度分配和进程启动掩码证据，回执不把它冒充为独立硬件 profiler 的测量。

## 输入与科学边界

第一版从已准备的 TPR 和准备清单开始。靶点档案和生成 SDF 并不足以证明配体参数、
质子化、溶剂化、膜环境和热平衡已经正确完成。准备清单保存这些来源，TPR 哈希及其
实际数值设置由引擎检查；这不等于独立验证全部化学准备。

接口不改写步长、网格、约束或压力耦合来迁就 GPU，也不在 native 失败后悄悄换引擎。
当前公开 2026.3 构建的 native guard 最多接受 50,000 步；2 fs 时对应 0.1 ns。
10 ns 应登记另一个已经验证支持该长度的生产构建，不能仅提高配置里的上限。
此适配器目前只实现本机单 GPU，不提供 H100 Slurm、远程 V100 路由或多卡执行。

MDAnalysis 2.7 不支持实测 TPR 的 tpx 137 格式。分析因此使用模拟引擎自己的
`editconf` 读取 TPR、`trjconv -pbc whole` 完整化分子，再由 MDAnalysis 读取 GRO/XTC。
所有帧先经 NoJump 连续化再抽样和对齐，不直接用未处理的包装坐标计算 RMSF。
GRO 不保留全部 TPR 元数据，不能据此分析力场参数、原子电荷或链标识。
独立片段保持初始周期映像关系；多聚体需要核查初始完整化结果。

当前分析不是口袋体积、结合自由能、亲和力或动力学收敛判定。专门的 FcRn 口袋分析
是下一项科学能力，不混入基础结构指标的名称里。

## 源码与部署

Skill 源码：`spiral_md/skills/spiral-md/`。
服务端适配器和安装器：本目录的 `md_adapter.py`、`install.py`。
接入基线是 3090 上 FMMG 提交 `182f9044fc0412476f3c3fd04d584af9f65a25be`。
安装器保留既有登记项，只新增一个 Skill、两个执行分发入口和三个资源调度入口。
它拒绝不兼容的代码形状或不同的既有 MD 文件，不自动重启服务，也不更改线上白名单。

先在 FMMG 的待发布 checkout 检查，再显式应用：

```bash
python integrations/fmmg/install.py --repository /path/to/fmmg-checkout
python integrations/fmmg/install.py --repository /path/to/fmmg-checkout --apply
```

安装包目录需保留 `integrations/fmmg/` 与 `skills/spiral-md/` 的相对布局。
管理员把 `profiles.example.json` 的路径和哈希替换为实测值后启用 profile，并配置：

```text
FMMG_MD_PROFILES=/etc/spiral-fmmg/md-engine-profiles.json
FMMG_MD_PYTHON=/path/to/python-with-MDAnalysis-numpy-scipy
FMMG_GPU_DEVICES=<gateway-owned-device-indices>
```

按现有发布流程给执行白名单增加 `spiral-md:preflight`、`spiral-md:simulate`、
`spiral-md:analyze`，保留所有既有项。原网关的库存测试把技能数写死为 10，接入后
应更新为 11。完成新 profile 的真实模拟和轨迹交付冒烟后，再发布并刷新客户端工具发现。

用户侧流程：

```text
靶点和候选分子
  -> 已准备体系与来源清单
  -> Spiral-MD 预检和试运行计划
  -> 用户要求的模拟
  -> 轨迹与质检交付
  -> 动态结构分析及研究解释
```

## 本轮验证

43 项单元测试通过，覆盖数值契约、误报控制、接口参数、原生完成证据、
GPU 独占预留、生成调度保留和重复安装。Skill 通过官方 `quick_validate.py`。

3090 隔离网关的真实 JSON-RPC 测试通过：11 Skills、23 tools，能发现 `spiral_md`、
读取在线契约和文档、建立不派发计算的计划，并通过正式 worker 完成 FcRn TPR 的
CPU 预检、查询状态、读取交付清单。关闭轨迹输出的性能 TPR 被拒绝用于模拟研究。
证据见 `mcp-receipt.json`，不是线上发布回执。

合成刚体轨迹含旋转、平移、周期边界穿越和 stride=2；RMSD/RMSF 残差约
`6e-6`/`5e-6` angstrom。真实 FcRn TPR 经原引擎转换后，MDAnalysis 正确读到
116,766 个原子。证据见 `analysis-receipt.json`；合成测试不是 MD 性能或物理准确性证明。

3090 接入候选保存在 `/root/spiral-md-mcp-integration-20261012/`。
本轮没有改动线上 FMMG checkout、重启服务或派发 GPU 模拟。
上线前仍需完成一个登记生产 profile 的真实模拟与分析端到端测试。
