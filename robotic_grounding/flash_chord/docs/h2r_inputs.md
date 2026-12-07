# h2r_bench 工作流：Sharpa Wave

`flash_chord.h2r` 的唯一输入是一个 h2r_bench **task 目录**（suite v0.1 的 `h2r-task-v1` 或 suite v0.4 的 `h2r-task-v2`，独立打包或位于 suite 内）。它包含一个 demo、一个 robot 及两者装配后的完整物理模型。方法侧据此生成原生 MANO 关节坐标系、接触、Sharpa IK 和 FlashCHORD 参考。Bench 无需安装本方法的训练依赖。

task 由 h2r_bench 加载器 `h2r_io`（包 `h2r-io`，`tool.uv.sources` 钉在 tag `h2r-io-v0.2.0`，三个环境 `.venv`、`.venv-loader`、`.venv-ik` 装同一版本）读取；它读取两种 task 格式。四个数据集（ARCTIC、OakInk2、HOT3D、TACO）的 task 格式相同，本方法没有按数据集区分结构的代码。

`scripts/train_flash_sac.py` 默认选择 `h2r_sharpa_flash_sac`，同时保留显式 `experiment=sharpa_flash_sac` 原生 Sharpa 对照入口。H2R 的训练、续训、诊断与 viewer 严格校验封存输入；原生入口消费普通 ManoSharpaData Parquet 及其物体／支撑资产，不接受混用的 H2R 机器人或动作配置。Dexmate、G1 和 PPO 入口未恢复。

原生 Sharpa 配方、双手 URDF、引用网格和 embodiment 来自上游 v0.4.0（`8c778f90`），仅为 Newton 1.5 调整 builder target 的坐标布局。它保留 ball 腕、20 Hz／5 子步、0.5× 播放和原生 settling，供场景与控制诊断；本 fork 的共享 replay／optimizer 数值保护仍存在，不能据此宣称训练算法与上游完全等价。数据资产需另行提供并展开 Git LFS。原生调用示例为 `python scripts/train_flash_sac.py experiment=sharpa_flash_sac "task.parquet='/path/to/native.parquet'"`；路径含 `=` 时保留内层引号。上游 `sample_object_vertices` 仅支持可见 mesh，primitive-only `synthbox` 可训练，但诊断评估导出会明确失败；此既有限制保留。

| 入口 | 职责 |
| --- | --- |
| `python -m flash_chord.h2r.prepare` | task 目录 → 方法特征、IK、封存参考 |
| `scripts/train_flash_sac.py` | H2R 或显式原生 Sharpa 配方训练，使用 Newton／MuJoCo-Warp |
| `scripts/evaluate_policy.py`、`scripts/view_policy.py` | 原生环境诊断与可视化 |
| `scripts/debug/view_robot.py`、`view_scene.py` | `--binding` 指定封存包，显示任务机器人／完整场景 |
| `scripts/debug/replay.py` | H2R 参考回放，默认零残差、VOC=0；Viser 支持运动学参考预览 |
| `python -m flash_chord.h2r.select_initial_hand` | 从最终 checkpoint 筛选具名首帧手型，写入同目录部署文件 |
| `python -m flash_chord.h2r.evaluation` | 提交已选机器人初态，通过 socket（`h2r-evaluation-v2`）接收 bench 状态并提交控制目标 |
| `python -m flash_chord.h2r.method_rollout` | 从相同部署初态生成方法内物理轨迹，供 bench 导入计分 |

正式共同 rollout 与指标由 bench 执行。准备产物、训练输出和检查记录放在代码目录外；不要删除 checkpoint 仍引用的 prepared 目录或修改其中的封存文件。

## 支持的任务结构

结构全部来自 task，不依赖数据集名称：

| 内容 | 来源 | 方法侧处理 |
| --- | --- | --- |
| 参与手 | `task.hand_sides`，机器人包只含这些手 | 准备、参考、动作、观测、接触和奖励只覆盖参与手；单手任务的策略维度相应减半。配置中的手列表保持原生顺序，加载 binding 时按参与手筛选 |
| 机器人 | `robot.name`、`robot.hands` 与 `semantics.json` | `vw_free_sharpa_wave`：机器人包总含两只手，每只手的腕是自由关节（单位 `pose_wxyz`，控制 `pose`），由 semantics 的 `pose_servos` 驱动，掌即腕 body。腕关节、手指关节、腕 body 和伺服增益取自 semantics；不按关节数量判断。原生 IK 和手部碰撞 link 只有 Sharpa Wave 实现，其他 `robot.name` 明确拒绝 |
| 不参与的手 | 机器人有而 `task.hand_sides` 没有的手 | 停放在世界位姿 `(0, 0, 3)`、单位姿态（`IDLE_WRIST_POSE`），手指取 0 并裁到限位；参考中保持不变，部署时其腕目标恒为该位姿、手指目标恒为参考值。它不进入策略、观测和奖励 |
| 交互物体 | `task.demo.objects` | 任意数量的物体；每个物体有一个自由根、任意数量的部件和铰链。每个物体对应一个原生 `ObjectAssetSpec`／`ObjectBinding`，铰链按物体及其关节的顺序占参考的 articulation 列 |
| 物体关节 | 封存场景的轴、限位、刚度、`springref`、阻尼、摩擦 | 随 MJCF 导入并逐项核对；原生虚拟物体控制对每个铰链附加同一辅助驱动（`kp=50, kd=2, effort_limit=50`，上游关节物体默认值），其强度随 VOC 缩放，VOC=0 时为零 |
| 静态环境 | `task.demo.environment`：桌面、额外盒状支撑、固定 mesh | 全部保留原世界位姿，合并到一个固定于 world 的 `support` body（原生场景只绑定一个支撑组件）；平面（v0.1 场景的地面）仍是 world 几何体，放在 `support` 之后（Newton 只把平面挂在 world 上），同属支撑组件。不进入观测、奖励或接触特征 |

已在真实数据上走通的结构（2026-11-15，各 2,048,000 步的短训练）：单个刚体（HOT3D）、两个刚体（OakInk2、TACO 的工具与目标）、带铰链的双部件物体（ARCTIC）、带铰链的工具加刚体及两个固定 mesh、仅右手（OakInk2 夹子）。走通指准备、短训练、导出和 MuJoCo `sim` 共同评估链路可运行，不代表任务成功；其中 TACO 一例在默认穿透阈值下以 `initial_collision` 结束，见[训练初始化与部署初始化](#训练初始化与部署初始化)。带额外盒状支撑的 HOT3D task 只走到准备与训练场景的建立和核对。

**原生限制（明确拒绝，不做回退）**：

- 交互物体的根固定在 world 上：原生 reset 与虚拟物体控制都作用在自由根的 7 个坐标上。
- `robot.name` 不是 `vw_free_sharpa_wave`，或腕不是由位姿控制的自由关节。
- 数据集没有列出的 IK 缩放（见[数据集缩放](#数据集缩放)）。

## IK

每只参与手逐帧求解。frame task（腕、MCP、指尖的位置与姿态）、各项权重、求解器 `daqp`、每帧最多 100 次迭代、200 Hz 求解步长、收敛阈值 `1e-6` 和 `use_relative_frames=false` 与上游 `SharpaHandKinematics` 相同。以下三处是本适配的改动（[ik.py](../src/flash_chord/h2r/ik.py)、[ik_solver.py](../src/flash_chord/h2r/ik_solver.py)），不属于上游配方：

| 项 | 上游 | 本适配 |
| --- | --- | --- |
| 掌的参数化 | free-flyer，解出掌位姿后再换算到机器人的腕 | IK 模型把 task 机器人的自由腕换成串联链：沿世界轴的三个平移（起点为腕 carriage 在模型中的位置），再绕 X、Y、Z 转动（R = Rx Ry Rz）。链坐标与手指一起作为 QP 变量；解出后以 FK 读回的掌位姿作为自由腕的世界位姿。链只参数化 IK，不进入物理模型 |
| 帧间项 | 无，仅以上一帧的解为初值 | 对全部关节加 posture task（`ik_joint_damping = 0.03`），目标为上一帧的解 |
| 首帧初值 | MANO 腕系（ARCTIC 另带固定偏置），手指为零 | 掌 frame task 自身的目标换算成链坐标（取 `|pitch| ≤ π/2` 的分支），手指取限位中点 |

链的三个转动坐标在求解时不带限位：自由腕没有转动限位，限位若留在 QP 内，绕到限位的坐标会停在那里，掌不再跟随目标。输出的腕四元数逐帧取与上一帧同号。准备时以 Pinocchio、IK 链模型和 task 机器人（自由腕设为链的位姿）三者的 FK 互相核对。手指关节的限位仍在 QP 内。

上游求解器只增加一个默认为空的 `extra_tasks` 参数（`robotic_grounding/retarget/hand_kinematics.py`），原有调用的行为不变。物体与静态环境不进入 IK，与上游相同。

在 suite `261123-1025-h2r-v1-mj4` 的 50 个任务（89 只手）上与此前 free-flyer 的参考对照（同一份 `features.npz`）：各 frame task 的误差持平（指尖平均 11.0 → 11.1 mm，掌姿态平均 4.0° → 4.0°）；手指关节单帧跳变超过 0.5 rad 的帧由 745 个降到 11 个，腕转动关节由 74 个降到 12 个；每帧平均迭代数由 44 降到 14。这只核对了运动学参考，这份参考尚未用于训练。上表结果来自此前带铰链腕关节链的机器人（v4）；v5 的 IK 链与其相同，在已核对的 v0.1 任务上手指参考与 v4 一致到 2e-6 rad、掌姿态相同，掌位置只差 v0.1 场景整体的平移。

### 数据集缩放

方法只在 IK 上按数据集选择 `mano_to_robot_scale`，取自上游各数据集的 Sharpa 重定向入口（`robotic_grounding/scripts/retarget/<dataset>_to_sharpa.py`）。支持的数据集逐一列出；未列出的数据集直接报错，没有默认值。

| 数据集 | `mano_to_robot_scale` | 上游入口 |
| --- | --- | --- |
| ARCTIC | 1.0 | `arctic_to_sharpa.py` |
| OakInk2 | 1.2 | `oakink2_to_sharpa.py` |
| HOT3D | 1.2 | `hot3d_to_sharpa.py` |
| TACO | 1.2 | `taco_to_sharpa.py` |
| DexterHand | 1.2 | 无专用入口；取上游各 Sharpa 入口的通用默认值（九个入口中七个为 1.2） |

`mano_to_robot_scale` 缩放相对腕部的人手目标，不缩放物体或计分轨迹。上游各入口的腕初值偏置不再使用：首帧从掌目标出发。实际设置写入 `checks/ik.json` 与 binding；seal 拒绝与当前配方不一致的 IK 结果。

## MANO

task 的 MANO 只有一种约定（`h2r-mano-v1`）：`mano_quat` 的第 0 个是腕在世界系中的旋转，其余 15 个是相对父关节的绝对旋转（平直平均手、无 PCA），`mano_trans` 是腕关节位置。demo 已给出解码后的关节与表面，方法直接使用，不重新解码几何：

- 关节位置取 demo 的 16 个 MANO 关节；指尖保留原生定义（manotorch 的顶点 745、317、444／445、556、673），从 demo 的同一表面取点。它与 bench 的指尖顶点不同，差值单独记录在 `checks/mano.json`。
- 接触标签用 demo 的手部顶点与原生封闭网格面片计算，物体表面按 `part_order` 逐部件采样（第 `i` 个部件 seed 为 `1+i`）。
- 原生 IK 需要 manotorch `AxisLayerFK` 的解剖学关节坐标系，bench 的解码不提供。这一项仍用方法原生的 MANO 层从 `mano_quat` 计算；它只依赖旋转，与形状无关。
- 为确认原生层与 demo 对同一组参数的解读一致，准备阶段比较两者的关节与表面（阈值 0.1 mm）。`left_shapedirs_x_mirrored` 为真时，比较前对原生左手形状基的 x 分量做同样的镜像。

MANO 模型只读取，不复制到方法产物中；其 hash 须与 demo 记录一致。

## 准备与运行

在 `robotic_grounding/flash_chord` 目录执行。以下解释器路径对应 h2r 开发容器；也可以指定具备相应依赖的独立环境。

```bash
export PYTHONPATH="$PWD/src:$PWD/../source/robotic_grounding"
FLASH_PY=/opt/flashchord/venv/bin/python
LOADER_PY=/opt/h2r/v2d-loader/bin/python
IK_PY=/opt/h2r/v2d-preprocess/bin/python

# TASK 是一个 task 目录；PREPARED 是新的输出目录。
"$FLASH_PY" -m flash_chord.h2r.prepare prepare \
  --task "$TASK" \
  --output "$PREPARED" \
  --mano-root /datasets/mano \
  --loader-python "$LOADER_PY" \
  --ik-python "$IK_PY" \
  --device cpu
```

处理整个 suite 时按分发顺序逐个 task 准备，例如 `h2r-bench list-suite "$SUITE" | while IFS=$'\t' read -r CASE TASK; do ...; done`。

准备入口拒绝覆盖已有输出目录；失败时保留中间产物供诊断。`features`、`ik`、`seal` 子阶段可以通过 `--output` 显式重跑，`features` 还需要 `--mano-root`。每个阶段结束时（含失败）向 `preparation_timing.jsonl` 追加一行墙钟记录（`assets`、`features`、`ik`、`seal` 及整个 `prepare`）；重跑的子阶段同样追加。只有全部阶段成功后生成的 `h2r_binding.json` 才是训练输入。不要把 `processed.parquet` 单独传给原生配方。

`features` 在 CPU 上固定使用单个 torch 线程：逐帧计算只有少量小张量运算，torch 默认按核数开线程时调度开销远大于计算，多个准备并行时还会争抢 CPU。单线程与默认线程的 `features.npz` 逐字节相同（TACO `seq_20231002_063` 上核对），该阶段由 129 s 降为约 10 s；多个 task 可各自单进程并行准备。上游 loader 默认在 `cuda:0` 计算这些特征，这里的 loader 环境只有 CPU 版 torch。

```bash
# 使用完整 H2R 配方；TRAIN_OUTPUT 指向新的外部输出目录。
"$FLASH_PY" scripts/train_flash_sac.py \
  experiment=h2r_sharpa_flash_sac \
  "task.parquet='$PREPARED/h2r_binding.json'" \
  logging.mode=disabled \
  output_dir="$TRAIN_OUTPUT"

# CHECKPOINT 指向已保存的 policy_*.safetensors。
"$FLASH_PY" scripts/evaluate_policy.py \
  evaluation.checkpoint="$CHECKPOINT" \
  evaluation.world_count=2 \
  evaluation.metrics_output="$TRAIN_OUTPUT/readback.json" \
  logging.mode=disabled

"$FLASH_PY" scripts/view_policy.py \
  evaluation.checkpoint="$CHECKPOINT" \
  viewer.backend=viser markers.enabled=false
```

`task.parquet` 沿用原生字段名，值必须是 `h2r_binding.json`。默认（正式）配方为 4096 个 world、250,003,456 个 environment step。只为检查链路的短训练须显式覆盖预算，例如 `scene.world_count=512 training.total_environment_steps=2048000 training.replay.capacity=1048576 training.replay.minimum_size=102400 training.checkpoint.save_interval_environment_steps=2048000`；这些不是默认值，其 checkpoint 不能当作正式结果。

每次训练结束时（含失败）在 `output_dir` 的 `training_timing.jsonl` 追加一行：`setup_s`（配置、场景与环境构建，含 graph capture）、`training_s`（learner 初始化或恢复、编译、交互／更新循环与 checkpoint 写入），其中 `compile_s` 为编译、`loop_s` 为编译之后到结束；另记起止 environment step、world 数、设备与是否续训。续训追加新行。Python 导入与 Hydra 启动不在其中；共同的外部计时由 bench 的 `time-stage` 记录。

原生评估与 viewer 使用 checkpoint 中的配置重建方法环境，不代表 h2r 共同成绩。更改当前 YAML 不会更改旧 checkpoint 中的配置。

## 时钟

| 时钟 | 取值 | 归属 |
| --- | --- | --- |
| 参考 | task 的 `reference_hz`（当前 30 Hz）、1× 速度、完整时长 | task |
| 训练控制 | 20 Hz | 方法（`sim.fps`） |
| 训练物理 | 100 Hz（每控制步 5 个子步） | 方法（`sim.substeps`），训练模型显式使用自己的步长 |
| task 名义步长 | 1/300 s | task；训练不使用它 |
| 评估物理 | `hello["dt_s"]`（默认 300 Hz，评估可覆盖） | 评估 |
| 评估控制 | 方法在 `start` 中声明 `control_dt_s = 1/20 s` | 方法；每周期的 tick 数只由 `hello["dt_s"]` 换算（300 Hz 时为 15） |

参考与准备产物保持 task 的采样率。加载时复用原生位置／关节线性插值、姿态 SLERP 和接触最近邻采样，按 20 Hz 生成内部参考，并保留精确终点。若终点不落在控制网格上，最后一项是终点样本：例如 6.466667 s 的任务在 6.45 s 最后更新，300 Hz 评估时只再积分 5 个物理 tick。训练环境仍执行均匀控制步，终点样本位于其最后一项；方法内部诊断可能覆盖到 6.5 s，不得视为共同评估时间。`sample_times_s` 明确记录内部参考对应的源时间，checkpoint 同时记录这些采样时刻。

`sim.substeps=6`（20 Hz／120 Hz）与 `experiment=h2r_sharpa_flash_sac_30hz`（30 Hz／4 子步）是可显式选择的其他训练时钟；续训必须显式匹配 checkpoint 的策略频率及物理子步数。部署时控制周期始终取 checkpoint 的训练控制周期。

## 训练初始化与部署初始化

在训练完成并选定 checkpoint 后，运行 `python -m flash_chord.h2r.select_initial_hand --checkpoint "$CHECKPOINT" --prepared "$PREPARED"`。方法在第 0 帧固定腕部、物体、零速度和原始目标轨迹，执行确定性、无辅助的完整 rollout。默认在训练的手指缩放区间均匀取 256 个候选，按穿透可行性、原生成功和相对于原生阈值的最大跟踪误差选出 8 个，各复验 8 次。可行候选按复验成功率、复验平均误差和缩放系数排序。全部候选超出穿透限值时优先选择最小穿透。默认穿透限值 0.02 m，可用 `--max-penetration-m` 指定公开的任务初始化限值。每个候选的误差取各有效阈值通道在记录时域的最大归一化误差，非有限值按最差处理。

`<checkpoint_stem>.initial_hand.json` 与权重放在同目录，记录具名初态、所用 checkpoint、准备包和任务身份、最终候选及其复验结果。状态 `verified` 表示可行且复验至少成功一次，`best_effort` 表示可行但复验零成功，`least_penetration` 表示搜索范围内穿透最小的候选仍超限。两个 H2R 入口默认加载这个部署文件，共享同一份首帧机器人初态。缺失或错配会报错。原始 IK 对照可显式指定 `--initial-hand reference`；`--initial-hand auto` 保留旧版按文件是否存在选择的行为。

评估入口直接提交所选初态，bench 负责首帧可行性检查。若第 0 帧 IK 姿态与场景的穿透超过评估阈值，bench 以 `initial_collision` 在物理推进前结束该 episode。例如 TACO `seq_20230930_121` 的首帧 IK 中左手拇指远节与桌面穿透 20.6 mm，在默认 20 mm 阈值下两个 seed 都以 `initial_collision` 结束。

训练保留原生 reset，因此与评估初态不同：`ReferenceReset` 在随机参考帧打开部分手指，并保持参考至 `voc_decay_steps` 结束；策略、物理仿真和奖励仍正常运行。默认 `voc_decay_steps=20`、`voc_decay_mode=step`，准备期使用 VOC=1，即使课程的全局 VOC 已降为零。`reset_to_first_frame_probability` 只改变参考帧采样，不恢复完整参考手指姿态。原始 IK 评估使用的“第 0 帧、完整参考手指、零速度、无等待、无辅助”位于训练初态分布的边缘。这一差异按 benchmark 的决定保留，不为评估修改原生训练配方。

H2R 配方启用 `reset.skip_first_frame_settling=true`：先按原生规则采样参考帧和手指，若最终选中第 0 帧，则跳过整个准备期，从第一步使用当前课程 VOC 并推进参考；其他帧仍保留原生准备过程。自然抽到第 0 帧、首帧概率覆盖和 `always_reset_to_first_frame` 都遵循同一规则。此开关不改变随机数采样、手指姿态、首帧概率、奖励或训练预算。准备期仍配置为 20 个控制步，在默认 20 Hz 下为 1 秒。课程 VOC 尚未归零时，首帧仍有课程规定的辅助，不能将跳过准备期解释为所有阶段均无辅助。

默认课程为上游 `tracking_250m_mixed_reset`：VOC 日程不变，最后约 5000 万步将 `reset_to_first_frame_probability` 提高到 0.5。`skip_first_frame_settling` 的通用默认值为 false；当前 H2R 训练可显式设为 false 恢复上游 reset。原生诊断的 `sampled_settled` 模式显式关闭该开关，以保留它所请求的准备期。

`reset.immediate_first_frame_probability` 是另一项可选消融，会直接选择第 0 帧、恢复完整参考手指并跳过准备期；默认值为 0，也可通过同名课程字段设置。`curriculum=h2r_tracking_250m` 保留“末阶段全部使用精确首帧”消融，不是默认课程。该消融与“采样到首帧才跳过等待”不能混为同一配方。

训练误差比较的是一次物理推进后的状态与这次推进所保持的控制目标，且统计包含准备期、随机起点和失败后的新 episode。`evaluate_policy.py` 则包含初态，N 个参考采样只执行 N−1 次控制推进，按照各状态的真实参考时刻记录误差。两者均值不能直接当作同一个指标。比较训练与部署效果时，应另跑无辅助、无等待、无提前 reset 的完整轨迹，保留所有失败，并使用同一参考时间轴和计分规则。

## 文件与职责

| 输出 | 用途 |
| --- | --- |
| `task/` | task 的独立副本（`h2r_io.export_task`，`task_id` 不变），含 `demo/`、`robot/`、装配后的 `scene.xml`；不回写源目录 |
| `assets/robot.xml` | task 的机器人，显式写出 position actuator 的实际增益 |
| `assets/ik_<side>.xml` | task 机器人去掉另一只手后的单手模型，自由腕换成 IK 用的串联链 |
| `assets/scene.xml` | demo 场景：交互物体原样保留，静态环境合并到 `support` body，平面留作其后的 world 几何体 |
| `features.npz` | 原生 MANO 关节坐标系和实际计算的接触标签 |
| `processed.parquet` | 原生手位姿、手指、robot frames 和对象参考（只含参与手的列） |
| `robot_reference.npz` | 机器人 q 布局（`h2r_io.joint_layout`）的参考坐标：自由腕占 7 列（xyz、wxyz），不参与的手为停放位姿 |
| `checks/mano.json`、`checks/ik.json` | 人手几何核对、实际采样数、FK 和逐帧 IK 误差／迭代数 |
| `preparation_timing.jsonl` | 各准备阶段的墙钟与状态；诊断记录，不进入 binding 的 `files`，不影响 prepared 身份 |
| `h2r_binding.json` | 格式 `flashchord-h2r-v5`：`task_id`、`demo_id`、`robot_id`、数据集、参与手、时长、方法设置（含 IK 配方）及方法产物 hash |

`task/` 由自身的 `task_id` 封存，每次加载时经 `h2r_io` 校验 task、demo、robot 的全部文件；binding 的 `files` 覆盖其余方法产物。所有运行资源均在准备目录内，XML 和 Parquet 使用相对资源路径；移动整个目录后可以重新加载。修改任何文件都会被拒绝。

v5 对应 `vw_free_sharpa_wave`（自由腕、总含两只手），覆盖 suite v0.1 与 v0.4。v0.4 与 v0.1 对方法的差别都在 task 内：手指目标裁剪、接触摩擦、物体关节参数，由 binding 的 `robot_id`／`task_id` 区分，训练代码路径不变，因此不升格式。此前的格式（v4 及更早，针对带铰链腕关节的旧机器人或 human／robot bundle）的准备目录以及引用它们的 checkpoint 不被读取，加载时报 `Unsupported FlashCHORD preparation ...: prepare again from a task directory`。旧 checkpoint 与结果全部作废，须从 task 目录重新准备和训练。

调用链为 `h2r.prepare`（特征）与 `h2r.ik` → 原生 `read_mano.MANO`／`contact_utils`／`SharpaHandKinematics` → `h2r.reference` → `h2r.scene`／`H2rSharpaHands` → 原生环境与训练。方法专用代码集中在 [h2r/](../src/flash_chord/h2r/)，原生 loader、scene、sim 和 action 只增加局部入口。

## 坐标、资产与控制核验

- 保留 task 的 world 坐标、米、弧度、`wxyz` 和所有参考帧。
- IK 使用任务机器人的腕关节链、手指几何与限位，保留原生任务权重、求解器与 task-site 方向；tip-site 位置来自任务机器人的 fingertip。准备时以非零多轴姿态比较 Pinocchio／MuJoCo FK（含腕关节），逐帧以任务机器人的 FK 读回掌位姿，运行时比较 Newton 掌位姿与插值参考，并在参考采样时刻核对 DP、tip；中间时刻由插值腕／手指的 FK 生成，保持原生 Sharpa 绑定语义。
- 原生动作依旧计算 `q_target = q_ref * quat_rpy(residual)`，`processed_target` 每手为世界掌位姿（xyz、wxyz）加手指目标；掌即自由腕的 body，位姿直接是腕目标。每只参与手的动作为 6 个腕残差加手指残差（Sharpa：28 维，双手 56 维）。
- 腕由机器人的位姿伺服驱动（[action.py](../src/flash_chord/h2r/action.py)），与评估中 UniSim 的 floating-root servo 同一控制律：每个物理子步，世界系力 `kp_t (p* − p) − kd_t v_origin`，体坐标力矩 `kp_r axis_angle(q⁻¹ q*)`（最短弧）`− kd_r ω_body`，增益取自 `pose_servos`，无限幅；折算为质心处的世界 wrench 写入 `body_f`，由 Newton 传给 MuJoCo 的 `xfrc_applied`。手指仍为位置目标；机器人声明 `ctrl_limited`（suite v0.2 起）时，目标裁剪到 `ctrlrange`：`assets/robot.xml` 写出 task 的 `ctrllimited`／`ctrlrange`，MuJoCo-Warp 与评估同样裁剪，方法侧不另行处理。不参与的手以同一伺服保持停放位姿，手指保持参考值。
- 物体直接导入 MJCF；`ObjectAssetSpec.urdf_path` 沿用原生字段名，在 H2R 专用 scene 中指向 `assets/scene.xml`。不回退同名数据集资产、不再分解碰撞网格、不添加无限地面。保留固定连杆以便逐 body 核对惯量和 frame。
- 机器人、物体、材料和 solver 参数以 task 为准，覆盖原生场景默认值。训练／方法内诊断的控制与积分时钟由 H2R experiment 决定（默认 20／100 Hz），与 task 的名义步长和评估步长无关；通用 `sim`／`scene.contact_friction` 默认值不覆盖 task。VOC、随机 reset 和训练课程仍为方法训练机制，不能用于共同评估。

依赖以 `pyproject.toml`／`uv.lock` 为准：MuJoCo / MuJoCo-Warp 3.11.0、Warp 1.16.0、Newton 1.5.0。准备资产从机器人包的 `compiled.json` 写入实际 `kp/kv`；局部 builder 保留虚拟腕／marker 的小惯量；CPU 检查模型和 GPU 模型均恢复机器人 scalar joint 总限力开关。

静态环境随 `assets/scene.xml` 导入为一个没有关节的 `support` body，Newton 以 world-parented fixed joint 表示，没有额外 q/DOF。不能用运动学 free joint 代替：Newton 为其增加的巨大 armature 会放大 GPU `meaninertia`，使整个场景提前停止求解。FlashCHORD 的 MuJoCo solver 显式开启 MultiCCD。H2R 还显式写入场景的 `margin/gap` 和 raw `solref`，防止 Newton 默认接触包络或原始手指垫材料覆盖 task 的接触条件。

H2R 配方设置 `sim.njmax=1024`，为每个 world 分配约束容量。solver 的资产／接触／求解参数来自 task，训练积分步长和容量来自方法配置；两者在同一创建入口组装，之后校验实际 CPU／GPU 模型。

**训练场景与 task 的物理一致性**：每次创建 solver，都把实际的 MuJoCo 模型与 task 装配后的 `scene.xml`（评估运行的那个模型）编译结果逐项比较，而不是与方法自己派生的文件比较：自由度数、每个关节的类型／轴／限位／刚度／`springref`／阻尼／armature／摩擦、每个 body 的质量／质心／惯量／重力补偿、机器人位置驱动的 gain／bias／限幅、每个碰撞体的类型／尺寸／位姿／接触参数／凸包、全部有效碰撞配对、物理开关和重力；另核验固定支撑没有自由度，以及实际 GPU 模型的 armature、meaninertia 和接触参数。静态环境的碰撞体按世界位姿比较。错误在训练前抛出；这些检查不宣称 MuJoCo CPU 与 MuJoCo-Warp 长时闭环轨迹完全相同。

**导入设置与接触一致性**：Newton 导入 MJCF 时，未写 `maxhullvert` 的网格默认取 64，而 task 模型沿用 MuJoCo 的默认值（不设上限）。两者得到的凸包顶点相同，但凸包多边形的划分不同；MuJoCo-Warp 依据这些多边形生成面接触，物体平放在支撑上时接触点数随之不同。`flashchord-h2r-v3` 起，场景以 `mesh_maxhullvert=-1` 导入，`validate_solver` 另外逐个核对每个碰撞网格的凸包多边形（数量、顶点数和顶点坐标，按顺序）；更早的 prepared 与 checkpoint 按旧设置训练，不再接受。

`tests/test_h2r_physics.py` 让方法模型与 task 模型（同为 MJWarp、同一训练步长）从同一状态、以同一目标推进四个控制步，同时推进一份起点移动几个 float32 刻度（机器人关节 2e-7、物体位置 2e-8–6e-8 m）的 task 模型作为舍入参照。方法模型相对 task 模型的偏差（机器人关节与速度、物体位置与姿态）不得超过舍入参照偏差的 3 倍，也不低于固定下限（关节 2e-5、速度 2e-3、物体 1e-5）：手指合拢或轻物体夹在夹子之间的起点会自行放大舍入，固定的小界限对它们不成立。在 ARCTIC 铰接盒上，修正前盒子姿态偏差 5.8e-3 rad（与迁移前的代码在同一输入上相同），舍入参照不到 1e-6；修正后位置 2.4e-7 m、姿态 2.9e-7 rad，接触点数逐子步一致。ARCTIC、OakInk2 双物体、TACO、OakInk2 夹子四个检查任务的两种情形都通过。

suite v0.1 的五个检查任务（各数据集一个）中，ARCTIC 与 TACO 两种情形都通过；HOT3D、DexterHand 和 OakInk2 在接触情形下超界，物体抬起的情形都通过。超界的三个任务首帧都有穿透：IK 不考虑碰撞，HOT3D 的无名指与小指互相穿透 3.4 mm，DexterHand 的手指之间穿透达 12 mm、手掌插入方块 6 mm；OakInk2 的 demo 初始状态里两个物体互相穿透 3 mm。穿透的恢复把两种模型之间唯一的差别——元素顺序——放大了：方法模型先导入机器人、静态环境合并在最后的 `support` 上，task 场景先列物体。把 task 场景在内存中改成方法的顺序后，HOT3D 与 DexterHand 都在舍入参照之内。OakInk2 不随顺序变化：被穿透的物体姿态差在第一个控制步达到 4.3e-5 rad，此后衰减（三个控制步后 1.6e-6 rad），位置差小于 1e-6 m，接触数逐步相同，属于下面 HOT3D 例外的同类瞬态。

suite v0.4 的七个检查任务（ARCTIC 盒子、手机、华夫机，OakInk2、HOT3D、TACO、DexterHand 各一）中，ARCTIC 三例与 OakInk2 两种情形都通过；HOT3D 与 DexterHand 在接触情形下超界，与 v0.1 相同。TACO 时过时不过（2026-12-07 运行 6 次，3 次超界，含物体抬起的情形；v0.1 同样运行 6 次都通过）：首帧参考里右手小指 CMC 恰在下限 0，残差使目标低于下限，v0.4 裁剪后目标正落在限位上，接触把该关节推到约 −0.14 rad，关节在限位约束的接通与断开之间切换。按随机符号移动起点 2e-7 时，task 模型自身的舍入参照偏差达 0.1 rad，方法偏差 1.3e-3–1.7e-3 rad 在其范围内；超界是 GPU 非确定性在这一敏感状态下越过单一方向舍入参照的 3 倍界，不是适配差异。

`test_immediate_training_reset_matches_deployment_state_and_clock`、`test_rollout_errors_use_recorded_state_timestamp` 和部署一致性检查只核对时钟、记录和数值通路，在关闭关节越界终止与跟踪阈值终止的环境中运行：TACO 的首帧 IK 让小指与拇指插入桌面 2.1–2.4 cm、DexterHand 的手指互相穿透，接触力在第一个控制步就把小指 CMC 推出 50% 裕度的限位，训练配方下这样的 episode 立即终止。

此前的已知例外：HOT3D `P0001_a9d6c83d_seg017` 在物体位于参考位姿时，有两个瓶子与桌面的接触（穿透约 0.5–0.6 mm）只在 task 模型的 MuJoCo-Warp 推进中出现，瓶子姿态因此相差 1.1e-3 rad，而舍入参照只有 2e-6 rad。这不是 CPU 与 MuJoCo-Warp 之间的数值差异：同一个 task 模型在 CPU MuJoCo 与 MuJoCo-Warp 中，瓶子姿态在该子步一致到 7e-7 rad，接触数相同；用普通 MuJoCo-Warp 推进 Newton 生成的模型则同样缺少这两个接触，所以差异来自 Newton 生成的模型。几何、凸包与多边形、包围体、候选几何体对、容量、几何体顺序、质量与惯量、`invweight0` 和求解器设置都已核对一致，具体字段尚未查明（Newton 不保留编译用的 `MjSpec`）。这一差异不累积：瓶子姿态差在该子步约 1.4e-3 rad，0.2 s 内衰减到 3e-5 rad。修正前的代码在该任务上同样失败。物体抬起的情形下，手指合拢的起点使舍入参照的机器人偏差达到 2.5e-3 rad，方法模型（8e-5 rad）在其内。

原生 capsule 的尺寸按 MuJoCo 语义核对半径与中心线半长；Newton 在 `geom_size[2]` 写入的冗余半径不参与 capsule 几何，校验不将该填充值当作物理差异。

环境 reset 在恢复参考状态后，按 world 调用 Newton solver reset，保留参考 q/qvel 并清理 warmstart、外力和 actuator 缓存；接触观测也按 world 清空。ReplayRunner 同样清理 solver 历史。以上操作支持捕获进 CUDA graph，不影响未选中的 world。`evaluation.deterministic=true` 只选择确定性 actor，默认 MuJoCo-Warp 的并行浮点归约与接触排列仍不保证多圈或独立进程逐位相同；不能据此将 viewer 第一圈当作完整重复性验证。

## 本地检查

```bash
"$FLASH_PY" -m pytest -q tests/test_h2r_inputs.py tests/test_h2r_geometry.py tests/test_h2r_pose_servo.py
```

以上检查不需要数据或 GPU：`tests/h2r_synthetic.py` 用加载器的封存函数生成小型 task（单刚体、双刚体、铰接盒、仅右手的铰接工具加额外支撑与固定 mesh），覆盖结构绑定、静态环境位姿、原生限制的拒绝、数据集配方、binding 身份以及旧格式和被改动文件的拒绝；`test_h2r_pose_servo.py` 在 CPU 上将位姿伺服的 Warp 内核与 NumPy 参考实现（`tests/h2r_servo.py`）对照。

其余检查需要真实的准备产物，未设置环境变量时显式 skip：

```bash
FLASHCHORD_H2R_BINDING="$PREPARED/h2r_binding.json" \
  "$FLASH_PY" -m pytest -q tests

FLASHCHORD_H2R_CHECKPOINT=/path/to/policy.safetensors \
FLASHCHORD_H2R_BINDING="$PREPARED/h2r_binding.json" \
FLASHCHORD_H2R_HELLO=/path/to/controller-output/controller.json \
  "$FLASH_PY" -m pytest -q -s tests/test_h2r_evaluation.py
```

`tests/test_h2r_integration.py` 覆盖原生 processed action／正则化一致性、任务机器人 FK、腕只由位姿伺服的 body wrench 驱动（不写关节力）和短物理 rollout。`tests/test_h2r_physics.py` 以 task 装配后的 `scene.xml` 为对照（不从方法模型生成期望值），覆盖实际 GPU 参数的故障注入，以及相同首帧、关节目标及训练步长下的短 MJWarp 物理对照（自由下落与接触两种情形；仅内存中的对照模型使用训练步长，不修改封存任务）。`tests/test_h2r_evaluation.py` 使用 H2R 适配 GPU 环境的连续真实状态与接触，显式转换质心／原点速度，并打乱关节顺序、交换接触两侧，比较观测、actor、历史与最终控制；`FLASHCHORD_H2R_HELLO` 可以是 hello 消息，也可以是评估客户端写出的 `controller.json`。这些检查对任意结构和参与手的 task 适用。

## 共同物理评估部署

Bench 用同一个 task 启动 evaluator（`h2r-bench evaluate-server task=...`）。方法在自己的环境启动客户端：

```bash
"$FLASH_PY" -m flash_chord.h2r.evaluation \
  --socket /path/to/eval.sock --checkpoint /path/to/policy.safetensors \
  --prepared "$PREPARED" --output /path/to/new-controller-output
```

客户端使用 `h2r_io.client` 收发 `h2r-evaluation-v2` 消息：

- 核对 `hello.protocol`，并以 `hello.task_id` 等于 binding 的 `task_id` 确认 evaluator 运行的就是准备时的 task；不再逐项比较物体、观测等内容。
- `start` 由 `start_request` 组装：`binding = {demo_id, robot_id, method="flashchord", controller}`，`controller` 以 bench 读取的字段名 `checkpoint`、`sha256` 记录 checkpoint 路径与 hash；`requirements` 声明方法读取的全部 body、`contacts=true` 和 `control_dt_s`（checkpoint 的训练控制周期，默认 1/20 s）。
- 每周期的物理 tick 数由 `control_ticks(hello, control_dt_s)` 得出；周期不是 `hello["dt_s"]` 的整数倍时在本地报错。产物中只保存以秒为单位的周期。
- 每个 episode 提交一次首帧具名机器人初态（自由腕为 `[x, y, z, qw, qx, qy, qz]`）；终态不再产生动作。
- `robot_q`／`robot_dq` 按 `h2r_io.joint_layout` 解析：自由腕占 7 个 q 列和 6 个 v 列（MuJoCo 自由关节速度：原点的世界线速度、体坐标角速度），客户端换算为 Newton 的质心世界线速度与世界角速度。每周期为参与手提交 `processed_target` 中的腕位姿，为不参与的手提交停放位姿与参考手指。

`h2r/controller.py` 复用原生 `PolicyObservation`、`ContactTracker`、FlashSAC actor loader 与 `H2rHandPoseAction`。它只建立方法几何与数值 buffer，不创建 solver、VOC、reward 或自动 reset 环境；反馈全部来自 evaluator。checkpoint 的 metadata 引用训练所用的 prepared 路径，该路径必须可读且与部署 prepared 的 binding 完全一致；不能给 checkpoint 换参考。

接触使用 `h2r-body-contacts-v1`：最后求解时刻的 body-local 两侧表面点、具名两侧 body，以及作用在第二侧的世界系力。方法恢复原生 shape→link 映射，使用当前真实 body pose 和原生内核进行聚合；零力不等于没有接触。方法只聚合手—交互物体的接触：对方不是方法模型中 body 的记录（world 上的桌面与支撑、固定 mesh）被忽略。首帧接触特征置零沿用原生规则，后续缺失接触会报错。Bench 的 body 原点速度须先加上 `ω × R(body_com)`，恢复 Newton FK 的质心速度，再送入训练时的原生观测内核。

策略与原生观测／动作 buffer 保留 CUDA 运算和 checkpoint 的计算 dtype。入口在 JAX 初始化前设置 `--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0`，每次 actor 推理固定为一个 episode，避免独立进程 autotuning 或评估批量改变浮点计算路径；冲突的 XLA 设置明确拒绝。`--device` 默认 `cuda:0`，物理 evaluator 的 MuJoCo CPU 与方法的 CUDA 推理是独立选择。EMA、原生残差旋转组合与历史均保留；不附加目标机械限位裁剪。当前入口要求零 delay、无 arm integral、无额外方法速度限制的 H2R 配方。

控制器输出目录保存 start 中上报的 binding、控制周期、配置、XLA flags、hello、观测／动作／目标及耗时；成绩与 physical rollout 由 bench 记录。此入口不保证任务成功。

## 方法内 rollout 的导出

bench 在独立评估之外，还报告方法在自己仿真里的表现（条件 `method-sim`，自报）。本方法的方法内 rollout 是同一个 checkpoint 在训练环境中的无辅助完整轨迹：

```bash
"$FLASH_PY" -m flash_chord.h2r.method_rollout \
  --checkpoint /path/to/policy.safetensors --prepared "$PREPARED" --output /path/to/new-method-rollout
```

[h2r/method_rollout.py](../src/flash_chord/h2r/method_rollout.py) 按 checkpoint 自带的配置重建训练环境（Newton／MuJoCo-Warp，默认 20 Hz 控制 × 5 子步即 100 Hz 物理），套用原生评估的无辅助组合（`apply_evaluation_composition`），用原生记录器 `record_object_pose_rollout` 从参考第 0 帧运行整条参考，并把每个物理步之后的 `joint_q` 写成 `h2r-method-rollout-v1` 包（`h2r_io.method_rollout`）。GPU 物理不保证逐位可重复，因此从同一初态并行 10 个 world，每个 world 是一条轨迹。bench 用 `h2r-bench import-method-rollout` 导入并计分。

| 项目 | 做法 |
| --- | --- |
| 部署产物 | `binding.method` 与 `binding.controller` 由评估客户端的同一函数生成（`controller.py` 的 `METHOD`、`controller_information`），checkpoint hash 相同；动作取 actor 均值，XLA 设置与客户端相同 |
| 初态 | 显式 reset 到第 0 帧（`env.reset(frame_id=0)`）：机器人使用与客户端相同的具名初态，物体取参考首帧，全部速度为零，没有准备期。导出时核对首帧机器人姿态与客户端提出的姿态一致（仿真为单精度） |
| 辅助与扰动 | VOC 比例与力／力矩上限均为 0（物体关节的辅助驱动随之失效），不自动 reset；训练环境没有外扰和随机化，带动作 delay 的 checkpoint 被拒绝。导出结束时再次核对实际施加的 VOC 比例为 0 |
| 提前结束 | 跟踪失败不结束 world，事后按阈值判定。训练环境自己的无效状态终止（状态非有限、越界或超速，关节超出限位裕度）保留：该 world 的参考时钟自此停住，轨迹在该控制步结束并记录 `ended_at_s` |
| 记录 | 环境的 solver 被包一层 `RecordingSolver`，在 `solver.step` 之后把 `joint_q` 拷入设备缓冲；拷贝与训练时一样捕获进同一个 CUDA graph，环境的步进代码不变。首个状态是 reset 后的初态；每个控制步处的状态须与原生记录器读回的物体位姿一致，否则导出报错 |
| 方法判定 | 原生 `chord_sr` 的逐 world 结果（`score_reference_tracking`）：到达参考末尾、状态有限，且每个控制步的最大跟踪误差不超过训练终止阈值（默认腕位置 0.15 m、物体位置 0.1 m、物体姿态 0.5 rad）。`metrics` 给出各项误差的最大值 |

原生判定比 bench 的物体指标严格：它包含腕部阈值，误差按状态自身的参考时刻计算。例如 ARCTIC `s01-box_use_01` 的正式 checkpoint 在 10 个 world 中物体全程跟踪（bench 计分 10／10），原生判定却全部为失败，因为第 28 秒附近腕位置误差达到 0.157 m。

`tests/test_h2r_method_rollout.py` 用真实 checkpoint 与准备产物运行导出（2 个 world），核对上报身份、运行条件、物理步时间轴和首个状态；需要 `FLASHCHORD_H2R_CHECKPOINT`、`FLASHCHORD_H2R_BINDING` 和 GPU，未设置时 skip。
