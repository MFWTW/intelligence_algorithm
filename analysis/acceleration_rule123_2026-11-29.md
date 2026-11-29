# 降低起步加速度后的 rule 1 / 2 / 3 验证（2026-11-29）

默认导航配置 `src/yzbot/mybot/config/profiles/nav_rpp15.yaml` 中，
`velocity_smoother.ros__parameters.max_accel[0]` 从 **2.5 降至 0.6 m/s²**。
理论上从静止升至最高直线速度 1.5 m/s 的时间，从 0.6 秒延长到 2.5 秒。
直线制动减速度仍为 -2.5 m/s²，角加速度仍为 3.2 rad/s²。

三轮均通过运行中节点的参数服务确认 `max_accel=[0.6,0.0,3.2]`、
`max_decel=[-2.5,0.0,-3.2]`、`max_velocity=[1.5,0.0,2.0]`，
并确认当轮 mapping_rule。安装目录为 symlink-install，配置直接生效。
rule 1 的 `/cmd_vel` 记录也出现了连续的 `0.03,0.06,0.09,...,0.36 m/s`
起步指令，符合 20 Hz 下每周期增加 0.03 m/s 的设置。

## 运行条件与结果

在 Gazebo 中逐轮冷启动，移动障碍开启，按默认开始门发布开始指令。
三轮实际解析到的题目种子均为 **997744**。各规则只跑一轮，没有在中途调参。

| 规则 | 结果 | 任务耗时 | 控制器碰撞拒绝 | 膨胀带脱困动作 | 估算内切带内时间 |
|---|---|---:|---:|---:|---:|
| rule 1 | COMPLETED 5/5 | 281.598 s | 0 | 0 | 0 s |
| rule 2 | COMPLETED 5/5 | 308.598 s | 0 | 0 | 0.033 s |
| rule 3 | COMPLETED 5/5 | 305.798 s | 0 | 0 | 0 s |

任务耗时取首个 `Resident goal` 到 `State -> COMPLETED` 的日志墙钟差，
不含整栈启动和退出。每轮均记录到 5 次放置验证及 5 个完成物块。
控制器碰撞拒绝按日志 `detected collision ahead` 计数，
脱困动作按 `leaving the band at the start pose` 计数。

内切带时间通过 `tools/clearance_report.py` 计算：使用 odom、静态地图和
日志中当时生效的全局机器人半径（空载 0.42 m / 负载 0.38 m）。
rule 2 仅一个样本低于半径，没有持续 0.3 秒以上的内切带停留段，
没有触发脱困或导致导航失败。地图分辨率为 0.05 m，该估算约有一格误差，
不能据此宣称完全没有进入过实时代价地图的膨胀带。

三轮未复现代价地图卡死，支持保留较缓的起步设置。本次没有以旧加速度
在相同条件下补做 A/B 对照，移动障碍相位也会变化，因此不能确定
加速度是此前导航不稳定的唯一原因，也不能由这三轮计算成功率提升幅度。

## 复现与原始记录

```bash
MYBOT_MOVING_OBSTACLES=true MYBOT_REQUIRE_START_BUTTON=true COLLISION_PROBE=1 \
  bash tools/run_round.sh 1 "$PWD/run_logs/accel06_20261129/rule1"
# 将规则与输出目录依次替换为 2/rule2、3/rule3；输出目录应使用新的路径。
```

本地原始记录位于 `run_logs/accel06_20261129/`（被 gitignore）：

- `nav_rpp15.yaml`：运行配置快照。
- `trial.json`：修改前代码提交和试验设置。
- `results.json`、`clearance.csv`：三轮结果与地图间隙统计。
- `ruleN/stack.log`、`events.jsonl`、`probe.jsonl`：日志、轨迹、局部代价地图和雷达记录。
- `ruleN/live_params.json`：运行中节点参数与规则确认。
- `ruleN/summary.md`、`analysis.json`：每物块耗时及路线分析。

映射规则最终为原来的 3；加速度配置保留为 0.6 m/s²。
