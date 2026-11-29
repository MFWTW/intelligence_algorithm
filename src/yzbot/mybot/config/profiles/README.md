# 已验证的比赛用参数快档（fast profile）

这三份文件是**整轮实测通过**的参数配置，放在仓库里（而不是 `run_logs/tools/`，
那个目录被 gitignore）。`competition_bringup.launch.py` 的三个参数文件默认就指向它们，
所以 `start_competition.sh` **不加任何参数**跑出来的就是快配置。

| 文件 | 对应 launch 参数 | 关键改动 |
| ---- | ---------------- | -------- |
| `nav_rpp15.yaml` | `nav_params_file` | 控制器 **MPPI → RPP**；`desired_linear_vel 1.5`；`velocity_smoother.max_velocity [1.5,0,2.0]`、直线 `max_accel 0.6 m/s²`；开启 `use_collision_detection` 与 `use_cost_regulated_linear_velocity_scaling`；lookahead `0.3/0.6/0.9` |
| `executor_fast.yaml` | `executor_params_file` | 机械臂节拍加速（`arm_motion_sec 1.0→0.6`、`gripper_motion_sec 1.0→0.5`、`settle_sec 0.4→0.2`）；泊位旋转修正（`dock_creep_align_distance_m 0.12→0.25`）；`dock_creep_timeout_sec 14→26`；三条减速区 `slow_zones` |
| `state_machine_fast.yaml` | `state_machine_params_file` | `max_plausible_speed_mps 3.0`（配合 1.5 m/s 底盘） |

**此前实测成绩**（直线加速度 2.5 m/s²，5 块全部完成、落点全部在区内）：整轮墙钟 239–355 s，中位约 320 s；
对照生产配置（MPPI @ 0.8/1.0 m/s）约 400–800 s。

2026-11-29 将直线加速度降为 **0.6 m/s²**，保留制动减速度和最高速度；
移动障碍开启时，rule 1/2/3 各一轮均 **5/5 COMPLETED**，耗时分别为
**281.6 / 308.6 / 305.8 s**，控制器碰撞拒绝和膨胀带脱困动作均为 0 次。
这是三轮验证，尚不能确定此前卡死的唯一原因。
参数生效记录、测量口径和结果见[本次报告](../../../../../analysis/acceleration_rule123_2026-11-29.md)。

要回到仓库原始配置（MPPI）：

```bash
ros2 run mybot start_competition.sh \
  nav_params_file:=$(ros2 pkg prefix bot_navigation)/share/bot_navigation/param/originbot_nav2_2.yaml \
  executor_params_file:=$(ros2 pkg prefix mybot)/share/mybot/config/fixed_joint_pick_place.yaml
```

> 这三份文件分别作为对应 launch 参数的整份输入，不会与旧 YAML 自动合并。
> `nav_rpp15.yaml` 依赖比赛入口的雷达中继 `/scan_stamped_now`；独立仿真入口默认仍用 MPPI。

## 当前动态障碍扇形策略

2026-11-29 更新执行器的默认策略，半径沿用当前的 **1.6 m**：

| 相对车头角度 | 让行决策 |
|---|---|
| `-30° <= bearing <= +30°` | 停车等待 |
| `30° < bearing <= 120°` 或 `-120° <= bearing < -30°` | 允许按当前巡航上限通行 |
| 半径以外或 `abs(bearing) > 120°` | 不因该障碍触发让行停车 |

多个巡逻箱同时出现时，任意前方扇形内的障碍优先触发停车。按巡逻箱轮廓点
判断，箱体跨越 ±30° 边界时仍停车。已删除原来的 1 m 近距离路径校验；
默认关闭的 `yield_path_release_enabled` 是单独的路径释放实验，保持关闭。
前方清空后仍连续确认 0.5 s，再恢复剩余导航目标。

通行决策解除让行限速，巡航目标仍为 1.5 m/s、起步加速度为 0.6 m/s²；
慢速区和 Nav2 自身的碰撞检查继续生效。角度参数为
`yield_simple_fov_deg: 60.0`（前方总角度）及
`yield_simple_side_angle_deg: 120.0`（单侧外边界），
半径参数为 `yield_simple_radius_m`。默认值在执行器脚本中。

2026-11-29 按 rule 1 → 2 → 3 各实测一轮，均 **5/5 COMPLETED**，任务耗时
**284.2 / 261.8 / 289.6 s**，采样未发现车体与巡逻箱接触。
但 rule 3 最近仅 **2.3 cm**，侧方放行后仍有 7 次 RPP 碰撞拒绝，避障余量偏小。
详见[扇形策略实测报告](../../../../../analysis/sector_pass_rule123_2026-11-29.md)。

## 前方 0.3 m 内的垂直退让

扇形策略之后新增的规则：前方 ±30° 内的动态障碍轮廓距车体坐标原点
**≤0.30 m** 时，尝试沿障碍速度的垂直方向**倒退 0.40 m**。
这里的距离沿用扇形的轮廓点距离，不是车壳之间的净间隙。

速度通过同一个巡逻箱轮廓的至少 3 帧、跨度至少 0.2 s 的位置拟合获得，
使用消息时间戳和对应时刻的 odom 变换，排除车体移动和转向的影响。
方向未确认或目标静止时继续停车，不使用名义速度猜测方向。

仅在默认停车流程已取消 Nav2 目标且车体停稳后执行；两个垂直方向中选择
可行的倒车路径。差速底盘按需先转向，再以最高 **0.12 m/s** 倒车，
按 odom 实测位移停止，目标 0.40 m、容差 0.005 m，动作预算 **8 s**，
同时受当前等待剩余时间约束。每个已跟踪巡逻箱在一条导航腿内最多尝试一次。
实验性的 retained-goal 模式继续保持速度门停车，不执行手动退让。

整条转向和倒车路径检查全局静态地图、本地非巡逻箱障碍、雷达和巡逻箱预测位置，
每次发出运动指令前重新检查。保持原有恢复包络；若触发时障碍已在包络内，
只允许不加深该重叠的直线退出，不在未确认的近距离空间强行旋转。
两侧均不可行、数据丢失、路径被挡、异常位移或任务取消时停止。

参数位于 `executor_fast.yaml` 的 `yield_close_retreat_*` 项。
这项退让通过离线逻辑测试和编译后，已按 rule 1 → 2 → 3 做整轮回归，
三轮均 5/5 完成，耗时 327.6 / 411.8 / 259.0 s。但三轮均没有记录到
前方 ±30°、≤0.3 m 的触发条件，**实际 0.4 m 退让动作仍未获得实测覆盖**。
rule 1/2 另有泊位接近重试；详见[近距离退让回归报告](../../../../../analysis/close_retreat_rule123_2026-11-29.md)。
