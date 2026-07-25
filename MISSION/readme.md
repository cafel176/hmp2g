# MISSION 环境目录说明

本目录包含 HMP 框架支持的所有多智能体环境。

## 环境列表

| 目录 | 环境名称 | 说明 |
|------|---------|------|
| `collective_assault/` | dca | DCA 集体突击（红蓝对抗，脚本 AI vs MARL） |
| `dca_multiteam/` | dca_multiteam | DCA 多队版本（2~3 队自由对抗） |
| `air_fight/` | air_fight | 空战对抗环境 |
| `native_gym/` | native_gym | 标准 Gym 环境包装器 |
| `starcraft/` | sc2 | StarCraft II（SMAC）环境包装器 |
| `sr_tasks/` | sr_tasks | 多智能体协作任务（编队、覆盖等） |
| `uhmap/` | uhmap | UHMap UE 仿真器连接环境 |
| `bvr_sim/` | bvr | BVR 超视距空战仿真环境 |
| `math_game/` | mathgame | 数学游戏环境 |
| `llm_trainer/` | llm_trainer | LLM 训练测试环境 |
| `unity_game/` | unity_game | Unity 游戏环境 |

## 使用方式

通过 `env_router.py` 中的 `import_path_ref` 和 `env_init_function_ref` 字典，
将环境名称映射到对应的配置类和初始化函数。
