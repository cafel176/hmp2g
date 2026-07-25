# HMAP (Hybrid Multi-Agent Playground) 项目综合分析报告

> **项目名称**: HMAP — Hybrid Multi-Agent Playground（混合多智能体游乐场）
> **作者**: Fu Qingxu, 中国科学院自动化研究所 (CASIA)
> **代码仓库**: [https://github.com/binary-husky/hmp2g](https://github.com/binary-husky/hmp2g)
> **论文支持**: AAAI 2022 (DCA: Decentralized Collective Assault), IJCNN 2022 (入侵拦截/危险货物运输)
> **项目定位**: 专为**强化学习(RL)研究人员**设计的实验框架

---

## 一、整体架构

### 1.1 核心设计理念：双解耦架构

HMAP 的核心创新在于实现了**双解耦**架构——不仅将**任务(TASK/环境)**与框架解耦，还将**算法(ALGORITHM)**与框架解耦，具备卓越的兼容性。

```
┌─────────────────────────────────────────────────────────┐
│                      main.py (入口)                       │
│               Config-Parsing / Multiprocess-Init          │
│                  GPU-Selection / Seed-Setting              │
└────────────┬────────────────────────────────┬────────────┘
             │                                │
    ┌────────▼────────┐              ┌────────▼────────┐
    │   task_runner.py │◄────────────►│   multi_team.py  │
    │  (主训练循环)     │              │ (多团队协调器)    │
    └────────┬────────┘              └────────┬────────┘
             │                                │
    ┌────────▼────────┐              ┌────────▼────────┐
    │    MISSION/     │              │  ALGORITHM/     │
    │  (环境/任务模块) │◄────────────►│  (算法模块)      │
    │  多环境接口      │              │  多种RL算法      │
    └─────────────────┘              └─────────────────┘
             │                                │
    ┌────────▼────────┐              ┌────────▼────────┐
    │   UTIL/         │              │  THIRDPARTY/    │
    │  (工具库:       │              │  (第三方框架:    │
    │   进程池,配置,   │              │   pymarl2,      │
    │   可视化等)      │              │   mappo等)      │
    └─────────────────┘              └─────────────────┘
```

### 1.2 架构特点

| 特性 | 说明 |
|------|------|
| **双解耦** | 算法模块(`ALGORITHM/`)与环境模块(`MISSION/`)完全独立，可自由组合 |
| **透明参数注入** | 通过 JSONC 配置文件直接注入参数到目标类，无需逐层传递 |
| **ChainVar 链式变量** | 支持参数间依赖关系自动更新 |
| **多团队对抗** | 支持不同算法控制的多个团队在同一环境中对抗 |
| **高效并行** | 基于共享内存(Linux)或管道(Windows)的高效进程池 |
| **VHMAP 可视化** | 基于 Three.js 的客户端渲染可视化系统 |

---

## 二、目录结构

### 2.1 顶层目录

```
hmp2g/
├── ALGORITHM/          # [核心] 算法模块 (500+文件)
├── MISSION/            # [核心] 环境/任务模块
├── UTIL/               # [核心] 工具函数库
├── THIRDPARTY/         # 第三方框架集成
├── VISUALIZE/          # 可视化系统
├── DOCS/               # 文档与示例
├── RESULT/             # 实验结果、模型、配置备份
├── main.py             # 程序入口
├── config.py           # 全局配置
├── task_runner.py      # 主训练循环
├── multi_team.py       # 多团队协调器
├── multi_team_parallel.py  # 并行版多团队协调器
├── multi_server.py     # 多服务器实验配置
├── autorl_script.py    # AutoRL 超参数自动优化 (贝叶斯优化)
├── cradle.py           # GPT JSON I/O 工具 (大模型驱动)
├── cradle.ipynb        # GPT JSON I/O Jupyter Notebook
├── LICENSE             # 许可证
├── README.md           # 项目说明
├── .gitattributes      # Git 属性配置
├── .gitignore          # Git 忽略规则
└── .gitmodules         # Git 子模块配置
```

### 2.2 ALGORITHM/ 算法模块

```
ALGORITHM/
├── common/                          # 共享基础模块
│   ├── alg_base.py                  # AlgorithmBase 基类
│   ├── rl_alg_base.py              # RLAlgorithmBase 强化学习基类
│   ├── attention.py                 # MultiHeadAttention 多头注意力
│   ├── conc.py                      # Concentration(浓度)机制
│   ├── mlp.py                       # MLP、ResLinear等网络层
│   ├── norm.py                      # DynamicNorm 动态归一化
│   ├── logit2act.py                 # Logit到动作的映射
│   ├── traj.py                      # 轨迹基类 (TRAJ_BASE)
│   ├── traj_gae.py                  # GAE(广义优势估计)轨迹
│   ├── traj_manager.py              # 轨迹管理器
│   ├── ppo_sampler.py               # PPO采样器 (通用版)
│   ├── hyper_net.py                 # HyperNet 超网络(QMIX风格)
│   ├── net_manifest.py              # 网络初始化清单
│   ├── pca.py                       # PCA降维
│   ├── converter.py                 # 动作/观测转换器
│   ├── cython_func.pyx              # Cython 加速函数
│   ├── dl_pool.py                   # 深度学习池化
│   ├── his.py                       # 历史记录/绘图
│   └── onfly_config.py              # 运行时配置
│
├── conc/                            # CoNC (核心算法 - 浓度网络)
│   ├── foundation.py                # 算法入口 + AlgorithmConfig
│   ├── net.py                       # 神经网络定义(Attention + Concentration)
│   ├── ppo.py                       # PPO训练器
│   ├── shell_env.py                 # ShellEnvWrapper 环境包装器
│   └── trajectory.py                # 轨迹管理
│
├── conc_4hist/                      # CoNC + 4步历史
├── conc_4hist_divtree2/             # CoNC + 4步历史 + 划分树(Division Tree)
├── conc_4hist_hete/                 # CoNC + 异构智能体
├── conc_4hist_hete_opt_small/       # CoNC + 异构 + 优化版
├── conc_4hist_mathdb/               # CoNC + 数学数据库
├── conc_4hist_pr/                   # CoNC + PR机制
├── conc_4hist_scdb/                 # CoNC + SCDB
├── conc_4hist_uhmap/               # CoNC + UHMap
├── conc_mt/                         # CoNC 多团队版
├── conc_special_attn/               # CoNC 特殊注意力版
├── llm/                             # ChatGLM RLHF (大语言模型强化学习)
│   ├── foundation.py                # LLM_Foundation 主入口
│   ├── bridge_llm.py                # LLM模型加载 & ChatGLMCritic
│   ├── eval_model.py                # 模型评估脚本
│   ├── temp.py                      # Reward模型 & GAE辅助函数
│   ├── profile_instance.json        # 训练数据集 (Q&A配对)
│   ├── profile_instance.json.insert.json  # 扩展数据集
│   └── chatglm1_modify/             # ChatGLM-6B 修改版源码
│       ├── modeling_chatglm.py      # 核心模型定义
│       ├── configuration_chatglm.py # 模型配置
│       ├── tokenization_chatglm.py  # Tokenizer
│       └── quantization.py          # 量化支持
├── coop_space/                      # 协作空间算法
├── coop_space_forwarding/           # 协作空间+转发
├── experimental_conc_4hist/         # 实验性变体
├── experimental_conc_mt_fuzzy_agent_wise_2/  # 模糊控制器多团队
├── experimental_coopspace_vma_varnet_2/      # VMA+VarNet
├── experimental_coopspace_vma_varnet_2ad/    # VMA+VarNet+AD
├── experimental_pr_smac/            # SMAC实验
├── experimental_pr_smac_simp/       # SMAC简化实验
├── formation_reinforce/             # 编队强化学习
├── hete_league/                     # 异构联盟
├── hete_league_forward/             # 异构联盟+转发
├── hete_league_hn/                  # 异构联盟+超网络
├── hete_league_hn_fix/              # 异构联盟+超网络(修复版)
├── hete_league_onenet/              # 异构联盟+单网络
├── hete_league_onenet_fix/          # 异构联盟+单网络(修复版)
├── iagent_trim_debug/               # 智能体裁剪调试
├── MACA/                            # 多智能体协作算法
├── mappo_compat/                    # MAPPO 兼容适配层
├── multi_llm/                       # 多LLM 强化学习框架
│   ├── foundation.py                # 主入口 (版本1)
│   ├── foundation3.py               # 主入口 (版本3)
│   ├── bridge_llm.py                # LLM 模型加载桥接
│   ├── eval_model.py                # 模型评估脚本
│   ├── json_io.py                   # JSON 格式 I/O 工具
│   ├── llm_operators.py             # LLM 算子工具
│   ├── llm_util_base.py             # LLM 工具基类
│   ├── temp.py                      # 奖励/GAE/RLHF 辅助函数
│   ├── profile_instance.json        # 训练数据集
│   ├── profile_instance.json.insert.json  # 扩展数据集
│   ├── chatglm1_modify/             # ChatGLM-6B 修改版源码
│   └── component/                   # LLM 组件模块
├── ppo_ma/                          # 多智能体 PPO
├── ppo_ma_mathdb/                   # 多智能体 PPO + 数学数据库
├── pymarl2_compat/                  # PyMARL2 兼容适配层
├── random/                          # 随机策略 (Script AI)
├── script_ai/                       # 脚本化 AI (手动策略)
├── stable_baselines3/               # Stable Baselines3 兼容适配
│   ├── a2c/ddpg/dqn/her/ppo/sac/td3/common/
└── example_foundation.py            # 算法模板示例
```

### 2.3 MISSION/ 环境模块

```
MISSION/
├── collective_assault/              # DCA (集体突袭)环境
├── dca/                             # DCA 变体
├── dca_multiteam/                   # DCA 多团队版
├── air_fight/                       # 空战环境
├── native_gym/                      # 原生 Gym 接口
├── starcraft/                       # StarCraft II (SMAC) 环境
├── sr_tasks/                        # 多智能体粒子世界 (类MPE)
│   └── scenarios/
│       ├── cargo.py                 # 危险货物运输
│       ├── hunter_invader.py        # 猎手-入侵者
│       └── hunter_invader3d.py      # 3D猎手-入侵者 (含 v2)
├── uhmap/                           # Unreal Engine 高保真环境
├── bvr_sim/                         # BVR 超视距空战仿真
├── math_game/                       # 数学游戏环境
├── llm_trainer/                     # LLM训练器/RLHF环境
├── unity_game/                      # Unity游戏环境
├── common/                          # 环境公共组件
├── env_router.py                    # 环境路由/注册表
└── readme.md                        # MISSION 使用文档
```

### 2.4 UTIL/ 工具模块

```
UTIL/
├── config_args.py        # 配置注入/ChainVar系统
├── shm_pool.pyx          # 共享内存进程池 (Linux高效版/Cython)
├── win_pool.py           # 管道进程池 (Windows兼容版)
├── shm_env.py            # 共享内存环境包装
├── tensor_ops.py         # 张量操作工具 (GPU/CPU)
├── tensor_ops_c.pyx      # 张量操作 Cython 加速
├── auto_gpu.py           # 自动GPU选择
├── gpu_share.py          # GPU内存共享/多进程GPU复用
├── colorful.py           # 彩色打印终端输出
├── data_struct.py        # 数据结构工具
├── hmp_daemon.py         # 守护进程
├── mprofile.py           # 实验批量执行器
├── batch_exp.py          # 批量实验运行 (多服务器)
├── exp_helper.py         # 实验辅助/SSH SFTP
├── network.py            # 网络通信 (TCP/Unix Socket)
├── pip_find_missing.py   # 自动检测安装缺失依赖
├── file_lock.py          # 文件锁 (基于 filelock)
├── sync_exp.py           # 多进程实验同步
├── train_to_eval.py      # 训练模型转评估模式
├── fetch_multiserver.py  # 从多服务器拉取实验结果
├── gpu_eater.py          # GPU 内存监控
├── mem_watcher.py        # 进程内存使用监控
├── mem_watcher_ue.py     # UE 环境内存监控
├── memleak_finder.py     # 内存泄漏检测 (基于 pympler)
├── hidden_print.py       # 隐藏标准输出上下文管理器
├── legacy/               # 遗留/废弃代码
└── __init__.py
```

### 2.5 THIRDPARTY/ 第三方框架

```
THIRDPARTY/
├── pymarl2/            # PyMARL2 框架 (多智能体RL)
├── mappo/              # MAPPO 框架 (多智能体PPO)
├── casmopolitan/       # CA(SM)OPOLITAN SAT/MAX-SAT 求解器
├── trl/                # Transformer RL 库
└── __init__.py
```

### 2.6 VISUALIZE/ 可视化

```
VISUALIZE/
├── threejsmod/            # Three.js 前端 (842个文件, 711个JS)
│   ├── ...                # Three.js 3D渲染库
│   └── ...
├── mcom.py                # 通信主模块 (mcom类: 日志/绘图/3D)
├── mcom_rec.py            # 录制/回放记录模块
├── mcom_replay.py         # 回放模块
├── mcom_rt.py             # 实时可视化 (HTTP/WebSocket服务器)
├── mcom_v2d.py            # 2D可视化 (Matplotlib)
├── mcom_def.py            # 绘制函数定义/指令表
├── mcom_read.py           # 可视化数据读取
├── mcom_test.py           # 可视化测试
├── threejs_replay.py      # Three.js 回放接口
├── seaborn_defaults.py    # Seaborn 绘图风格配置
├── color.html             # 颜色参考 HTML
├── README.md              # 可视化文档
├── read_group_replay.ipynb # 批量回放 Jupyter Notebook
├── examples/              # 使用示例
│   ├── visual_0.py ~ visual_7.py  # 8个示例脚本
│   └── ...
├── md_imgs/               # Markdown 图片资源
│   ├── 5个 .gif / .svg / .jpg
│   └── ...
└── __init__.py
```

### 2.7 DOCS/ 文档

```
DOCS/
├── examples/                       # 示例配置 (32个 JSONC + GIF)
├── alg.md                          # 算法说明文档
├── setup_docker.md                 # Docker 环境配置指南
├── setup_no_docker.md              # 无 Docker 环境配置
├── setup_ubuntu.md                 # Ubuntu 系统配置
├── setup_ue_docker.md              # Unreal Engine Docker 配置
├── use_pymarl2.md                  # PyMARL2 使用说明
├── use_unreal_hmap.md             # UHMap 使用说明
├── pip_requirement.md              # pip 依赖列表
├── Dockerfile                      # Docker 构建文件
├── DockerfilePython311             # Python 3.11 版 Docker
├── test_examples.py                # 示例配置测试脚本
├── bashrc_suffix                   # shell 配置
├── byobu_common.sh                 # byobu 终端管理脚本
├── fanqiang.sh                     # 网络代理脚本
├── sc2checkversion                 # StarCraft II 版本检查
└── ssh_pubkey.sh                   # SSH 公钥配置脚本
```

### 2.8 RESULT/ 实验输出

```
RESULT/
├── test-50+50/                     # DCA 50v50 测试模型
├── test-100+100/                   # DCA 100v100 测试模型
├── 50RL-55opp/                     # DCA 50RL vs 55Opp 改进版
├── adca-100+/                      # ADCA 100+ 测试
├── adca-demo/                      # ADCA 演示
├── basic-ma-40-demo/               # 基础多智能体40个演示
├── test-aii515/                    # 入侵拦截测试
├── test-cargo50/                   # 货物运输测试
└── uhmap_hete10vs10/               # UHMap 异构10v10
```

---

## 三、各个文件详细说明

### 3.1 入口与核心调度

#### `main.py` — 程序入口

```python
# 职责: 1.Config-Parsing; 2.Multiprocess-Init; 3.GPU-Selection; 4.Seed-Setting
```

- 设置环境变量（线程数、OpenBLAS/MKL/OMP 线程数）
- 解析命令行参数与 JSONC 配置文件
- 初始化 GPU 选择（自动或手动）
- 设置随机种子
- 创建共享内存进程池 (`SmartPool`)
- 注册守护进程
- 启动训练/测试循环：`runner = Runner(smart_pool); runner.run()`

#### `config.py` — 全局配置

```python
class GlobalConfig(object):
    align_episode = True       # 是否同步对齐 episodes
    env_name = 'sr_tasks->cargo'  # 环境选择
    draw_mode = 'OFF'          # 可视化模式
    device = 'cuda'            # 设备选择
    num_threads = 64           # 并行环境数量
    fold = 1                   # 进程折叠数
    n_parallel_frame = int(5e6)  # 最大训练帧数
    note = 'more_testing'      # 实验备注(决定结果存储路径)
```

- 使用 `ChainVar` 支持变量间依赖（如 `logdir` 跟随 `note` 自动变化）
- 通过 `UTIL/config_args.py` 实现 JSONC 到属性的透明注入

#### `task_runner.py` — 任务运行器

```python
class Runner(object):
    def run(self):
        # 核心三行代码:
        actions_list, info = self.platform_controller.act(info)  # 算法决策
        obs, reward, done, info = self.envs.step(actions_list)   # 环境步进
        info = self.update_runner(done, obs, reward, info)       # 状态更新
```

- 支持两种运行模式：
  - **`align_episode=True`**：所有线程同步，等待全部终止后统一重置
  - **`align_episode=False`**：线程独立运行，立即重置
- 支持训练中测试 (`train_time_testing`)、心跳显示、FPS 统计

#### `multi_team.py` — 多团队协调器

```python
class MMPlatform(object):
    def act(self, runner_info):
        for each_team:         # 遍历每个团队
            _t_intel_ = self._split_intel(...)  # 拆分观测/奖励
            _act_, info = algo_fdn.interact_with_env(_t_intel_)  # 算法决策
            actions_list = self._append_act_to_list(...)  # 合并动作
```

- 支持多团队（最多 N 个）在相同环境中对抗
- 每个团队可由不同算法控制
- 自动拆分各团队的观测、奖励，阻断队间信息
- 支持 `ActAsUnity` / `ObsAsUnity` / `RewardAsUnity` 等标志

#### `multi_team_parallel.py` — 并行版多团队协调器

```python
class MMPlatform(object):
    # 与 multi_team.py 接口兼容，但使用并行进程池执行各算法决策
    # 通过 alg_parallel_wrapper 包装每个算法实例
    # 支持 _hook_deligate_ 机制处理算法内部回调
```

- 所有功能与 `multi_team.py` 兼容
- 将各算法的 `interact_with_env` 调用分发到不同进程并行执行
- 使用 `alg_parallel_wrapper` 包装每个算法实例，隔离进程上下文
- 支持算法间消息通知 (`notify_teams`)

#### `multi_server.py` — 多服务器配置脚本

- 一个 JSONC 格式的实验配置文件模板
- 用于在多服务器环境中统一配置实验参数
- 预配置 `mt_parallel=true` 启用并行多团队模式

#### `autorl_script.py` — AutoRL 超参数自动优化

- 基于贝叶斯优化 (Bayesian Optimization) 的超参数自动搜索
- 支持 `acq="ei"` (Expected Improvement) 等采集函数
- 支持 `n_run_average`、`n_init` 等 AutoRL 参数
- 可通过 `target_server` 在多台服务器上分布式执行

#### `cradle.py` — GPT JSON I/O 工具

- 基于 GPT 模型的 JSON 结构生成与修复工具
- 支持 Schema 定义和强制 JSON 格式输出
- 自动 JSON 修复 (broken JSON repair) 功能
- 用于大模型驱动的实验配置生成

### 3.2 算法基类 (ALGORITHM/common/)

#### `alg_base.py` — `AlgorithmBase`

```python
class AlgorithmBase():
    def __init__(self, n_agent, n_thread, space, mcv=None, team=None):
        # 存储智能体数、线程数、动作/观测空间
    def interact_with_env(self, team_intel):
        raise NotImplementedError  # 子类必须实现
```

- 所有算法的基类
- 从 `GlobalConfig.ScenarioConfig` 加载场景配置
- 定义 `interact_with_env` 接口

#### `rl_alg_base.py` — `RLAlgorithmBase`

- 继承 `AlgorithmBase`
- 增加强化学习特有功能：
  - `process_framedata()` — 处理环境返回的帧数据，送入轨迹管理器
  - `save_model()` — 模型保存接口
  - `mask_paused_env()` — 过滤暂停的线程
  - `check_reward_type()` — 检查奖励类型一致性
  - 轨迹数据完整性校验

#### `traj.py` — `TRAJ_BASE` 轨迹基类

- 轨迹数据存储的基类
- 关键方法：
  - `remember(key, content)` — 记录一个时间步的数据
  - `copy_track()` — 复制/重命名轨迹
  - `finalize()` — 完成轨迹，执行裁剪
  - `cut_tail()` — 裁剪无效数据
  - `init_track()` — 初始化新的数据轨道
- 自动管理数据类型和形状一致性检查

#### `traj_gae.py` — `trajectory` (GAE版本)

- 继承 `TRAJ_BASE`，实现 **GAE (Generalized Advantage Estimation)**
- 计算优势函数：
  - `compute_returns_and_advantage()` — 核心GAE计算
  - 使用 `gamma` 和 `tau` 参数控制折扣和偏差-方差权衡
  - `reward_push_forward()` — 奖励向前传递机制

#### `attention.py` — `MultiHeadAttention`

- 多头注意力机制实现（参考 "Attention is all you need"）
- 支持自定义头数、输入/输出维度
- 支持 mask 和可选的注意力权重返回
- 支持批量维度自动展开

#### `conc.py` — `Concentration` / `ConcentrationHete`

**浓度机制模块**——本项目核心创新：
- `Concentration` — 标准浓度机制
  - QKV 注意力计算
  - Score-based 实体选择（聚焦于 top-K 实体）
  - 激励分支（Motivation Branch）+ 前向分支（Forward Branch）
  - 跳连支持 (`skip_connect`)
- `ConcentrationHete` — 异构浓度机制
  - 支持异构智能体之间的注意力

#### `mlp.py` — MLP网络层

```python
class SimpleMLP(nn.Module)    # 简单MLP
class ResLinear(nn.Module)     # 残差线性层
class LinearFinal(nn.Module)   # 最终线性层(特殊初始化)
```

- 支持 `DynamicNorm` 动态归一化
- 残差连接设计

#### `norm.py` — `DynamicNorm`

- **实时向量归一化**：在训练过程中动态更新均值和方差
- 支持排除 One-Hot 编码特征
- 支持排除 NaN 值
- 参数可随网络一起保存

#### `logit2act.py` — `Logit2Act`

- 将网络输出的 logits 转换为实际动作
- 支持多种采样策略：标准采样、Greedy、带温度参数
- 支持可用动作掩码 (`avail_act`)
- 计算动作对数概率和分布熵

#### `hyper_net.py` — `HyperNet`

- 超网络实现（类似 QMIX 的 mixing network）
- 使用 hyper_x 生成权重矩阵
- 双层超网络结构 (w1/b1 -> w2/b2)
- 支持残差连接

#### `ppo_sampler.py` — `TrajPoolSampler`

- 通用 PPO 训练数据采样器
- 支持自定义需求字典 (`req_dict`)
- 优势函数归一化
- Mini-batch 采样
- 支持行动屏蔽（avail_act）
- 防止显存溢出机制

#### `net_manifest.py` — 网络初始化清单

- 定义了网络中所有层的权重初始化策略
- 统一使用正交初始化
- 最终层使用较小的 gain (0.01)

#### `cython_func.pyx` — Cython 加速函数

- 使用 Cython 编写的性能关键函数
- 加速注意力计算、轨迹处理等耗时操作
- 通过 `pyximport` 自动编译加载

### 3.3 CoNC 核心算法 (ALGORITHM/conc/)

#### `foundation.py` — 算法入口

```python
class AlgorithmConfig:  # PPO配置
    gamma = 0.99; tau = 0.95
    train_traj_needed = 512
    upper_training_epoch = 4
    clip_param = 0.2; ppo_epoch = 16
    lr = 1e-4; entropy_coef = 0.05

class ReinforceAlgorithmFoundation(object):
    # 初始化网络、训练器、轨迹管理器
    # 加载检查点(checkpoint)
    # 通过 ShellEnvWrapper 与环境交互
```

- 创建 `Net` 网络（支持 Concentration）
- 创建 `PPO` 训练器
- 创建 `BatchTrajManager` 轨迹管理器
- 模型保存/加载

#### `net.py` — 神经网络架构

```
Net 网络结构:
├── 观测编码器 (Observation Encoder)
│   ├── DynamicNorm (动态归一化)
│   └── SimpleMLP (特征提取)
├── Actor 网络 (策略)
│   ├── Concentration 模块 (实体聚焦)
│   ├── GRU (时序记忆)
│   └── Linear -> Logits
├── Critic 网络 (价值)
│   ├── Concentration 模块 (实体聚焦)
│   ├── GRU (时序记忆)
│   └── Linear -> State Value
└── 可选: Self-Attention / Dual Concentration
```

#### `ppo.py` — PPO 训练器

```python
class PPO:
    def train_on_traj(self, traj_pool):
        # 1. 从轨迹池采样
        # 2. 计算 returns 和 advantages (GAE)
        # 3. PPO 裁剪目标
        # 4. 策略损失 + 价值损失 + 熵正则化
        # 5. 梯度裁剪
        # 6. 更新网络
```

- 实现标准 PPO-Clip 算法
- 支持小批量训练 (mini-batch)
- 价值损失系数、熵系数、梯度范数裁剪
- 支持 GPU 内存共享 (`GpuShareUnit`)

#### `shell_env.py` — `ShellEnvWrapper`

- 算法与环境之间的中介层
- 处理观测重复检测（`solve_duplicate`）
- 将零填充转为 NaN（用于归一化）
- 支持可用动作（`AvailActProvided`）
- 处理环境暂停（`ENV-PAUSE`）

---

## 四、算法执行流程

### 4.1 完整训练流程

```
1. 启动 main.py
   ├── 解析命令行参数 & JSONC 配置
   ├── 选择 GPU
   ├── 设置随机种子
   ├── 创建 SmartPool (共享内存进程池)
   └── 创建 Runner 实例

2. Runner.__init__()
   ├── 通过 make_parallel_envs() 创建并行环境
   ├── 创建 MMPlatform (多团队协调器)
   │   └── 根据 TEAM_NAMES 导入并初始化各团队算法
   └── 初始化 Runner 内部状态

3. Runner.run() 主循环
   for each frame:
   ├── [决策] platform_controller.act(runner_info)
   │   ├── 拆分各团队观测/奖励
   │   ├── ShellEnvWrapper 预处理观测
   │   ├── Net.forward() 前向传播 → 动作
   │   ├── Logit2Act.act() 采样动作
   │   └── 合并各团队动作
   ├── [步进] envs.step(actions_list)
   │   └── 并行环境中执行所有智能体的动作
   ├── [更新] update_runner(done, obs, reward, info)
   │   ├── 更新观测/奖励/状态
   │   ├── process_framedata() → 轨迹管理器
   │   │   └── mask_paused_env() → feed_traj()
   │   └── 每到达测试间隔 → 执行测试
   └── [训练] 当轨迹数量足够 →
       ├── BatchTrajManager 累积轨迹
       ├── PPO.train_on_traj() 训练
       │   ├── TrajPoolSampler 采样
       │   ├── GAE 计算优势
       │   ├── PPO Clip 目标
       │   └── 梯度更新
       └── 定期保存模型

4. 程序结束 → 清理共享内存
```

### 4.2 数据流图

```
环境(Env) ──obs/reward/done──┐
                              ▼
                    task_runner.update_runner()
                              │
                              ▼
                  multi_team._split_intel()
                          │
                          ▼
              ShellEnvWrapper.interact_with_env()
                          │
                          ▼
       ReinforceAlgorithmFoundation.interact_with_env_genuine()
                          │
                          ▼
                   Net.forward()  [推理]
                   ┌──────┬──────┐
                   │ Actor│Critic│
                   └──┬───┴──┬──┘
                      ▼      ▼
              Logit2Act.act()  value
                      │
                      ▼
        ┌──动作(action)──┐
        │                │
        ▼                ▼
   多团队合并 → envs.step()
        │
        ▼
   新的 obs/reward
        │
        ▼
   process_framedata()
        │
        ▼
   BatchTrajManager.feed_traj()
        │ (轨迹累积够后)
        ▼
   PPO.train_on_traj()
        │
        ▼
   更新 Net 参数
```

### 4.3 配置注入系统流程

```
JSONC 配置文件
    │
    ▼
config_args.prepare_args()
    │
    ├── 读取 JSONC 中的路径映射 (如 "ALGORITHM.conc.foundation.py->AlgorithmConfig")
    ├── 将配置键值注入到对应类的类属性上
    ├── 处理 ChainVar 依赖更新
    └── 将配置备份到 RESULT/{note}/experiment.json
    │
    ▼
GlobalConfig / AlgorithmConfig / ScenarioConfig
    │  (属性已被 JSONC 值覆盖)
    ▼
算法和环境直接读取配置属性
```

---

## 五、关键技术总结

### 5.1 透明参数注入系统 (Config Injection)

- **无需 `__init__` 参数传递**：直接在类上通过 `ClassName.attr = value` 注入
- JSONC 支持注释，便于实验管理
- 自动备份实验配置到对应结果目录

### 5.2 ChainVar 链式变量

- 定义：`test_interval_cv = ChainVar(lambda num_threads: 8*num_threads, chained_with=['num_threads'])`
- 行为：
  - 不覆盖：按公式自动跟随
  - 显式覆盖：覆盖优先，不触发链式更新
- 极大简化超参数管理

### 5.3 共享内存进程池 (SmartPool)

| 特性 | Linux | Windows |
|------|-------|---------|
| 通信方式 | 共享内存 (`shm_pool.pyx`) | 管道 (`win_pool.py`) |
| 效率 | 极高（零拷贝） | 一般 |
| 大数组传输 | 直接内存复制，无需 Pickle | 标准序列化 |
| Fold 机制 | 支持进程折叠 | 支持进程折叠 |

### 5.4 VHMAP 可视化系统

- **客户端渲染**：使用 Three.js，服务器仅需发送状态数据
- **低资源消耗**：服务器端无需渲染，减轻训练负载
- **网络友好**：支持 SSH 用户，Android 浏览器可访问
- **数据压缩**：使用 zlib 压缩数据流
- **交互功能**：拖拽、旋转、缩放、播放/暂停、帧步进等

### 5.5 轨迹管理 (Trajectory Management)

- **双轨迹类型**：普通轨迹 (`traj.py`) 和 GAE轨迹 (`traj_gae.py`)
- **自动裁剪**：根据 alive 掩码自动剔除无效时间步
- **奖励前推**：死亡帧的奖励前推到前一有效帧
- **数据完整性检查**：自动检测和跳过损坏数据

### 5.6 多团队对抗

- 支持多个算法团队在同一环境中对抗
- 自动拆分观测空间和奖励
- 可设置 `ActAsUnity` / `ObsAsUnity` / `RewardAsUnity` 标志
- 支持异构算法对抗

---

## 六、各种算法介绍

### 6.1 CoNC (Concentration Network) — 核心算法

**全称**: Concentration Network（浓度网络）

**原理**: CoNC 是一种专门为多智能体场景设计的注意力机制变体。其核心思想是让每个智能体"聚焦"于环境中最重要的 N 个实体（如最近的敌人/队友），并通过注意力机制提取相关信息。

**网络结构**:
1. **观测编码器**: 将原始观测映射到隐空间
2. **Concentration 模块**: 
   - Query-Key-Value 注意力计算
   - Score-based Top-K 选择
   - 激励分支: 生成全局上下文向量
   - 前向分支: 拼接 Top-K 实体特征
3. **GRU**: 时序记忆单元
4. **Actor/Critic**: 策略和价值头

**数学表达**:
```
Q = W_q * v_s
K = W_k * v_e
compatibility = Q * K^T / sqrt(d)
score = softmax(compatibility * mask)
Va = score * (W_v * v_e)
v_M = concat(v_s, Va) → motivate MLP
ve_C = gather Top-K(v_e, score)
v_C = concat(v_s, v_C) → forward MLP
```

### 6.2 CoNC 变体家族

| 变体 | 特点 |
|------|------|
| **conc** | 基础 CoNC 算法 |
| **conc_4hist** | 使用4步历史观测 |
| **conc_4hist_divtree2** | 引入划分树(Division Tree)网络结构 |
| **conc_4hist_hete** | 异构智能体支持 |
| **conc_4hist_hete_opt_small** | 异构优化版(小模型) |
| **conc_4hist_pr** | 引入 PR (Probability Ratio) 机制 |
| **conc_4hist_mathdb** | 集成数学数据库 |
| **conc_4hist_scdb** | SCDB 机制 |
| **conc_4hist_uhmap** | 适配 Unreal Engine 高保真环境 |
| **conc_mt** | 多团队版 CoNC |

### 6.3 PPO (Proximal Policy Optimization)

**位置**: `ALGORITHM/conc/ppo.py`, `ALGORITHM/common/ppo_sampler.py`

**实现特点**:
- PPO-Clip 版本
- 小批量采样 (Mini-batch SGD)
- 优势函数归一化
- 熵正则化防止策略过早收敛
- 梯度范数裁剪
- 支持 GAELAMBDA (GAE)

### 6.4 LLM RLHF (ChatGLM 强化学习微调)

**位置**: `ALGORITHM/llm/`

**核心类**: `LLM_Foundation` (继承 `RLAlgorithmBase`)

**设计思路**:
该模块将 HMAP 框架扩展到了大语言模型领域，使用强化学习（PPO）对 ChatGLM-6B 进行 RLHF 微调。它将 LLM 的生成过程建模为一个多智能体强化学习问题，其中每个生成步骤相当于智能体的一个决策步骤。

**网络架构**:
```
LLM_Foundation:
├── Actor (策略模型)
│   └── ChatGLM-6B (完整模型，部分层可训练)
│       ├── lm_head (可训练)
│       ├── transformer.layers[:2] (可训练)
│       └── 其余层冻结
├── Reference Model (参考模型)
│   └── ChatGLM-6B (完全冻结)
│       └── 用于 KL 散度约束
├── Critic (价值模型)
│   └── ChatGLMCritic (浅层 ChatGLM + Linear 输出头)
│       ├── ChatGLM (仅保留前 1/14 层)
│       └── nn.Linear → tanh → scalar value
├── Reward Model
│   └── RewardBySimilarity (基于 BERT 的语义相似度)
│       ├── shibing624/text2vec-base-chinese
│       ├── 余弦相似度 + Jaccard 系数
│       └── 与 good_answers / bad_answers 比较
└── Optimizer: Adam
```

**训练流程**:
```
1. 从数据集采样 Q&A 对
2. Actor (ChatGLM) 对问题生成回答 (beam search / greedy)
3. 计算生成序列的对数概率 log_probs
4. Reference Model 计算 KL 散度约束
5. Reward Model (BERT) 将生成文本与 good/bad answers 比较得出奖励
6. Critic 计算状态价值
7. GAE 计算优势函数
8. PPO 更新 Actor 和 Critic
```

**关键技术细节**:
| 组件 | 说明 |
|------|------|
| **ChatGLM-6B** | 主干模型，冻结大部分层，仅训练 lm_head + 前2层 |
| **ChatGLMCritic** | 裁剪版 ChatGLM (1/14 层) + Linear 输出，节省显存 |
| **RewardBySimilarity** | 基于 BERT text2vec，结合余弦相似度 + Jaccard 系数 |
| **KL 散度约束** | 限制策略更新幅度，防止退化 |
| **GAE** | 广义优势估计，降低方差 |
| **数据集** | JSON 格式 Q&A 配对，含 good_answers 和 bad_answers |

### 6.4.1 RLHF 对 ChatGLM 源码的关键改造

RLHF 训练需要在 `ALGORITHM/llm/chatglm1_modify/` 中对官方 ChatGLM-6B 源码进行以下改造：

#### `modeling_chatglm.py` 改造（最核心）

| 改造点 | 文件位置 | 用途 |
|--------|---------|------|
| **1. `prepare_inputs_for_generation` 方法** | `ChatGLMForConditionalGeneration` 类 ⭐ | **PPO 的核心依赖**。RL 训练中需要将"完整序列（含生成内容）"再次输入模型，计算所有位置的新 log_probs。该方法在以下两种模式间切换：`past=None` 时传完整序列（用于 log_probs 计算），`past=有值` 时只传最后一步（用于自回归生成采样新回答）。 |
| **2. `training_para_list` 属性** | `ChatGLMForConditionalGeneration` 类 | 由 `bridge_llm.py` 在 `load_llm_model()` 中设置。仅 `lm_head` + 前 2 层 transformer 可训练，其余 26 层冻结，实现**参数量高效微调**。 |
| **3. 模型层裁剪切片的兼容性** | `ChatGLMModel.layers` 为 `ModuleList` | 允许外部代码通过 `model.layers = model.layers[:layers_keep]` 截断层数。用于构建裁剪版 `ChatGLMCritic`（仅保留 1/14 ≈ 2 层）。 |
| **4. `forward` 输出 logits 的格式** | `ChatGLMForConditionalGeneration.forward` | 返回 `(batch, seq_len, vocab_size)` 的 lm_logits，`get_log_probs_with_input_ids()` 通过 log_softmax + gather 计算 per-token log_prob。 |
| **5. 半精度默认设置** | `ChatGLMModel.params_dtype = torch.half` | 所有参数以 float16 加载，节省约 50% 显存（多模型并行 RLHF 的关键）。 |

#### `tokenization_chatglm.py` 改造

| 改造点 | 用途 |
|--------|------|
| **1. `padding_side="left"`（左侧填充）⭐** | **RLHF 生成回答时必需**。左侧 padding 确保 batch 中所有序列在右侧对齐，模型从最后一个有效 token 开始生成。若右侧 padding，模型会先生成 pad token。 |
| **2. 自定义 `_pad` 方法同时填充 position_ids** | ChatGLM 使用 2D position_ids（位置编码 + 块内位置编码），需要与 input_ids 同步左侧填充。 |
| **3. `model_input_names = ["input_ids", "attention_mask", "position_ids"]`** | 显式声明模型需要三个输入，`_pad` 方法会根据输入生成 position_ids。 |

#### `configuration_chatglm.py` 改造

| 改造点 | 用途 |
|--------|------|
| **1. `pre_seq_len` / `prefix_projection` 参数** | P-Tuning v2 支持（保留兼容，RLHF 中未使用）。 |
| **2. `quantization_bit` 参数** | 量化位数支持（用于 QLoRA 训练）。 |
| **3. `use_cache=False` 默认值** | 默认关闭 KV cache（RL 训练中通过 `prepare_inputs_for_generation` 手动控制）。 |

#### `quantization.py` 改造

| 改造点 | 用途 |
|--------|------|
| **1. Int4/Int8 量化支持（与官方一致）** | 用于 QLoRA 训练场景（4-bit 量化 + LoRA adapter），RLHF 的直接 PPO 训练中不启用。 |

**改造的核心逻辑图示：**
```
               PPO 计算 π_new(a|s) 需要完整序列前向
                           │
                           ▼
         prepare_inputs_for_generation(past=None)
                           │
         ┌─────────────────┴─────────────────┐
         │                                   │
   完整序列前向                          自回归生成
   (计算所有位置的 logits)              (只传入最后一步)
         │                                   │
         ▼                                   ▼
   get_log_probs_with_input_ids()       model.generate()
   → per-token log_prob                 → 采样新回答
         │                                   │
         └─────────────────┬─────────────────┘
                           ▼
                   PPO ratio = exp(new_log_probs - old_log_probs)
```

### 6.4.2 RLHF 训练的本质：自然语言生成偏好对齐

通过分析 `ALGORITHM/llm/` 的完整训练代码，可以明确 RLHF 在此项目中的训练目标。

#### 训练了什么参数？

```python
# ALGORITHM/llm/bridge_llm.py → load_llm_model()
model.lm_head.requires_grad_(True)          # 语言模型输出头（可训练）
for i, layer in enumerate(model.transformer.layers):
    if i < 2:
        layer.requires_grad_(True)          # 前 2 层浅层编码（可训练）
# 其余 26 层全部冻结（参数不变）
```

仅训练 **lm_head** 和前 **2 层** transformer，占总参量的极小比例（绝大多数参数冻结）。

#### 训练流程中各组件的工作

| 环节 | 代码位置 | 实际行为 | 训练的是什么 |
|------|---------|---------|------------|
| **Actor 生成** | `model.generate()` | ChatGLM 自回归逐 token 生成回答文本 | **自然语言生成** |
| **奖励信号** | `RewardBySimilarity.forward()` | BERT 将生成文本编码为语义向量，与 good_answers 算余弦相似度，与 bad_answers 算 Jaccard 距离 | **语义相似度匹配** |
| **PPO 更新** | `ppo()` → `ratio * advantages` | 比较新旧策略的 log_probs → 裁剪 surrogate loss → 更新 lm_head + 前 2 层 | **调整词汇选择偏好** |
| **训练数据** | `profile_instance.json` | `{"question": "...", "good_ans": ["跃渊是我的主人。"], "bad_ans": ["我不知道"]}` | **Q&A 偏好配对** |

#### 这不是什么训练

| ❌ 不是 | 理由 |
|---------|------|
| **不是 SKILL 调用训练** | 代码中没有任何 function calling、tool use、API 调用或知识库检索机制 |
| **不是事实知识注入** | 训练数据仅提供了"偏好方向"，没有注入新的知识（知识仍然在冻结的 26 层中） |
| **不是推理能力增强** | 奖励模型仅判断语义相似度，不评估逻辑推理的正确性 |
| **不是上下文学习** | no-shot / few-shot prompt 调优不在本框架范围内 |

#### 这是：自然语言生成偏好对齐

**结论：这个 RLHF 训练改变的是 LLM 的"表达风格偏好"——让模型学会说"像好答案"风格的话，不说"像坏答案"风格的话。**

具体来说：
1. Actor 生成一段文字 → BERT 判断它与好答案还是坏答案更像 → 生成奖励
2. PPO 根据奖励调整 lm_head 的 logits 分布 → 下次遇到类似问题，更倾向于输出与好答案语义相似的词汇序列
3. 这仍然完全在 **NLG（自然语言生成）** 的范畴内——模型在学*"什么风格的文本受欢迎"*，而不是在学调用外部工具或执行结构化推理

如果想训练 SKILL 调用，需要额外实现：function calling 的数据构造、工具调用的执行环境、以及"是否成功调用工具"的奖励信号，这些在 ALGORITHM/llm/ 中均不存在。



### 6.5 Multi-LLM 多语言模型强化学习

**位置**: `ALGORITHM/multi_llm/`

**核心类**: `LLM_Foundation` (多实例版本, `foundation.py` / `foundation3.py`)

**设计思路**:
在 `ALGORITHM/llm/` 单 LLM 框架基础上扩展为**多 LLM 实例**并行框架。同时维护多个 ChatGLM 实例作为 Actor，支持更复杂的多模型交互策略。

**扩展功能**:
| 文件 | 说明 |
|------|------|
| `foundation.py` | 多 LLM 基础入口，管理多个 ChatGLM 实例 |
| `foundation3.py` | 多 LLM V3 版本入口 |
| `bridge_llm.py` | LLM 模型加载桥接，支持多实例并发 |
| `json_io.py` | JSON 格式 I/O 工具，处理结构化数据交换 |
| `llm_operators.py` | LLM 算子工具，封装生成/推理通用操作 |
| `llm_util_base.py` | LLM 工具基类，提供共享基础设施 |
| `component/` | LLM 组件模块，存放子组件 |
| `temp.py` | 奖励模型、GAE、RLHF 辅助函数 |

### 6.6 其他算法模块

| 算法 | 说明 |
|------|------|
| **llm** | ChatGLM RLHF (强化学习微调大语言模型) |
| **multi_llm** | 多 LLM 实例并行 RLHF 框架 |
| **coop_space** | 协作空间算法 |
| **coop_space_forwarding** | 协作空间+信息转发 |
| **experimental_coopspace_vma_varnet** | VMA (Value-Masked Attention) + VarNet |
| **formation_reinforce** | 编队强化学习 |
| **hete_league** | 异构联盟 |
| **hete_league_forward** | 异构联盟+信息转发 |
| **hete_league_hn** | 异构联盟+超网络 |
| **hete_league_onenet** | 异构联盟+单网络 |
| **iagent_trim_debug** | 智能体裁剪与调试 |
| **MACA** | 多智能体协作算法 |
| **mappo_compat** | MAPPO 框架兼容适配 |
| **ppo_ma** | 多智能体 PPO |
| **ppo_ma_mathdb** | PPO + 数学数据库 |
| **pymarl2_compat** | PyMARL2 框架兼容适配 |
| **random** | 随机策略 (Script AI) |
| **script_ai** | 脚本化人工策略 |
| **stable_baselines3** | Stable Baselines3 兼容适配 |
| **experimental_conc_mt_fuzzy_agent_wise** | 模糊控制器多团队 |

### 6.7 第三方框架集成

| 框架 | 路径 | 说明 |
|------|------|------|
| **PyMARL2** | `THIRDPARTY/pymarl2/` | 通过子进程运行 PyMARL2 算法 |
| **MAPPO** | `THIRDPARTY/mappo/` | 多智能体 PPO |
| **CASMOPOLITAN** | `THIRDPARTY/casmopolitan/` | SAT/MAX-SAT 求解器 |
| **TRL** | `THIRDPARTY/trl/` | Transformer RL |

---

## 七、支持的环境 (MISSIONS)

| 环境 | 路径 | 说明 |
|------|------|------|
| **DCA Collective Assault** | `MISSION/collective_assault/` | AAAI 2022 论文环境：多智能体集体突袭 |
| **StarCraft II (SMAC)** | `MISSION/starcraft/` | 星际争霸 II 微观管理 |
| **Air Fight** | `MISSION/air_fight/` | 空战环境 |
| **Multi-Agent Particle (SR)** | `MISSION/sr_tasks/` | 粒子世界(猎手-入侵者、货物运输) |
| **Unreal Engine (UHMap)** | `MISSION/uhmap/` | 高保真 UE 环境 |
| **BVR Simulation** | `MISSION/bvr_sim/` | 超视距空战仿真 |
| **Math Game** | `MISSION/math_game/` | 数学游戏 |
| **Unity Game** | `MISSION/unity_game/` | Unity 游戏 |
| **LLM Trainer** | `MISSION/llm_trainer/` | LLM 训练/RLHF环境 (与 `ALGORITHM/llm/` 配合) |
| **Native Gym** | `MISSION/native_gym/` | OpenAI Gym 接口 |

---

## 八、论文支持

### AAAI 2022 — DCA: Decentralized Collective Assault
- **环境**: 多智能体集体突袭
- **算法**: CoNC (Concentration Network)
- **特点**: 去中心化、大规模智能体（50v50, 100v100）

### IJCNN 2022
- **Anti-Invasion Interception**: 入侵拦截
- **Hazardous Cargo Transport**: 危险货物运输
- **环境**: SR-Tasks 粒子世界

---

## 九、Docker 与部署

| 支持 | 说明 |
|------|------|
| **Docker** | 官方镜像 `fuqingxu/hmp:latest` |
| **无 Docker** | 参见 `DOCS/setup_no_docker.md` |
| **Unreal Engine** | 参见 `DOCS/setup_ue_docker.md` |
| **Windows** | 不推荐，但可通过 pip 安装依赖 |

---

*本报告由 AI 辅助生成，基于 HMAP 项目源码分析。*
*项目主页: https://github.com/binary-husky/hmp2g*
