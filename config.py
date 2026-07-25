import time
import numpy as np
from UTIL.colorful import *
from UTIL.config_args import ChainVar



'''
    GlobalConfig: 全局配置类，会被来自 JSONC 文件的新配置覆盖（注入）。
    （例如，通过 ```python main.py --cfg example.jsonc``` 覆盖配置）
    （如类名所示，ChainVar 会随着其 "chained_with" 指定的变量变化而自动变化）
    （详见 UTIL.config_args 了解这一高级机制的实现细节）

    * 重要配置项说明：
        - align_episode (True/False):
            对齐模式下，所有线程同步开始新 episode。
            即先结束的环境线程需要等待其他线程结束后才能重新开始。
            若设为 False，线程之间互不等待，环境结束后立即 reset。

        - note (str):
            实验名称。note 决定了实验结果存储的位置。
            例如 note='conc'，则所有实验结果保存在 RESULT/conc/* 下，
            包括图像、保存的 PyTorch 模型等。

        - env_name:
            选择要使用的任务/环境。
            参见 ./MISSION/env_router.py 中的环境字典。

        - env_path:
            所选任务的路径。实际上 HMP 不需要此设置，
            它仅用于双重检查是否选对了任务环境。

    * 为什么算法选择不在这里？
        是任务（环境）来选择算法！请前往任务配置。
        重要记忆：
            - HMP 选择任务，
            - 任务选择算法。
        实际上，如果一个环境中有两个团队，
        你可以选择两种不同的算法在同一环境中对抗！
            - 请前往 ./MISSION/env_router.py 查看任务 ScenarioConfig 的定义，
            - 设置 TEAM_NAMES 包含你喜欢的算法路径。
'''


class GlobalConfig(object): # ADD_TO_CONF_SYSTEM //DO NOT remove this comment//
    """全局配置类：存储所有实验/训练的超参数和运行设置

    该类在启动时由 prepare_args() 初始化，随后会被 JSONC 配置注入覆盖。
    所有属性均为类变量，可通过 cfg.xxx 直接访问。
    其中 ChainVar 类型的属性会随其依赖的变量自动更新。
    """
    align_episode = True                                # ! 对齐模式：所有线程同步开始/结束 episode，请优先理解此设置

    env_name = 'sr_tasks->cargo'                        # 环境名称，参见 ./MISSION/env_router.py
    env_path = 'MISSION.sr_tasks.multiagent.cargo'      # 环境模块路径，双重检查防止选错
    draw_mode = 'OFF'                                   # 绘制模式：'Img'（图像）、'Threejs'（3D）、'Web'（网页）、'Native'（原生）
    activate_logger = True                              # 是否激活数据记录器（不使用 TensorBoard）
    data_logger = 'auto load, do not change this var!'  # 数据记录器实例，由系统自动加载，请勿手动修改
    resume_mod = False                                  # 是否恢复之前未完成的训练
    mt_act_order = 'old_method'                         # 多团队动作顺序模式（旧方法）
    mt_parallel = False                         # 是否启用多团队并行模式

    seed = np.random.randint(0, 100000)                 # 随机数种子（numpy 和 pytorch 共用）

    # ! 注意：note 也决定了实验日志的存储路径，通常为 ./RESULT/$note/*
    note = 'more_testing'                               # 实验备注名，建议注明本次训练的目的
    logdir = './RESULT/%s/'%note                        # 日志存储目录
    logdir_cv = ChainVar(lambda note: './RESULT/%s/'%note, chained_with=['note'])  # 链式变量：随 note 自动更新 logdir
    recall_previous_session = False                     # 是否继续之前中断的训练

    test_only = False                                   # 仅测试模式（不训练），控制发送给算法侧的标志位
    test_logger = 'test_only_profile.txt'               # 测试日志路径（实验性功能，记录胜率到文件）

    device = 'cuda'                                     # 设备选择：'cpu'（无GPU）、'cuda'（自动选择GPU）、'cuda:3'（手动指定GPU）
    gpu_party = 'off'                                   # GPU 分区：多个训练进程可共享同一 GPU 显存
    manual_gpu_ctl = False                              # 自动变量，请勿手动修改
    gpu_fraction = 1.0                                  # GPU 显存使用上限比例，例如 0.5 表示最多使用一半显存

    num_threads = 64                                    # 并行运行的环境数（每个 env 称为一个 "thread"）
    fold = 1                                            # 每个 Linux 进程可处理多个 env（thread），实际进程数 = num_threads // fold
                                                        # 这种 "折叠" 设计是为了 IPC 效率，感谢 Python GIL 带来的这种奇怪设计...

    n_parallel_frame = int(5e6)                         # 总帧数（每帧所有并行环境同时前进一步）
    max_n_episode = int(2e5)                            # 最大 episode 数

    use_float64 = False                                 # 是否在 numpy->tensor 转换时强制使用 float64

    interested_team = 0                                 # 关注的团队编号，用于奖励记录
    interested_agent_num = 50                           # 关注的智能体数量
    interested_agent_uid = range(0,50)                  # 关注的智能体索引列表
    interested_agent_uid_cv = ChainVar(lambda interested_agent_num:range(0,interested_agent_num), chained_with=['interested_agent_num'])  # 链式变量

    report_reward_interval = num_threads                # 奖励报告间隔（步数）
    report_reward_interval_cv = ChainVar(lambda num_threads:num_threads, chained_with=['num_threads'])  # 链式变量

    train_time_testing = True                           # 是否允许在训练过程中定期测试策略
    test_interval = 32*num_threads                      # 测试间隔（episode 数）
    test_interval_cv = ChainVar(lambda num_threads:4*num_threads, chained_with=['num_threads'])  # 链式变量

    test_epoch = 32 if num_threads <= 32 else num_threads    # 每次测试运行的 episode 数
    test_epoch_cv = ChainVar(lambda num_threads: 32 if num_threads <= 32 else num_threads, chained_with=['num_threads'])  # 链式变量

    ScenarioConfig = 'This ScenarioConfig var will be automatically linked to task configuration later in ./MISSION/env_router.py'


    backup_files = []                                   # 需要备份的文件列表（每次运行前自动备份）
    hmap_logger = None                                  # 全局日志记录器
    heartbeat_on = True                                 # 是否显示命令行心跳动画，表示环境正在运行

    cfg_ready = False                                   # DO NOT change! 当 JSON 配置全部加载完成后自动设为 True

    # ! 将 "./RESULT/$note" 上传到数据存储服务器
    allow_res_upload = True                             # 退出时是否上传结果到数据服务器
    upload_after_test = False                           # 测试完成后是否上传结果到数据服务器
    machine_info = 'auto load, do not change this var!'
    remote_server_ops = ""
    # KEY = {"addr": None, "usr":None, "pwd":None}        # 数据存储服务器的 IP 地址、用户名和密码
