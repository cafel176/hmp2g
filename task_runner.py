"""
    Author: Fu Qingxu,CASIA
    Description: HMP 任务运行器，协调环境和算法之间的交互流程
    阅读前的说明：
    HMP 任务运行器有两种工作模式：
        self.align_episode = False（非对齐模式）：线程在终止状态时立即重新开始，线程之间互不等待
        self.align_episode = True（对齐模式）：线程在终止状态时暂停，等待所有线程都终止后统一重置

    核心循环（run 方法）：
        步骤1: 获取动作（连接算法层）
        步骤2: 环境步进（连接环境层）
        步骤3: 更新观测和奖励（为下一轮做准备）

    测试流程：
        每隔 test_interval 个 episode 启动一次测试运行，评估当前策略性能。
        测试流程与训练流程镜像对称，使用独立的测试环境实例。
"""

import time, os
import numpy as np
from UTIL.colorful import *
from UTIL.exp_helper import upload_exp
from config import GlobalConfig as cfg
from MISSION.env_router import make_parallel_envs

class Runner(object):
    """
    任务运行器：HMP 的核心协调类

    职责：
        - 管理训练和测试的主循环
        - 协调环境（MISSION层）和算法（ALGORITHM层）之间的数据流
        - 监控训练进度（帧数、episode数、奖励、胜率等）
        - 定期触发测试运行评估算法性能

    关键属性：
        process_pool:       SmartPool 共享内存进程池
        envs:               并行环境实例集合
        platform_controller: MMPlatform 多团队协调控制器
        info_runner:        实时运行信息字典（观测、奖励、状态等）
        align_episode:      是否启用 episode 对齐模式
        current_n_frame:    当前已运行的总帧数
        current_n_episode:  当前已完成的总 episode 数

    工作流程：
        1. __init__: 初始化环境、控制器、监控变量
        2. run: 主循环，重复"决策-步进-更新"过程
        3. 每隔 test_interval 个 episode 启动一次测试运行
        4. conclude_experiment: 实验结束时的收尾工作
    """
    def __init__(self, process_pool):
        """初始化 Runner

        参数：
            process_pool: SmartPool 进程池实例，用于并行环境
        """
        self.process_pool = process_pool
        self.envs = make_parallel_envs(process_pool)          # 创建并行环境集合
        self.mcv = self.get_a_logger(cfg.note)                # 初始化多智能体静默日志记录器
        # 根据配置选择串行或并行的多团队协调器
        if cfg.mt_parallel: from multi_team_parallel import MMPlatform  # 并行决策模式
        else:               from multi_team          import MMPlatform
        self.platform_controller = MMPlatform(self.mcv, self.envs)  # 创建平台控制器（负责团队间信息隔离和协调）
        self.info_runner = {}                                       # 实时运行信息字典（观测、奖励、环境状态等）
        self.n_agent  =  sum(cfg.ScenarioConfig.N_AGENT_EACH_TEAM)  # 所有团队的总智能体数量
        self.n_team  =   len(cfg.ScenarioConfig.N_AGENT_EACH_TEAM)  # 团队数量
        # 环境是否以团队为单位而非智能体为单位给出奖励
        self.RewardAsUnity = False
        if hasattr(cfg.ScenarioConfig, 'RewardAsUnity'):
            self.RewardAsUnity = cfg.ScenarioConfig.RewardAsUnity
        # 测试环境是否可以在空闲时休眠以节省内存
        self.test_env_sleepy = False
        if hasattr(cfg.ScenarioConfig, 'CanTurnOff'):
            self.test_env_sleepy = cfg.ScenarioConfig.CanTurnOff
        self.n_thread = cfg.num_threads
        self.n_frame =  cfg.n_parallel_frame
        self.note =     cfg.note   # 实验备注
        self.hb_on =    cfg.heartbeat_on and stdout.isatty()    # 是否显示环境步进的心跳动画
        self.current_n_frame = 0
        self.current_n_episode = 0
        self.max_n_episode = cfg.max_n_episode
        # 关注智能体的奖励监控
        self.train_time_testing = cfg.train_time_testing
        self.test_interval = cfg.test_interval
        self.test_only = cfg.test_only
        self.align_episode = cfg.align_episode
        self._exit_early_ = False
        self._init_interested_agent_logging()

    # -------------------------------------------------------------------------
    # ------------------------------ 主训练循环 -------------------------------
    # -------------------------------------------------------------------------
    def run(self):
        """主训练循环：重复"算法决策 -> 环境步进 -> 状态更新"三步骤

        核心流程：
            1. 初始化所有环境，重置 info_runner 状态
            2. 计时器开始
            3. 循环执行：
               a) platform_controller.act()：调用算法获取动作（连接算法层）
               b) envs.step()：执行动作，环境前进一步（连接环境层）
               c) update_runner()：更新观测、奖励、done 状态，处理 episode 结束和测试触发
            4. 当达到最大帧数或收到提前退出信号时结束循环
        """
        # all item in self.info_runner: shape =(n_thread, n_agent/n_team, ...)
        self.init_runner()
        # test machine performance
        tic = time.time()
        # start simulation
        for cnt in range(self.n_frame):
            # line 1: get action, block infomation access between teams (LINK to ARGORITHM)
            # (The controller can also handle algorithm internal state loopback by following simple rules)
            actions_list, self.info_runner = self.platform_controller.act(self.info_runner)
            # line 2: multi-thread environment step (LINK to MISSION)
            # (When thread align is needed, NaN actions will be used to make envs freeze for a step)
            obs, reward, done, info = self.envs.step(actions_list)
            # line 3: prepare obs and reward for next round
            # (If required, a test run will be started at proper time)
            self.info_runner = self.update_runner(done, obs, reward, info)
            toc=time.time(); dt = toc-tic; tic = toc
            # 显示 FPS 和心跳动画（仅当终端支持时）
            if self.hb_on: print('\r [task runner]: FPS %d, episode steping %s       '%(
                self.get_fps(dt), self.heartbeat()), end='', flush=True)
            if self._exit_early_: print('exit_early'); break
        # All task done! Time to shut down
        return

    def init_runner(self):
        """初始化 info_runner 字典：重置所有环境并设置初始状态

        初始化内容：
            - 测试标志位
            - 奖励和胜率记录列表
            - 观测、环境信息、reset 状态
            - 暂停标志（对齐模式使用）
            - 步数计数器、奖励累加器、episode 计数器
        """
        self.info_runner['Test-Flag'] = self.test_only  # 当前是否为测试模式
        self.info_runner['Recent-Reward-Sum'] = []      # 最近的奖励总和列表
        self.info_runner['Recent-Win'] = []             # 最近的胜负记录
        self.info_runner['Recent-Team-Ranking'] = []    # 最近的团队排名记录
        obs_info = self.envs.reset() # 第一次重置环境（后续由环境自动管理）
        # 解析重置返回的观测和环境信息
        self.info_runner['Latest-Obs'], self.info_runner['Latest-Team-Info'] = obs_info if isinstance(obs_info, tuple) else (obs_info, None)
        self.info_runner['Env-Suffered-Reset'] = np.array([True for _ in range(self.n_thread)])  # 环境刚经历了 reset
        self.info_runner['ENV-PAUSE']          = np.array([False for _ in range(self.n_thread)])  # 环境是否暂停
        self.info_runner['Current-Obs-Step']   = np.array([0 for _ in range(self.n_thread)])     # 当前 episode 已进行的步数
        self.info_runner['Latest-Reward']      = np.zeros(shape=(self.n_thread, self.n_agent))    # 最近一步的奖励
        self.info_runner['Latest-Reward-Sum']  = np.zeros(shape=(self.n_thread, self.n_agent))    # 当前 episode 累积奖励
        self.info_runner['Thread-Episode-Cnt'] = np.array([0 for _ in range(self.n_thread)])     # 每个线程完成的 episode 数
        for i in range(self.n_team): self.info_runner[f't{i}_win_cnt_avg'] = []                   # 各团队的胜率历史
        # 如果奖励以团队为单位，调整奖励数组的形状
        if self.RewardAsUnity:
            self.info_runner['Latest-Reward']  = np.zeros(shape=(self.n_thread, self.n_team))
            self.info_runner['Latest-Reward-Sum'] = np.zeros(shape=(self.n_thread, self.n_team))
        return

    def update_runner(self, done, obs, reward, info):
        """更新运行状态：处理环境步进后的数据，处理 episode 结束和测试触发

        参数：
            done:   shape=(n_thread, n_agent/n_team)，布尔数组，表示各线程各智能体是否完成
            obs:    shape=(n_thread, n_agent/n_team, obs_dim)，环境返回的新观测
            reward: shape=(n_thread, n_agent/n_team)，环境返回的奖励
            info:   shape=(n_thread,)，每个线程的额外信息字典

        处理逻辑：
            1. 更新非暂停线程的观测、环境信息、奖励和步数
            2. 遍历每个线程，检查是否 done
            3. 如果 done：记录累积奖励、胜负信息、更新计数器
            4. 对齐模式下，done 的线程标记为暂停（等待其他线程）
            5. 定期报告关注智能体的奖励
            6. 到达测试间隔时启动测试运行
            7. 对齐模式下，所有线程都 done 后统一解除暂停
            8. 达到最大 episode 数时设置提前退出标志
        """
        P = self.info_runner['ENV-PAUSE']  # 暂停标志数组
        R = ~P                              # 运行中的线程（未暂停）
        assert info is not None
        # 首次更新时初始化 Latest-Team-Info
        if self.info_runner['Latest-Team-Info'] is None: self.info_runner['Latest-Team-Info'] = info
        # 仅更新运行中线程的数据（暂停线程保留最后状态）
        self.info_runner['Latest-Obs'][R] = obs[R]
        self.info_runner['Latest-Team-Info'][R] = info[R]
        self.info_runner['Latest-Reward'][R] = reward[R]    # note, reward shape: (thread, n-team\n-agent)
        self.info_runner['Latest-Reward-Sum'][R] += reward[R]  # 累加当前 episode 的奖励
        self.info_runner['Current-Obs-Step'][R] += 1
        for i in range(self.n_thread):
            # 判断环境是否 reset：当所有智能体都 done 时为 True
            self.info_runner['Env-Suffered-Reset'][i] = done[i].all()
            # 如果线程已暂停，或者环境未 reset，跳过后续处理
            if P[i] or (not self.info_runner['Env-Suffered-Reset'][i]): continue
            # 否则，环境刚刚 reset（当前 episode 结束）
            # 累加总帧数
            self.current_n_frame += self.info_runner['Current-Obs-Step'][i]
            self.current_n_episode += 1
            # 记录该 episode 的累积奖励
            self.info_runner['Recent-Reward-Sum'].append(self.info_runner['Latest-Reward-Sum'][i].copy())
            term_info = self.info_runner['Latest-Team-Info'][i]
            # 记录胜负信息（单团队场景）或团队排名（多团队场景）
            win = 1 if 'win' in term_info and term_info['win']==True else 0
            self.info_runner['Recent-Win'].append(win)
            if 'team_ranking' in term_info:
                self.info_runner['Recent-Team-Ranking'].append(term_info['team_ranking'].copy())
            # 重置该线程的累积奖励和步数计数器
            self.info_runner['Latest-Reward-Sum'][i] = 0
            self.info_runner['Current-Obs-Step'][i] = 0
            self.info_runner['Thread-Episode-Cnt'][i] += 1
            # 对齐模式：暂停已完成的线程，等待其他线程完成
            if self.align_episode: self.info_runner['ENV-PAUSE'][i] = True
            # 定期报告关注智能体的奖励和胜率
            if self.current_n_episode % self.report_interval == 0:
                self._checkout_interested_agents(self.info_runner)  # 监控指定智能体的奖励
                # 清空近期记录列表，为下一个报告周期做准备
                self.info_runner['Recent-Reward-Sum'] = []
                self.info_runner['Recent-Win'] = []
                self.info_runner['Recent-Team-Ranking'] = []
            # 判断是否到达测试间隔，启动一次测试运行
            if self.train_time_testing and (not self.test_only) and (self.current_n_episode % self.test_interval == 0):
                # 测试前通知算法准备
                self.platform_controller.before_terminate(self.info_runner)
                self.start_a_test_run()
        # 对齐模式：所有线程都暂停（即全部完成），则统一解除暂停，开始新一轮
        if self.align_episode and self.info_runner['ENV-PAUSE'].all():  self.info_runner['ENV-PAUSE'][:] = False
        # 当完成的 episode 数超过上限时，设置提前退出标志
        if self.current_n_episode >= self.max_n_episode: self._exit_early_ = True
        return self.info_runner




    # ------------------------------------------------------------------------------------------------------------------------------------------
    # ------------------------------------------ 测试运行流程（与训练流程几乎镜像对称）----------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------------------------------
    # -- 以下代码理论上可与训练流程合并以简化，                                       --
    # -- 但为了便于阅读和调试，决定保持独立。                                        --
    if cfg.train_time_testing:
        def start_a_test_run(self):
            """启动一次测试运行

            测试流程与训练流程相似，但使用独立的测试环境实例 (test_envs)，
            且不更新策略（仅评估当前策略的性能）。
            测试完成后记录胜率和平均奖励，并通过 platform_controller 通知各算法。

            流程：
                1. 初始化测试环境（如尚未创建）
                2. 循环运行直到达到 test_epoch 个 episode
                3. 测试结束后记录奖励和胜率
                4. 通知各算法测试结果
                5. 如果支持休眠，让测试环境休眠以释放资源
            """
            print靛('\r[task runner]: test run started!')
            self.init_test_runner()
            # loop until all env is done
            assert cfg.test_epoch%self.n_thread == 0, ('please set test_epoch as (n_thread * N)!')
            num_runs = cfg.test_epoch // self.n_thread
            print靛('\r[task runner]: test run is going to run %d episode'%cfg.test_epoch)
            while True:
                actions_list, self.test_info_runner = self.platform_controller.act(self.test_info_runner)
                obs, reward, done, info = self.test_envs.step(actions_list)
                self.test_info_runner = self.update_test_runner(done, obs, reward, info)
                if self.hb_on: print('\r [task runner]: testing %s  '%self.heartbeat(
                    style=3, beat=self.test_info_runner['Current-Obs-Step']), end='', flush=True)
                # If the test run reach its end, record the reward and win-rate:
                if (self.test_info_runner['Thread-Episode-Cnt']>=num_runs).all():
                    # get the reward average
                    t_win_rates, t_rewards = self._checkout_interested_agents(self.test_info_runner, testing=True)
                    self.platform_controller.before_terminate(self.test_info_runner)
                    self.platform_controller.notify_teams('test done', win_rate=t_win_rates, mean_reward=t_rewards)
                    # close all
                    if self.test_env_sleepy: self.test_envs.sleep()
                    return
        def init_test_runner(self):
            """初始化测试运行器的 info_runner 字典

            与 init_runner() 类似，但使用 test_envs 测试环境实例。
            如果测试环境尚未创建，则创建一个新的并行环境实例。
            """
            if not hasattr(self, 'test_envs'):
                self.test_envs = make_parallel_envs(self.process_pool, marker='test') # 平行环境
            self.test_info_runner = {}  # 实时运行信息字典
            self.test_info_runner['ENV-PAUSE'] = np.array([False for _ in range(self.n_thread)])
            self.test_info_runner['Test-Flag'] = True
            self.test_info_runner['Recent-Win'] = []
            self.test_info_runner['Recent-Reward-Sum'] = []
            self.test_info_runner['Recent-Team-Ranking'] = []
            test_obs_info = self.test_envs.reset() # assume only the first time reset is manual
            self.test_info_runner['Latest-Obs'], self.test_info_runner['Latest-Team-Info'] = test_obs_info if isinstance(test_obs_info, tuple) else (test_obs_info, None)
            self.test_info_runner['Env-Suffered-Reset'] = np.array([True for _ in range(self.n_thread)])
            self.test_info_runner['Latest-Reward'] = np.zeros(shape=(self.n_thread, self.n_agent))
            self.test_info_runner['Latest-Reward-Sum'] = np.zeros(shape=(self.n_thread, self.n_agent))
            self.test_info_runner['Current-Obs-Step'] = np.array([0 for _ in range(self.n_thread)])
            self.test_info_runner['Thread-Episode-Cnt'] = np.array([0 for _ in range(self.n_thread)])
            if self.RewardAsUnity:
                self.test_info_runner['Latest-Reward'] = np.zeros(shape=(self.n_thread, self.n_team))
                self.test_info_runner['Latest-Reward-Sum'] = np.zeros(shape=(self.n_thread, self.n_team))
            return
        def update_test_runner(self, done, obs, reward, info):
            """更新测试运行状态

            与 update_runner() 逻辑相同，但操作 test_info_runner。
            用于在测试运行中处理环境步进后的数据更新。
            """
            P = self.test_info_runner['ENV-PAUSE']
            R = ~P
            assert info is not None
            if self.test_info_runner['Latest-Team-Info'] is None: self.test_info_runner['Latest-Team-Info'] = info
            self.test_info_runner['Latest-Obs'][R] = obs[R]
            self.test_info_runner['Latest-Team-Info'][R] = info[R]
            self.test_info_runner['Latest-Reward'][R] = reward[R]
            self.test_info_runner['Latest-Reward-Sum'][R] += reward[R]
            self.test_info_runner['Current-Obs-Step'][R] += 1
            for i in range(self.n_thread):
                self.test_info_runner['Env-Suffered-Reset'][i] = done[i].all()
                # 如果线程已暂停或环境未 reset，跳过
                if P[i] or (not self.test_info_runner['Env-Suffered-Reset'][i]): continue
                # 环境刚刚 reset，记录奖励和胜负
                self.test_info_runner['Recent-Reward-Sum'].append(self.test_info_runner['Latest-Reward-Sum'][i].copy())
                self.test_info_runner['Latest-Reward-Sum'][i] = 0
                self.test_info_runner['Current-Obs-Step'][i] = 0
                self.test_info_runner['Thread-Episode-Cnt'][i] += 1
                term_info = self.test_info_runner['Latest-Team-Info'][i]
                win = 1 if 'win' in term_info and term_info['win']==True else 0
                self.test_info_runner['Recent-Win'].append(win)
                if 'team_ranking' in term_info:
                    self.test_info_runner['Recent-Team-Ranking'].append(term_info['team_ranking'].copy())
                if self.align_episode: self.test_info_runner['ENV-PAUSE'][i] = True
            # 对齐模式：所有线程都完成则统一解除暂停
            if self.align_episode and self.test_info_runner['ENV-PAUSE'].all(): self.test_info_runner['ENV-PAUSE'][:] = False
            return self.test_info_runner




    # -- 如果你关心运行算法的智能体... --
    # -- 如果算法层已建立了监控机制，可删除以下方法 --
    def _init_interested_agent_logging(self):
        """初始化关注智能体的日志记录参数

        设置报告间隔、关注的智能体 UID 和团队编号，
        以及最高奖励记录（用于跟踪训练进展）。
        """
        self.report_interval = cfg.report_reward_interval
        self.interested_agents_uid = cfg.interested_agent_uid
        self.interested_team = cfg.interested_team
        self.top_rewards = None
        self.test_top_rewards = None
        return
    def _checkout_interested_agents(self, info_runner, testing=False):
        """检查并记录关注智能体的性能指标

        参数：
            info_runner: 运行信息字典（训练或测试）
            testing: 是否为测试模式（影响日志前缀和记录目标）

        功能：
            1. 计算各团队的平均奖励并记录
            2. 更新历史最高奖励记录
            3. 计算胜率（单团队场景）或排名第一的比例（多团队场景）
            4. 绘制图表
            5. 打印训练/测试状态摘要

        返回值：
            win_rate_each_team: 各团队的胜率列表
            mean_reward_each_team: 各团队的平均奖励列表
        """
        # (1). record mean reward
        if not testing: self.mcv.rec(self.current_n_episode, 'time')
        prefix = 'test ' if testing else ''
        recent_rewards = np.stack(info_runner['Recent-Reward-Sum'])
        mean_reward_each_team = []
        if self.RewardAsUnity:
            # 以团队为单位的奖励
            for interested_team in range(self.n_team):
                mean_reward_each_team.append(recent_rewards[:, interested_team].mean().copy())
        else:
            # 以智能体为单位的奖励
            for interested_team in range(self.n_team):
                tean_agent_uid = cfg.ScenarioConfig.AGENT_ID_EACH_TEAM[interested_team]
                mean_reward_each_team.append(recent_rewards[:, tean_agent_uid].mean().copy())

        for team in range(self.n_team):
            self.mcv.rec(mean_reward_each_team[team], f'{prefix}reward of=team-{team}')

        # (2).reflesh historical top reward
        if not testing:
            if self.top_rewards is None: self.top_rewards = mean_reward_each_team
            top_rewards_list_pointer = self.top_rewards
        else:
            if self.test_top_rewards is None: self.test_top_rewards = mean_reward_each_team
            top_rewards_list_pointer = self.test_top_rewards
        for team in range(self.n_team):
            if mean_reward_each_team[team] > top_rewards_list_pointer[team]:
                top_rewards_list_pointer[team] = mean_reward_each_team[team]
            self.mcv.rec(top_rewards_list_pointer[team], f'{prefix}top reward of=team-{team}')

        # (3).record winning rate (single-team) or record winning rate (multi-team)
        # for team in range(self.n_team):
        teams_ranking = info_runner['Recent-Team-Ranking']
        win_rate_each_team = [0]*self.n_team
        if len(teams_ranking)>0:
            # 多团队场景：计算各团队排名第一的比例
            for team in range(self.n_team):
                rank_itr_team = np.array(teams_ranking)[:, team]
                win_rate = (rank_itr_team==0).mean()  # 0 means rank first
                win_rate_each_team[team] = win_rate
                self.mcv.rec(win_rate, f'{prefix}top-rank ratio of=team-{team}')
        else:
            # 单团队场景：计算胜率
            team = 0; assert self.n_team == 1, "There is only one team"
            win_rate_each_team[team] = np.array(info_runner['Recent-Win']).mean()
            win_rate = np.array(info_runner['Recent-Win']).mean()
            self.mcv.rec(win_rate, f'{prefix}win rate of=team-{team}')

        if not testing:
            # 记录累积胜率（所有报告周期的平均）
            for i in range(self.n_team):
                self.info_runner[f't{i}_win_cnt_avg'].append(win_rate_each_team[i])
                ti = np.array(self.info_runner[f't{i}_win_cnt_avg']).mean()
                self.mcv.rec(ti, f'{prefix}acc win ratio of=team-{i}')

        # plot the figure
        self.mcv.rec_show()
        if testing:
            print_info = [f'\r[task runner]: Test result at episode {self.current_n_episode}.']
        else:
            print_info = [f'\r[task runner]: ({self.note}) Finished episode {self.current_n_episode}, frame {self.current_n_frame}.']
        for team in range(self.n_team):
            print_info.append(' | team-%d: win rate: %.3f, recent reward %.3f'%(team, win_rate_each_team[team], mean_reward_each_team[team]))
        print靛(''.join(print_info))

        return win_rate_each_team, mean_reward_each_team

    def conclude_experiment(self):
        """实验结束时的收尾工作：保存所有实验数据到文件"""
        result = self.mcv.rec_get() # 获取所有实验数据
        logdir = cfg.logdir
        def objdump(obj):
            """将实验数据序列化保存到 pickle 文件"""
            import pickle
            with open(f'{logdir}/experiment_conclusion.pkl', 'wb+') as f:
                pickle.dump(obj, f)
            return
        objdump(result)

    # -- below is nothing of importance --
    # -- you may delete it or replace it with Tensorboard --
    @staticmethod
    def get_a_logger(note):
        """创建并返回一个日志记录器实例

        参数：
            note: 实验备注名，用于确定日志存储路径
        返回值：
            mcv: mcom 日志记录器实例
        """
        from VISUALIZE.mcom import mcom
        logdir = cfg.logdir
        if cfg.activate_logger:
            mcv = mcom( path='%s/logger/'%logdir,
                        digit=16,
                        rapid_flush=True,
                        draw_mode=cfg.draw_mode,
                        tag='[task_runner.py]',
                        resume_mod=cfg.resume_mod)
            cfg.data_logger = mcv
        mcv.rec_init(color='b')
        return mcv

    def heartbeat(self, style=0, beat=None):
        """生成心跳动画字符，用于命令行显示环境运行状态

        参数：
            style: 动画风格（0=点阵式, 1=旋转式, 2=柱状图, 3=花朵式）
            beat: 步数数组，用于驱动动画进度
        返回值：
            拼接后的心跳动画字符串
        """
        # default ⠁⠈⠐⠠⢀⡀⠄⠂
        width = os.get_terminal_size().columns
        if style==0: sym = ['⠁','⠈','⠐','⠠','⢀','⡀','⠄','⠂',]
        elif style==1: sym = ['◐ ','◓ ','◑ ','◒ ']
        elif style==2: sym = ['▁','▂','▃','▄','▅','▆','▇','█']
        elif style==3: sym = ['💐','🌷','🌸','🌹','🌺','🌻','🌼',]
        if beat is None: beat = self.info_runner['Current-Obs-Step']
        beat = beat % len(sym)
        beat = beat[:int(width*0.2)]
        beat.astype(int)
        beat = [sym[t] for t in beat]
        return ''.join(beat)


    def get_fps(self, dt):
        """计算并平滑 FPS（每秒帧数）

        参数：
            dt: 上一帧的耗时（秒）
        返回值：
            平滑后的 FPS（整数）
        """
        new_fps = int(self.n_thread/dt)
        if not hasattr(self, 'fps_smooth'):
            self.fps_smooth = new_fps
        else:
            # 指数移动平均平滑 FPS
            self.fps_smooth = self.fps_smooth*0.98 + new_fps*0.02
        return int(self.fps_smooth)
