import numpy as np
import importlib
from UTIL.data_struct import UniqueList

class MMPlatform(object):
    """
    多团队协调器（串行版本）：管理和协调多个算法团队与环境的交互

    核心职责：
        - 管理多个算法团队（每个团队可能使用不同的算法）
        - 在团队间隔离信息（观测、奖励等），确保每个团队只能看到自己的信息
        - 将各团队的动作拼接成完整动作向量发给环境
        - 处理算法内部状态回传（如 _previous_obs_ 等内部变量）
        - 支持多种信息隔离模式（ObsAsUnity、RewardAsUnity、ActAsUnity）

    工作流程（act 方法）：
        1. 遍历所有团队
        2. 从 runner_info 中分割出各团队需要的观测、奖励等信息
        3. 调用各算法的 interact_with_env 获取动作
        4. 将所有团队的动作拼接成完整动作列表
        5. 处理算法内部状态回传
        6. 对齐模式下，暂停的线程返回 NaN 动作

    注意：此版本为串行模式，即按顺序逐个调用各算法。
    并行版本见 multi_team_parallel.py
    """

    def __init__(self, mcv, envs):
        """
        初始化多团队协调器

        参数：
            mcv: 日志记录器实例
            envs: 并行环境集合（用于获取观测空间和动作空间信息）
        """
        from config import GlobalConfig
        self.n_t =           GlobalConfig.ScenarioConfig.N_TEAM                # n_t => n_teams（团队数量）
        n_agents_each_t =    GlobalConfig.ScenarioConfig.N_AGENT_EACH_TEAM     # 每个团队的智能体数量
        self.t_member_list = GlobalConfig.ScenarioConfig.AGENT_ID_EACH_TEAM    # 每个团队的智能体 ID 列表
        self.t_name =        GlobalConfig.ScenarioConfig.TEAM_NAMES            # 各团队算法模块路径
        assert self.n_t == len(self.t_name), 'Team does not match agent id'    # 检查团队数量是否匹配
        assert self.n_t == len(UniqueList(self.t_name)), 'Team name must not repeat' # 团队名称不能重复，如需重复请复制算法
        self.align_episode = GlobalConfig.align_episode
        self.n_thread =      GlobalConfig.num_threads
        # 动作顺序模式：旧方法 vs 新方法（影响动作数组的轴顺序）
        self.legacy_act_order = True
        if GlobalConfig.mt_act_order == 'new_method':
            self.legacy_act_order = False
        self.RewardAsUnity = False # 环境是否以团队为单位给出奖励
        if hasattr(GlobalConfig.ScenarioConfig, 'RewardAsUnity'):
            self.RewardAsUnity = GlobalConfig.ScenarioConfig.RewardAsUnity
        self.ActAsUnity = False    # 团队是否作为一个整体给出动作
        if hasattr(GlobalConfig.ScenarioConfig, 'ActAsUnity'):
            self.ActAsUnity = GlobalConfig.ScenarioConfig.ActAsUnity
        self.ObsAsUnity = False    # 观测是否以团队为单位
        if hasattr(GlobalConfig.ScenarioConfig, 'ObsAsUnity'):
            self.ObsAsUnity = GlobalConfig.ScenarioConfig.ObsAsUnity

        space = envs.get_space()    # 获取观测空间和动作空间信息

        self.algo_foundations = []  # 导入并初始化各团队的算法实例
        for t in range(self.n_t):
            assert len(self.t_member_list[t]) == n_agents_each_t[t]
            assert '->' in self.t_name[t]
            module_, class_ = self.t_name[t].split('->')  # 解析 "模块路径->类名" 格式
            init_f = getattr(importlib.import_module(module_), class_)
            self.algo_foundations.append(
                init_f(n_agent=n_agents_each_t[t], n_thread=self.n_thread, space=space, mcv=mcv, team=t)
            )
        pass


    def act(self, runner_info:dict):
        """
        核心决策方法：获取所有团队的动作

        参数：
            runner_info: 运行信息字典，包含所有线程的观测、奖励、环境状态等

        返回值：
            actions_list: shape=(n_thread, n_agent) 的动作数组
            runner_info: 更新后的运行信息字典（包含算法内部状态回传）

        执行步骤：
            1. 遍历每个团队，分割观测和奖励信息
            2. 调用各算法的 interact_with_env 获取动作
            3. 拼接所有团队的动作
            4. 处理算法内部状态回传（_xxx_ 格式的键）
            5. 调整动作数组维度
            6. 对齐模式下，暂停线程的动作设为 NaN
        """
        actions_list = []
        for t_name, t_members, algo_fdn, t_index in zip(self.t_name, self.t_member_list, self.algo_foundations, range(self.n_t)):
            # split intel such as reward and observation into different teams
            _t_intel_ = self._split_intel(runner_info, t_members, t_name, t_index)
            # each team (controlled by different algorithms) interacts with env and act
            _act_, _t_intel_ = algo_fdn.interact_with_env(_t_intel_)
            # concat actions of each agent ('_act_' --> 'actions_list')
            actions_list = self._append_act_to_list(_act_, actions_list, t_members)
            # loop back internal states registered in _t_intel_  (e.g._previous_obs_)
            if _t_intel_ is None: continue
            # process internal states loop back, featured with keys that startswith and endswith '_'
            for key in _t_intel_:
                if key.startswith('_') and key.endswith('_'):
                    self._update_runner(runner_info, runner_info['ENV-PAUSE'], t_name, key, _t_intel_[key])
        pass

        # swapaxes:  [n_agent(n_teams if ActAsUnity), n_thread] --> [n_thread, $n_agent(n_teams if ActAsUnity)]
        actions_list = np.swapaxes(np.array(actions_list, dtype=np.double), 0, 1)

        # in align_episode mod, threads that are paused are forced to give NaN action
        ENV_PAUSE = runner_info['ENV-PAUSE']
        if ENV_PAUSE.any() and self.align_episode: actions_list[ENV_PAUSE,:] = np.nan
        return actions_list, runner_info

    # seperate observation between teams
    def _split_intel(self, runner_info:dict, t_members:range, t_name:str, t_index:int):
        """
        从全局 runner_info 中分割出指定团队所需的信息

        参数：
            runner_info: 全局运行信息字典
            t_members: 该团队的智能体 ID 范围
            t_name: 团队名称（算法模块路径）
            t_index: 团队索引

        返回值：
            t_intel_basic: 包含该团队所需信息的字典
                - 'Team_Name': 团队名称
                - 'Latest-Obs': 该团队的观测（已分割）
                - 'Latest-Team-Info': 环境返回的额外信息
                - 'Latest-Reward': 该团队的奖励（已分割）
                - 以及其他运行状态信息

        功能：
            - 从全局观测中提取该团队的智能体对应的观测
            - 从全局奖励中提取该团队的奖励
            - 获取 terminal 观测（episode 结束时的观测回显）
            - 处理算法留下的 hook 回调
        """
        # RUNNING = ~runner_info['ENV-PAUSE']
        # Team_Info and ter_obs_echo are None when runner_info['Latest-Team-Info'] is absent
        Team_Info = None
        ter_obs_echo = None
        # load Team_Info and ter_obs_echo
        if runner_info['Latest-Team-Info'] is not None:
            assert isinstance(runner_info['Latest-Team-Info'][0], dict)
            Team_Info = runner_info['Latest-Team-Info']
            # if a env just ended ('Env-Suffered-Reset'), the final step obs can be acquired here
            # 当环境刚结束时，获取终止时刻的观测回显（用于算法内部状态更新）
            ter_obs_echo = np.array([self.__split_obs_thread(Team_Info[thread_idx]['obs-echo'], t_index)
                            if done and ('obs-echo' in Team_Info[thread_idx]) else None
                            for thread_idx, done in enumerate(runner_info['Env-Suffered-Reset'])], dtype=object)

        o = self.__split_obs(runner_info['Latest-Obs'], t_index)
        reward = runner_info['Latest-Reward']

        # summary
        t_intel_basic = {
            'Team_Name':            t_name,
            'Latest-Obs':           o,
            'Latest-Team-Info':     Team_Info,
            'Env-Suffered-Reset':   runner_info['Env-Suffered-Reset'],
            'Terminal-Obs-Echo':    ter_obs_echo,
            'ENV-PAUSE':            runner_info['ENV-PAUSE'],
            'Test-Flag':            runner_info['Test-Flag'],
            'Latest-Reward':        reward[:, t_members] if not self.RewardAsUnity else reward[:, t_index],
            'Current-Obs-Step':     runner_info['Current-Obs-Step']
        }

        # 处理算法通过 hook 机制留下的回调信息
        for key in runner_info:
            if not (t_name in key): continue
            # otherwise t_name in key
            s_key = key.replace(t_name, '')
            t_intel_basic[s_key] = runner_info[key]
            if (s_key != '_hook_'): continue
            # otherwise deal with _hook_
            if t_intel_basic['_hook_'] is not None:
                self.deal_with_hook(t_intel_basic['_hook_'], t_intel_basic)
                runner_info[key] = None
                t_intel_basic['_hook_'] = None
            # remove _hook_ key
            t_intel_basic.pop('_hook_')

        # t_intel_basic = self.filter_running(t_intel_basic, RUNNING)
        return t_intel_basic

    def before_terminate(self, runner_info:dict):
        """
        终止前的预处理：为每个团队分割信息

        参数：
            runner_info: 运行信息字典

        在测试运行结束或训练终止前调用，确保每个算法都收到完整的最终信息。
        """
        for t_name, t_members, t_index in zip(self.t_name, self.t_member_list, range(self.n_t)):
            # split info such as reward and observation
            self._split_intel(runner_info, t_members, t_name, t_index)

    def _update_runner(self, runner_info:dict, ENV_PAUSE, t_name, key, content):
        """
        更新 runner_info：处理算法内部状态回传

        参数：
            runner_info: 运行信息字典（将被更新）
            ENV_PAUSE: 暂停标志数组
            t_name: 团队名称
            key: 回传的键名（以 _ 开头和结尾）
            content: 回传的数据

        将算法内部状态（如 _previous_obs_）存储回 runner_info，
        键名格式为 "{team_name}{key}"，以便下次循环时取用。
        对于暂停的线程，只更新运行中的线程。
        """
        u_key = t_name+key
        if (u_key in runner_info) and hasattr(content, '__len__') and \
                len(content)==self.n_thread and ENV_PAUSE.any():
            runner_info[u_key][~ENV_PAUSE] = content[~ENV_PAUSE]
            return
        runner_info[u_key] = content
        return


    def _append_act_to_list(self, _act_:np.ndarray, actions_list:np.ndarray, t_members:range):
        """
        将单个团队的动作追加到全局动作列表中

        参数：
            _act_: 该团队的动作数组
            actions_list: 全局动作列表（将被扩展）
            t_members: 该团队的智能体 ID 范围

        根据 legacy_act_order 和 ActAsUnity 设置调整动作拼接方式。
        如果是 ActAsUnity 模式，团队作为一个整体追加动作（append），
        否则逐个智能体扩展（extend）。
        """
        if not self.legacy_act_order: _act_ = np.swapaxes(_act_, 0, 1)
        assert _act_.shape[0]==len(t_members), ('number of actions differs number of agents, Try to switch mt_act_order!')
        append_op = actions_list.append if self.ActAsUnity else actions_list.extend
        append_op(_act_)
        return actions_list

    def deal_with_hook(self, hook:callable, t_intel_basic:dict):
        """
        处理算法留下的 hook 回调函数

        参数：
            hook: 算法注册的回调函数
            t_intel_basic: 团队信息字典

        算法可以通过 hook 机制注册回调函数，在环境步进过程中执行。
        这在需要向算法传递奖励、done、观测等信号时使用。
        """
        # use the hook left by algorithm to callback some function
        # to deliver reward and reset signals
        # assert self.L_RUNNING is not None
        # t_intel_basic = self.filter_running(t_intel_basic, self.L_RUNNING)
        hook({  'reward':t_intel_basic['Latest-Reward'],
                'done': t_intel_basic['Env-Suffered-Reset'],
                'info': t_intel_basic['Latest-Team-Info'],
                'Latest-Obs':t_intel_basic['Latest-Obs'],
                'Terminal-Obs-Echo': t_intel_basic['Terminal-Obs-Echo'],
                })

    def notify_teams(self, message, **kargs):
        """
        向所有算法团队发送通知消息

        参数：
            message: 通知消息类型（如 'test done'）
            **kargs: 附加参数（如 win_rate、mean_reward 等）
        """
        for t_index, algo_fdn in enumerate(self.algo_foundations):
            if (not hasattr(algo_fdn, 'on_notify')) or (not callable(algo_fdn.on_notify)): continue
            team_kargs = {k:v[t_index] for k,v in kargs.items()}
            algo_fdn.on_notify(message, **team_kargs)

    def __split_obs(self, obs, t_index):
        """
        从全局观测中分割出指定团队的观测

        参数：
            obs: 全局观测数组 shape=(n_thread, n_team/n_agent, coredim)
            t_index: 团队索引

        返回值：
            o: 该团队的观测数组
                - ObsAsUnity 模式：obs[:, t_index]
                - 默认模式：obs[:, self.t_member_list[t_index]]
        """
        # obs [n_thread, n_team/n_agent, coredim]
        if obs[0] is None:
            o = None
        elif self.ObsAsUnity:
            o = obs[:, t_index]
        else:   # in most cases
            o = obs[:, self.t_member_list[t_index]]
        return o

    def __split_obs_thread(self, obs, t_index):
        """
        分割单个线程的观测（用于 terminal obs-echo）

        参数：
            obs: 单个线程的观测数组 shape=(n_team/n_agent, coredim)
            t_index: 团队索引

        返回值：
            o: 该团队在该线程的观测
        """
        # obs [n_thread, n_team/n_agent, coredim]
        if self.ObsAsUnity:
            o = obs[t_index]
        else:   # in most cases
            o = obs[self.t_member_list[t_index]]
        return o
