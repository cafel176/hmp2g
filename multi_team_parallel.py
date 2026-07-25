import numpy as np
import importlib, copy, atexit
from UTIL.data_struct import UniqueList
from UTIL.shm_pool import SmartPool

class alg_parallel_wrapper(object):
    """
    算法并行包装器：将算法实例封装后放入独立进程运行

    职责：
        - 在独立进程中维护算法实例
        - 提供 interact_with_env 接口供进程池调用
        - 过滤算法内部状态，只回传 _xxx_ 格式的内部变量
        - 管理 hook 委托（delegate）机制，跨进程执行回调

    这个包装器使得每个算法可以在独立的进程中运行，
    通过 SmartPool 进程池实现真正的并行决策。
    """
    def __init__(self, t_name, n_agent, n_thread, space, mcv, team) -> None:
        """
        初始化算法并行包装器

        参数：
            t_name: 算法模块路径（"模块名->类名"）
            n_agent: 该团队的智能体数量
            n_thread: 并行线程数
            space: 观测空间和动作空间信息
            mcv: 日志记录器（如果为 None 则自动创建）
            team: 团队索引
        """
        self.team = team
        if mcv is None: mcv = self.init_alg_logger()
        module_, class_ = t_name.split('->')
        init_f = getattr(importlib.import_module(module_), class_)
        self.alg = init_f(n_agent, n_thread, space, mcv, team)
        self._hook_deligate_ = None

    def interact_with_env(self, _input_):
        """
        与环境交互：调用算法获取动作

        参数：
            _input_: 团队信息字典（包含观测、奖励、环境状态等）

        返回值：
            _act_: 动作数组
            _t_intel_: 更新后的团队信息字典（只保留 _xxx_ 格式的内部状态）
        """
        _act_, _t_intel_ = self.alg.interact_with_env(_input_)
        # 过滤掉非内部状态的键（只保留以 _ 开头和结尾的键）
        for k in list(_t_intel_.keys()):
            if not k.startswith('_'): _t_intel_.pop(k)
        # _act_.shape=(n_thread, n_agent, action_dim)
        # 如果存在 hook 委托，将其转换为字符串标记以便跨进程传递
        if '_hook_' in _t_intel_ and _t_intel_['_hook_'] is not None:
            self._hook_deligate_ = _t_intel_.pop('_hook_')
            _t_intel_['_hook_'] = 'call_hook_deligate'
        return _act_, _t_intel_

    def call_hook_deligate(self, callback_arg):
        """
        执行 hook 委托回调（在进程池中由主进程触发）

        参数：
            callback_arg: 回调参数（包含奖励、done、info 等）
        """
        assert self._hook_deligate_ is not None
        self._hook_deligate_(callback_arg)
        self._hook_deligate_ = None

    def notify_teams(self, message, kargs):
        """
        向算法发送通知消息

        参数：
            message: 通知消息类型
            kargs: 附加参数字典
        """
        if (not hasattr(self.alg, 'on_notify')) or (not callable(self.alg.on_notify)):
            return
        self.alg.on_notify(message, **kargs)

    # -- you may delete it or replace it with Tensorboard --
    def init_alg_logger(self):
        """初始化算法日志记录器

        当未传入日志记录器时自动创建。
        每个团队有独立的日志路径和图像文件。
        """
        from config import GlobalConfig as cfg
        from VISUALIZE.mcom import mcom
        logdir = cfg.logdir
        if cfg.activate_logger:
            mcv = mcom( path=f'{logdir}/logger/{self.team}/',
                        image_path=f'{logdir}/team-{self.team}.jpg',
                        rapid_flush=True,
                        draw_mode=cfg.draw_mode,
                        tag='[multi_team_parallel.py]',
                        resume_mod=cfg.resume_mod)
        mcv.rec_init(color='k')
        return mcv


class MMPlatform(object):
    """
    多团队协调器（并行版本）：在独立进程中并行运行各算法团队

    与串行版本 (multi_team.py) 的区别：
        - 每个算法团队在独立的进程中运行（通过 SmartPool 进程池）
        - 团队间的决策可以真正并行执行，提高效率
        - 使用 alg_parallel_wrapper 包装算法实例

    核心流程：
        1. __init__: 创建 alg_parallel_wrapper 并分配到独立进程
        2. act: 分割信息 -> 并行调用各算法 -> 拼接动作 -> 处理状态回传
        3. 通过进程池的 exec_target 方法实现跨进程调用
    """

    def __init__(self, mcv, envs):
        """
        初始化并行多团队协调器

        参数：
            mcv: 日志记录器实例
            envs: 并行环境集合（用于获取观测空间和动作空间信息）
        """
        from config import GlobalConfig
        self.n_t =           GlobalConfig.ScenarioConfig.N_TEAM                # 团队数量
        n_agents_each_t =    GlobalConfig.ScenarioConfig.N_AGENT_EACH_TEAM     # 每个团队的智能体数量
        self.t_member_list = GlobalConfig.ScenarioConfig.AGENT_ID_EACH_TEAM    # 各团队智能体 ID 列表
        self.t_name =        GlobalConfig.ScenarioConfig.TEAM_NAMES            # 各团队算法路径
        assert self.n_t == len(self.t_name), 'Team does not match agent id'    # 检查团队数量
        assert self.n_t == len(UniqueList(self.t_name)), 'Team name must not repeat' # 团队名称不重复
        self.align_episode = GlobalConfig.align_episode
        self.n_thread =      GlobalConfig.num_threads
        self.legacy_act_order = True
        if GlobalConfig.mt_act_order == 'new_method':
            self.legacy_act_order = False
        self.RewardAsUnity = False
        if hasattr(GlobalConfig.ScenarioConfig, 'RewardAsUnity'):
            self.RewardAsUnity = GlobalConfig.ScenarioConfig.RewardAsUnity
        self.ActAsUnity = False
        if hasattr(GlobalConfig.ScenarioConfig, 'ActAsUnity'):
            self.ActAsUnity = GlobalConfig.ScenarioConfig.ActAsUnity
        self.ObsAsUnity = False
        if hasattr(GlobalConfig.ScenarioConfig, 'ObsAsUnity'):
            self.ObsAsUnity = GlobalConfig.ScenarioConfig.ObsAsUnity

        space = envs.get_space()    # 获取观测空间和动作空间信息
        arg_list = []
        # 准备每个算法的初始化参数
        for t in range(self.n_t):
            assert len(self.t_member_list[t]) == n_agents_each_t[t]
            assert '->' in self.t_name[t]
            arg_list.append((
                self.t_name[t],         # 't_name'
                n_agents_each_t[t],     # 'n_agent'
                self.n_thread,          # 'n_thread'
                space,                  # 'space'
                None,                   # 'mcv'（每个进程自行创建日志器）
                t,                      # 'team'
            ))

        print('[multi_team_parallel] distributing algorithm to independent process')
        # 创建进程池，每个团队一个进程
        self.alg_parallel_exe = SmartPool(fold=1, proc_num=self.n_t, base_seed=GlobalConfig.seed)
        atexit.register(self.alg_parallel_exe.party_over)  # failsafe, handles shm leak

        # 将算法实例分配到各进程
        self.alg_parallel_exe.add_target(
            name='alg_parallel_exe',
            lam=alg_parallel_wrapper,
            args_list=arg_list
        )
        print('[multi_team_parallel] distribution is done')
        pass


    def act(self, runner_info):
        """
        核心决策方法：并行获取所有团队的动作

        参数：
            runner_info: 运行信息字典

        返回值：
            actions_list: shape=(n_thread, n_agent) 的动作数组
            runner_info: 更新后的运行信息字典

        与串行版本不同，此方法：
            1. 先分割所有团队的信息
            2. 一次性通过进程池并行调用所有算法（exec_target）
            3. 然后依次处理各算法的返回结果
        """
        actions_list = []

        _t_intel_feed_list_ = []
        for t_name, t_members, t_index in zip(self.t_name, self.t_member_list, range(self.n_t)):
            # split intel such as reward and observation into different teams
            _t_intel_ = self._split_intel(runner_info, t_members, t_name, t_index)
            _t_intel_feed_list_.append(_t_intel_)

        # 并行执行所有算法的 interact_with_env
        results = self.alg_parallel_exe.exec_target(name='alg_parallel_exe', dowhat='interact_with_env', args_list=_t_intel_feed_list_, ensure_safe=True)
        # each team (controlled by different algorithms) interacts with env and act
        # _act_, _t_intel_ = algo_fdn.interact_with_env(_t_intel_)
        _act_mt_, _t_intel_mt_ = zip(*results)

        for t_name, t_members, _act_, _t_intel_, t_index in zip(self.t_name, self.t_member_list, _act_mt_, _t_intel_mt_, range(self.n_t)):
            # concat actions of each agent ('_act_' --> 'actions_list')
            actions_list = self._append_act_to_list(_act_, actions_list, t_members)
            # loop back internal states registered in _t_intel_  (e.g._division_obs_)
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

    def before_terminate(self, runner_info):
        """
        终止前的预处理：为每个团队分割信息

        参数：
            runner_info: 运行信息字典
        """
        for t_name, t_members, t_index in zip(self.t_name, self.t_member_list, range(self.n_t)):
            # split info such as reward and observation
            self._split_intel(runner_info, t_members, t_name, t_index)


    def _update_runner(self, runner_info, ENV_PAUSE, t_name, key, content):
        """
        更新 runner_info：处理算法内部状态回传

        参数：
            runner_info: 运行信息字典
            ENV_PAUSE: 暂停标志数组
            t_name: 团队名称
            key: 回传键名
            content: 回传数据
        """
        u_key = t_name+key
        if (u_key in runner_info) and hasattr(content, '__len__') and \
                len(content)==self.n_thread and ENV_PAUSE.any():
            runner_info[u_key][~ENV_PAUSE] = content[~ENV_PAUSE]
            return
        runner_info[u_key] = content
        return

    # seperate observation between teams
    def _split_intel(self, runner_info, t_members, t_name, t_index):
        """
        从全局 runner_info 中分割出指定团队的信息

        参数：
            runner_info: 全局运行信息字典
            t_members: 团队智能体 ID 范围
            t_name: 团队名称
            t_index: 团队索引

        返回值：
            t_intel_basic: 该团队的信息字典

        注意：与串行版本不同，这里对 Team_Info 做了深拷贝（copy.deepcopy），
        并移除了 'obs-echo' 字段，避免序列化问题影响跨进程通信。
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
            # 获取终止时刻的观测回显
            ter_obs_echo = np.array([None for _ in range(self.n_thread)], dtype=object)
            for thread_idx, done in enumerate(runner_info['Env-Suffered-Reset']):
                if done and ('obs-echo' in Team_Info[thread_idx]):
                    ter_obs_echo[thread_idx] = self.__split_obs_thread(Team_Info[thread_idx]['obs-echo'], t_index)

        # 深拷贝 Team_Info 并移除 obs-echo 字段（避免跨进程序列化问题）
        Team_Info_Downstream = copy.deepcopy(Team_Info)
        for i in range(len(Team_Info_Downstream)):
            if 'obs-echo' in Team_Info_Downstream[i]:
                Team_Info_Downstream[i].pop('obs-echo')

        o = self.__split_obs(runner_info['Latest-Obs'], t_index)
        reward = runner_info['Latest-Reward']

        # summary
        t_intel_basic = {
            'Team_Name':            t_name,
            'Latest-Obs':           o,
            'Latest-Team-Info':     Team_Info_Downstream,
            'Env-Suffered-Reset':   runner_info['Env-Suffered-Reset'],
            'Terminal-Obs-Echo':    ter_obs_echo,
            'ENV-PAUSE':            runner_info['ENV-PAUSE'],
            'Test-Flag':            runner_info['Test-Flag'],
            'Latest-Reward':        reward[:, t_members] if not self.RewardAsUnity else reward[:, t_index],
            'Current-Obs-Step':     runner_info['Current-Obs-Step']
        }

        # deal with algorithm callback
        # 处理算法 hook 回调（通过进程池的 exec_target 跨进程执行）
        key = f'{t_name}_hook_'
        if (key in runner_info) and (runner_info[key] is not None):
            t_intel_basic['_hook_'] = runner_info[key]
            self.deal_with_hook(t_intel_basic['_hook_'], t_intel_basic, t_index)
            runner_info[key] = None
            t_intel_basic['_hook_'] = None
            # remove _hook_ key
            t_intel_basic.pop('_hook_')

        # t_intel_basic = self.filter_running(t_intel_basic, RUNNING)
        return t_intel_basic

    def _append_act_to_list(self, _act_, actions_list, t_members):
        """
        将单个团队的动作追加到全局动作列表

        参数：
            _act_: 团队动作数组
            actions_list: 全局动作列表
            t_members: 团队智能体 ID 范围
        """
        if not self.legacy_act_order: _act_ = np.swapaxes(_act_, 0, 1)
        assert _act_.shape[0]==len(t_members), ('number of actions differs number of agents!')
        append_op = actions_list.append if self.ActAsUnity else actions_list.extend
        append_op(_act_)
        return actions_list

    def deal_with_hook(self, hook, t_intel_basic, t_index):
        """
        处理算法 hook 回调

        参数：
            hook: 回调函数或 'call_hook_deligate' 字符串标记
            t_intel_basic: 团队信息字典
            t_index: 团队索引

        如果是 'call_hook_deligate' 标记，则通过进程池跨进程执行回调；
        否则直接在本进程中调用回调函数。
        """
        # use the hook left by algorithm to callback some function
        # to deliver reward and reset signals
        # assert self.L_RUNNING is not None
        # t_intel_basic = self.filter_running(t_intel_basic, self.L_RUNNING)
        arg = { 'reward':t_intel_basic['Latest-Reward'],
                'done': t_intel_basic['Env-Suffered-Reset'],
                'info': t_intel_basic['Latest-Team-Info'],
                'Latest-Obs':t_intel_basic['Latest-Obs'],
                'Terminal-Obs-Echo': t_intel_basic['Terminal-Obs-Echo'],
        }
        if hook == 'call_hook_deligate':
            # name, dowhat, args_list index_list
            # 跨进程执行 hook 委托回调
            self.alg_parallel_exe.exec_target(
                name='alg_parallel_exe',
                dowhat='call_hook_deligate',
                args_list=[arg],
                index_list=[t_index],
                ensure_safe=True
            )
        else:
            hook(arg)

    def notify_teams(self, message, **kargs):
        """
        向所有算法团队发送通知消息

        参数：
            message: 通知类型
            **kargs: 附加参数

        通过进程池并行通知所有团队。
        """
        args_list = [(message, kargs)] * self.n_t
        self.alg_parallel_exe.exec_target(name='alg_parallel_exe', dowhat='notify_teams', args_list=args_list, ensure_safe=True)


    def __split_obs(self, obs, t_index):
        """
        从全局观测中分割出指定团队的观测

        参数：
            obs: 全局观测数组 shape=(n_thread, n_team/n_agent, coredim)
            t_index: 团队索引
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
            obs: 单个线程的观测数组
            t_index: 团队索引
        """
        # obs [n_thread, n_team/n_agent, coredim]
        if self.ObsAsUnity:
            o = obs[t_index]
        else:   # in most cases
            o = obs[self.t_member_list[t_index]]
        return o
