# ============================================================
# 模块: foundation.py
# 用途: 强化学习算法基础框架，定义算法配置和训练流程。
#       包含 AlgorithmConfig（可被 JSON 配置文件覆盖）和
#       ReinforceAlgorithmFoundation（训练主循环、模型保存、
#       轨迹管理等核心功能）。
# ============================================================
import os, time, torch, traceback
import numpy as np
from UTIL.colorful import *
from config import GlobalConfig
from UTIL.tensor_ops import __hash__, repeat_at, __hashn__

class AlgorithmConfig:  
    '''
        AlgorithmConfig: This config class will be 'injected' with new settings from json.
        (E.g., override configs with ```python main.py --cfg example.jsonc```)
        (please see UTIL.config_args to find out how this advanced trick works out.)
    '''
    # configuration, open to jsonc modification
    gamma = 0.99
    tau = 0.95
    train_traj_needed = 512
    upper_training_epoch = 4
    load_checkpoint = False
    TakeRewardAsUnity = False
    use_normalization = True
    add_prob_loss = False
    alternative_critic = False

    n_focus_on = 2
    n_entity_placeholder = 10
    turn_off_threat_est = False

    # PPO part
    clip_param = 0.2
    ppo_epoch = 16
    n_pieces_batch_division = 1
    value_loss_coef = 0.1
    entropy_coef = 0.05
    max_grad_norm = 0.5
    clip_param = 0.2
    lr = 1e-4
    balance = 0.5

    # sometimes the episode length gets longer,
    # resulting in more samples and causing GPU OOM,
    # prevent this by fixing the number of samples to initial
    # by randomly sampling and droping
    prevent_batchsize_oom = False
    gamma_in_reward_forwarding = False
    gamma_in_reward_forwarding_value = 0.99

    # extral
    extral_train_loop = False
    actor_attn_mod = False
    load_specific_checkpoint = ''
    dual_conc = True
    use_my_attn = True
    alternative_critic = False

    # net
    net_hdim = 4

    n_agent = 'auto load, do not change'
    only_train_div_tree_and_ct = False
    yita = 0.15
    div_tree_init_level = 0
    yita_min_prob = 0.2
    FixDoR = False
    ConfigOnTheFly = True
    UseDivTree = True

class ReinforceAlgorithmFoundation(object):
    """
    强化学习算法基础框架类。
    管理策略网络、训练器、轨迹管理器，以及与环境的交互流程。
    
    关键属性:
        n_agent: 智能体数量
        n_thread: 并行环境线程数
        policy: 策略网络 (Net)
        trainer: PPO 训练器
        batch_traj_manager: 批量轨迹管理器
        shell_env: 环境交互封装
    """
    def __init__(self, n_agent, n_thread, space, mcv=None, team=None):
        self.n_thread = n_thread
        self.n_agent = AlgorithmConfig.n_agent = n_agent
        self.act_space = space['act_space']
        self.obs_space = space['obs_space']
        self.ScenarioConfig = GlobalConfig.ScenarioConfig
        n_actions = GlobalConfig.ScenarioConfig.n_actions
        from .shell_env import ShellEnvWrapper
        self.shell_env = ShellEnvWrapper(
            n_agent, n_thread, space, mcv, self, AlgorithmConfig, self.ScenarioConfig)
            
        from .net import Net
        self.device = GlobalConfig.device
        if self.ScenarioConfig.EntityOriented :
            rawob_dim = self.ScenarioConfig.obs_vec_length
        else:
            rawob_dim = space['obs_space']['obs_shape']
        self.policy = Net(rawob_dim=rawob_dim, n_action=n_actions)
        self.policy = self.policy.to(self.device)

        # initialize policy network and traj memory manager
        from .ppo import PPO
        from .trajectory import BatchTrajManager
        self.trainer = PPO(self.policy, ppo_config=AlgorithmConfig, mcv=mcv)
        self.batch_traj_manager = BatchTrajManager(
            n_env=n_thread, traj_limit=int(self.ScenarioConfig.MaxEpisodeStep),
            trainer_hook=self.trainer.train_on_traj)
                    
        # confirm that reward method is correct
        if self.ScenarioConfig.RewardAsUnity != AlgorithmConfig.TakeRewardAsUnity:
            assert self.ScenarioConfig.RewardAsUnity
            assert not AlgorithmConfig.TakeRewardAsUnity
            print亮紫(
                'Warning, the scenario (MISSION) provide `RewardAsUnity`, but AlgorithmConfig does not `TakeRewardAsUnity` !')
            print亮紫(
                'If you continue, team reward will be duplicated to serve as individual rewards, wait 3s to proceed...')
            time.sleep(3)

        # load checkpoints
        self.load_checkpoint = AlgorithmConfig.load_checkpoint
        logdir = GlobalConfig.logdir
        # makedirs if not exists
        if not os.path.exists('%s/history_cpt/' % logdir):
            os.makedirs('%s/history_cpt/' % logdir)

        self.input_file_dir = '%s/cmd_io.txt' % logdir
        if not os.path.exists(self.input_file_dir):
            with open(self.input_file_dir, 'w+', encoding='utf8') as f: f.writelines(["# Write cmd at next line: ", ""])

        if self.load_checkpoint:
            manual_dir = AlgorithmConfig.load_specific_checkpoint
            ckpt_dir = '%s/model.pt' % logdir if manual_dir == '' else '%s/%s' % (logdir, manual_dir)
            cuda_n = 'cpu' if 'cpu' in self.device else self.device
            strict = not AlgorithmConfig.only_train_div_tree_and_ct
            self.policy.load_state_dict(torch.load(ckpt_dir, map_location=cuda_n), strict=strict)
            print黄('loaded checkpoint:', ckpt_dir)

        if AlgorithmConfig.UseDivTree: 
            self.policy.AT_div_tree.set_to_init_level()
        # data integraty check
        self._unfi_frag_ = None
        # Skip currupt data integraty check after this patience is exhausted
        self.patience = 1000
        self.disable_train = False

    def action_making(self, StateRecall, test_mode):
        """
        根据观测生成动作。在无梯度模式下运行策略网络，
        并创建轨迹片段（traj_frag）用于后续训练。
        
        参数:
            StateRecall: 状态记忆字典，包含 obs、threads_active_flag 等
            test_mode: 是否为测试模式（测试时选择贪婪动作）
        返回:
            action: 生成的离散动作
            StateRecall: 更新后的状态记忆字典（含 hook 回调）
        """
        assert StateRecall['obs'] is not None, ('Make sure obs is ok')

        obs, threads_active_flag = StateRecall['obs'], StateRecall['threads_active_flag']
        assert len(obs) == sum(threads_active_flag), ('Make sure the right batch of obs!')
        avail_act = StateRecall['avail_act'] if 'avail_act' in StateRecall else None

        with torch.no_grad():
            if AlgorithmConfig.FixDoR: self.policy.ccategorical.register_fixmax(StateRecall['_FixMax_'])
            action, value, action_log_prob = self.policy.act(obs, test_mode=test_mode, avail_act=avail_act)

        # Warning! vars named like _x_ are aligned, others are not!
        traj_frag = {
            "_SKIP_":        ~threads_active_flag,
            "value":         value,
            "actionLogProb": action_log_prob,
            "obs":           obs,
            "action":        action,
        }
        if avail_act is not None:
            traj_frag.update({'avail_act':  avail_act})
        hook = self.commit_frag(traj_frag, req_hook=True) if not test_mode else self._no_hook

        # deal with rollout later when the reward is ready, leave a hook as a callback here
        StateRecall['_hook_'] = hook
        return action.copy(), StateRecall


    def interact_with_env(self, StateRecall):
        """
        与 MARL 环境交互的标准接口方法。
        （重定向到 shell_env 辅助历史滚动）
        
        参数:
            StateRecall: 状态记忆字典
        返回:
            actions_list: 所有智能体的动作列表
            StateRecall: 更新后的状态记忆字典
        """
        return self.shell_env.interact_with_env(StateRecall)


    def interact_with_env_genuine(self, StateRecall):
        """
        shell_env 完成准备后调用的真实交互函数。
        判断是否需要进行训练流程。
        
        参数:
            StateRecall: 状态记忆字典
        返回:
            action: 生成的离散动作
            StateRecall: 更新后的状态记忆字典
        """
        if not StateRecall['Test-Flag'] and (not self.disable_train): self.train()  # when needed, train!
        return self.action_making(StateRecall, StateRecall['Test-Flag'])


    def train(self):
        """
        训练入口。当轨迹池累积足够样本时触发训练，
        并处理运行时配置更新和 yita 参数调整。
        """
        if self.batch_traj_manager.can_exec_training():
            # time to start a training routine
            self.batch_traj_manager.train_and_clear_traj_pool()
            if AlgorithmConfig.ConfigOnTheFly:
                self._process_input()
            if AlgorithmConfig.FixDoR:
                self._update_yita(self.batch_traj_manager.update_cnt)
                # self.policy.AT_div_tree.handle_update(self.batch_traj_manager.update_cnt)

    def _update_yita(self, update_cnt):
        """
        更新 yita 参数，随着训练推进逐渐增加探索率。
        yita 从初始值线性增长到 0.75。
        
        参数:
            update_cnt: 当前训练更新次数
        """
        max_yita = 0.75
        yita_inc_per_update = max_yita/500
        AlgorithmConfig.yita += yita_inc_per_update
        if AlgorithmConfig.yita > 0.75:
            AlgorithmConfig.yita = 0.75
        print亮绿('AlgorithmConfig.yita update:', AlgorithmConfig.yita)

    def _process_input(self):
        """
        处理来自 cmd_io.txt 的运行时命令输入。
        支持在训练过程中动态执行 Python 命令，
        用于调试和配置热更新。
        """
        if not os.path.exists(self.input_file_dir): return

        with open(self.input_file_dir, 'r', encoding='utf8') as f:
            cmdlines = f.readlines()

        cmdlines_writeback = []

        for cmdline in cmdlines:
            # print(cmdline)
            if cmdline.startswith('#') or cmdline=="\n" or cmdline==" \n":
                cmdlines_writeback.append(cmdline)
            else:
                try:
                    print亮绿('[foundation.py] ------- executing: %s ------'%cmdline)
                    exec(cmdline)
                    cmdlines_writeback.append('# [execute successfully]\t'+cmdline)
                except:
                    print(traceback.format_exc())
                    cmdlines_writeback.append('# [execute failed]\t'+cmdline)

        
        # print("cmdlines_writeback:", cmdlines_writeback)

        with open(self.input_file_dir, 'w+', encoding='utf8') as f:
            f.writelines(cmdlines_writeback)


    def on_notify(self, message, **kargs):
        """
        接收来自 HMP 任务运行器的通知事件，保存模型。
        
        参数:
            message: 通知消息
            **kargs: 附加信息（将包含在模型文件名中）
        """
        self.save_model(
            update_cnt=self.batch_traj_manager.update_cnt,
            info=str(kargs)
        )

    def save_model(self, update_cnt, info=None):
        """
        保存模型。
        触发条件:
        1. update_cnt 为 50 的倍数
        2. 接收到 HMP 命令 (info 非空)
        3. 检测到 save_now 标志文件
        
        参数:
            update_cnt: 当前更新次数
            info: 附加信息（可选），将用于命名历史检查点
        """
        logdir = GlobalConfig.logdir
        flag = '%s/save_now' % logdir
        if update_cnt % 50 == 0 or (info is not None) or os.path.exists(flag):
            # dir 1
            pt_path = '%s/model.pt' % logdir
            print绿('saving model to %s' % pt_path)
            torch.save(self.policy.state_dict(), pt_path)

            # dir 2
            info = str(update_cnt) if info is None else ''.join([str(update_cnt), '_', info])
            pt_path = '%s/history_cpt/model_%s.pt' % (logdir, info)
            torch.save(self.policy.state_dict(), pt_path)
            try:
                os.remove(flag)
            except:
                pass
            print绿('save_model fin')

    def commit_frag(self, f1, req_hook=True):
        """
        提交轨迹片段（前向部分，不含 reward）。
        当奖励就绪后，通过返回的 hook 回调补充剩余数据。
        
        参数:
            f1: 轨迹片段（obs, action, value, logprob 等）
            req_hook: 是否需要 hook 回调
        返回:
            hook 函数或 None
        """
        assert self._unfi_frag_ is None
        self._unfi_frag_ = f1
        self._check_data_hash()  # check data integraty
        if req_hook:
            # leave hook
            return lambda new_frag: self.rollout_frag_hook(new_frag)
        else:
            return None

    def rollout_frag_hook(self, new_frag):
        """
        Hook 回调函数：当奖励和下一时刻观测就绪后被调用。
        将完整轨迹片段提交给轨迹管理器。
        注意: 以下划线开头和结尾的键值需要对齐 (self.n_thread, ...)。
        
        参数:
            new_frag: 新的轨迹片段（包含 reward, done, Terminal-Obs-Echo 等）
        """

        # do data curruption check at beginning, this is important!
        self._check_data_curruption()
        # strip info, since it is not array
        items_to_pop = ['info', 'Latest-Obs']
        for k in items_to_pop:
            if k in new_frag:
                new_frag.pop(k)
        # the agent-wise reward is supposed to be the same, so averge them
        if self.ScenarioConfig.RewardAsUnity:
            new_frag['reward'] = repeat_at(new_frag['reward'], insert_dim=-1, n_times=self.n_agent)
        # change the name of done to be recognised (by trajectory manager)
        new_frag['_DONE_'] = new_frag.pop('done')
        new_frag['_TOBS_'] = new_frag.pop(
            'Terminal-Obs-Echo') if 'Terminal-Obs-Echo' in new_frag else None
        # integrate frag part1 and part2
        self._unfi_frag_.update(new_frag)
        self.__completed_frag = self.mask_paused_env(self._unfi_frag_)
        # put the frag into memory
        self.batch_traj_manager.feed_traj(self.__completed_frag)
        self._unfi_frag_ = None

    def mask_paused_env(self, frag):
        """
        移除已暂停环境的轨迹数据，确保只有活跃环境的数据被处理。
        
        参数:
            frag: 原始轨迹片段字典
        返回:
            过滤后的轨迹片段（仅包含活跃环境数据）
        """
        running = ~frag['_SKIP_']
        if running.all():
            return frag
        for key in frag:
            if not key.startswith('_') and hasattr(frag[key], '__len__') and len(frag[key]) == self.n_thread:
                frag[key] = frag[key][running]
        return frag

    def _no_hook(self, new_frag):
        """空的 hook 回调，测试模式下使用。"""
        return

    def _check_data_hash(self):
        """
        数据完整性检查：计算并存储轨迹片段各字段的哈希值，
        防止后续数据被意外覆盖。
        """
        if self.patience > 0:
            self.patience -= 1
            self.hash_db = {}
            # for debugging, to detect write protection error
            for key in self._unfi_frag_:
                item = self._unfi_frag_[key]
                if isinstance(item, dict):
                    self.hash_db[key] = {}
                    for subkey in item:
                        subitem = item[subkey]
                        self.hash_db[key][subkey] = __hash__(subitem)
                else:
                    self.hash_db[key] = __hash__(item)

    def _check_data_curruption(self):
        """
        数据损坏检查：对比存储的哈希值与当前数据，
        确保轨迹片段在等待期间未被意外修改。
        """
        if self.patience > 0:
            self.patience -= 1
            assert self._unfi_frag_ is not None
            assert self.hash_db is not None
            for key in self._unfi_frag_:
                item = self._unfi_frag_[key]
                if isinstance(item, dict):
                    for subkey in item:
                        subitem = item[subkey]
                        assert self.hash_db[key][subkey] == __hash__(subitem), ('Currupted data!')
                else:
                    assert self.hash_db[key] == __hash__(item), ('Currupted data!')
