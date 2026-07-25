"""
foundation.py - 异构强化学习算法基础框架

该模块定义了异构强化学习算法的核心框架，包括：
1. AlgorithmConfig: 算法配置类，可被 JSON 配置动态注入
2. ReinforceAlgorithmFoundation: 强化学习算法基类，集成 PPO 训练、轨迹管理、模型保存/加载

该框架支持：
- 异构智能体类型（heterogeneous agents）
- 策略共振（policy resonance）
- 在线配置修改（ConfigOnTheFly）
- 轨迹池批量训练
"""

import os, time, torch, traceback, shutil
from typing import overload
import numpy as np
from UTIL.colorful import *
from config import GlobalConfig
from UTIL.tensor_ops import repeat_at
from ALGORITHM.common.rl_alg_base import RLAlgorithmBase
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
    hete_n_alive_frontend = 1
    TakeRewardAsUnity = False
    use_normalization = True
    wait_norm_stable = True
    add_prob_loss = False
    n_focus_on = 2
    n_entity_placeholder = 11

    load_checkpoint = False
    load_specific_checkpoint = ''

    # PPO part
    clip_param = 0.2
    ppo_epoch = 16
    n_pieces_batch_division = 1
    value_loss_coef = 0.1
    entropy_coef = 0.05
    max_grad_norm = 0.5
    clip_param = 0.2
    lr = 1e-4

    # prevent GPU OOM
    prevent_batchsize_oom = False
    gamma_in_reward_forwarding = False
    gamma_in_reward_forwarding_value = 0.99

    net_hdim = 24
    
    dual_conc = True

    n_agent = 'auto load, do not change'

    ConfigOnTheFly = True


    hete_n_net_placeholder = 5
    hete_thread_align = False
    hete_max_active_groups = 3
    hete_same_prob = 0.25
    
    entity_distinct = 'auto load, do not change'

    policy_resonance = False

    use_avail_act = True
    
    debug = False
    
def str_array_to_num(str_arr):
    """
    将字符串数组映射为整数编码

    对异构智能体类型名称进行编码，每种类型分配唯一整数ID。

    参数:
        str_arr: 字符串数组（如智能体类型名）

    返回:
        out_arr: 整数编码数组
    """
    out_arr = []
    buffer = {}
    for str in str_arr:
        if str not in buffer:
            buffer[str] = len(buffer)
        out_arr.append(buffer[str])
    return out_arr

def itemgetter(*items):
    """
    自定义 itemgetter（类似 operator.itemgetter）

    从字典中安全地获取多个键对应的值，不存在的键返回 None。

    参数:
        *items: 要获取的键列表

    返回:
        g: 获取函数，输入字典，输出对应值的元组
    """
    def g(obj): return tuple(obj[item] if item in obj else None for item in items)
    return g

class ReinforceAlgorithmFoundation(RLAlgorithmBase):
    """
    强化学习算法基类

    继承自 RLAlgorithmBase，实现了完整的 PPO 训练流程：
    1. 异构智能体策略初始化
    2. 动作生成与轨迹收集
    3. 轨迹管理与批量训练
    4. 模型保存与加载
    5. 在线配置修改支持

    属性:
        policy: 异构策略网络 (HeteNet)
        trainer: PPO 训练器
        traj_manager: 轨迹批量管理器
        shell_env: 环境包装器，处理 obs 格式转换
        stage_planner: 阶段规划器，控制策略共振
    """
    def __init__(self, n_agent, n_thread, space, mcv=None, team=None):
        from .shell_env import ShellEnvWrapper, ActionConvertLegacy
        from .hete_net import HeteNet
        super().__init__(n_agent, n_thread, space, mcv, team)
        AlgorithmConfig.n_agent = n_agent
        n_actions = len(ActionConvertLegacy.dictionary_args)

        # change obs format, e.g., converting dead agent obs into NaN
        self.shell_env = ShellEnvWrapper(n_agent, n_thread, space, mcv, self, AlgorithmConfig, GlobalConfig.ScenarioConfig, self.team)
        if self.ScenarioConfig.EntityOriented: rawob_dim = self.ScenarioConfig.obs_vec_length
        else: rawob_dim = space['obs_space']['obs_shape']

        # self.StagePlanner, for policy resonance
        from .stage_planner import StagePlanner
        self.stage_planner = StagePlanner(mcv=mcv)

        # heterogeneous agent types
        agent_type_list = [a['type'] for a in GlobalConfig.ScenarioConfig.SubTaskConfig.agent_list]
        self.HeteAgentType = str_array_to_num(agent_type_list)
        hete_type = np.array(self.HeteAgentType)[self.ScenarioConfig.AGENT_ID_EACH_TEAM[team]]
        
        # initialize policy
        self.policy = HeteNet(rawob_dim=rawob_dim, n_action=n_actions, hete_type=hete_type, stage_planner=self.stage_planner)
        self.policy = self.policy.to(self.device)

        # initialize optimizer and trajectory (batch) manager
        from .ppo import PPO
        from .trajectory import BatchTrajManager
        self.trainer = PPO(self.policy, ppo_config=AlgorithmConfig, mcv=mcv)
        self.traj_manager = BatchTrajManager(
            n_env=n_thread, traj_limit=int(GlobalConfig.ScenarioConfig.MaxEpisodeStep),
            trainer_hook=self.trainer.train_on_traj)
        self.stage_planner.trainer = self.trainer

        # confirm that reward method is correct
        self.check_reward_type(AlgorithmConfig)

        # load checkpoints if needed
        self.load_model(AlgorithmConfig)

        # enable config_on_the_fly ability
        if AlgorithmConfig.ConfigOnTheFly:
            self._create_config_fly()


    def action_making(self, StateRecall, test_mode):
        """
        生成动作的主流程

        从 StateRecall 中读取观测和状态信息，调用策略网络生成动作，
        并将轨迹片段提交给轨迹管理器。

        参数:
            StateRecall: 状态召回字典，包含 obs, avail_act, hete_pick 等
            test_mode: 是否为测试模式

        返回:
            action: 生成的动作数组
            StateRecall: 更新后的状态召回字典（含 hook）
        """
        # make sure hook is cleared
        assert ('_hook_' not in StateRecall)
        
        # read obs
        obs, threads_active_flag, avail_act, hete_pick, hete_type, gp_sel_summary, eprsn = \
            itemgetter('obs', 'threads_active_flag', 'avail_act', '_hete_pick_', '_hete_type_', '_gp_pick_', '_EpRsn_')(StateRecall)
            
        
        # make sure obs is right
        assert obs is not None, ('Make sure obs is ok')
        assert len(obs) == sum(threads_active_flag), ('check batch size')
        # make sure avail_act is correct
        if AlgorithmConfig.use_avail_act: assert avail_act is not None
        
        eprsn = repeat_at(eprsn, -1, self.n_agent)
        thread_index = np.arange(self.n_thread)[threads_active_flag]
        
        with torch.no_grad():
            action, value, action_log_prob = self.policy.act(obs=obs,
                                                             test_mode=test_mode,
                                                             avail_act=avail_act,
                                                             hete_pick=hete_pick,
                                                             hete_type=hete_type,
                                                             gp_sel_summary=gp_sel_summary,
                                                             thread_index=thread_index,
                                                             eprsn=eprsn,
                                                             )

        # vars named like _x_ are aligned, others are not!
        traj_framefrag = {
            "_SKIP_":        ~threads_active_flag,
            "value":         value,
            "hete_pick":     hete_pick,
            "hete_type":     hete_type,
            "gp_sel_summary": gp_sel_summary,
            "avail_act":     avail_act,
            "actionLogProb": action_log_prob,
            "obs":           obs,
            "action":        action,
        }
        if avail_act is not None: traj_framefrag.update({'avail_act':  avail_act})
        
        # deal with rollout later when the reward is ready, leave a hook as a callback here
        if not test_mode: StateRecall['_hook_'] = self.commit_traj_frag(traj_framefrag, req_hook = True)
        return action.copy(), StateRecall


    def interact_with_env(self, StateRecall):
        '''
            Interfacing with marl, standard method that you must implement
            (redirect to shell_env to help with history rolling)
        '''
        return self.shell_env.interact_with_env(StateRecall)


    def interact_with_env_genuine(self, StateRecall):
        '''
            When shell_env finish the preparation, interact_with_env_genuine is called
            (Determine whether or not to do a training routinue)
        '''
        # if not StateRecall['Test-Flag']: self.train()  # when needed, train!
        return self.action_making(StateRecall, StateRecall['Test-Flag'])

    def train(self):
        '''
            Get event from hmp task runner, save model now!
            在环境交互间隙被调用，检查是否可以执行训练：
            1. 如果轨迹池已满且阶段规划器允许，执行训练
            2. 否则清空轨迹池（放弃旧数据）
            3. 更新阶段规划器状态
        '''
        if self.traj_manager.can_exec_training():
            if self.stage_planner.can_exec_trainning():
                self.traj_manager.train_and_clear_traj_pool()
            else:
                self.traj_manager.clear_traj_pool()
                
            # read configuration
            if AlgorithmConfig.ConfigOnTheFly: self._config_on_fly()
            
            # 
            self.stage_planner.update_plan()

    # override parent function
    def on_notify(self, message, **kargs):
        """
        通知回调：当收到评估结果时保存模型

        override 父类方法，在收到 win_rate 等评估指标时：
        1. 保存当前模型到历史目录
        2. 将 checkpoint 注册到策略网络

        参数:
            message: 通知消息
            **kargs: 包含 win_rate, mean_reward 等评估指标
        """
        win_rate = kargs['win_rate']
        mean_reward = kargs['mean_reward']
        
        path = self.save_model(
            update_cnt=self.traj_manager.update_cnt,
            info=str(kargs)
        )
        
        self.policy.register_ckp(win_rate, path, mean_reward)
        

    def save_model(self, update_cnt, info=None):
        '''
            save model now!
            save if triggered when:
            1. Update_cnt = 50, 100, ...
            2. Given info, indicating a hmp command
            3. A flag file is detected, indicating a save command from human

            同时保存到两个位置：
            - model.pt: 最新模型（覆盖）
            - history_cpt/model_{info}.pt: 历史记录

            参数:
                update_cnt: 当前更新计数
                info: 附加信息（如 win_rate 等）
        '''
        if not os.path.exists('%s/history_cpt/' % GlobalConfig.logdir): 
            os.makedirs('%s/history_cpt/' % GlobalConfig.logdir)

        # dir 1
        pt_path = '%s/model.pt' % GlobalConfig.logdir
        print绿('saving model to %s' % pt_path)
        torch.save({
            'policy': self.policy.state_dict(),
            'optimizer': self.trainer.optimizer.state_dict(),
        }, pt_path)

        # dir 2
        info = str(update_cnt) if info is None else ''.join([str(update_cnt), '_', info])
        pt_path2 = '%s/history_cpt/model_%s.pt' % (GlobalConfig.logdir, info)
        shutil.copyfile(pt_path, pt_path2)

        print绿('save_model fin')
        return pt_path2


    def load_model(self, AlgorithmConfig):
        '''
            load model now
        '''

        if AlgorithmConfig.load_checkpoint:
            manual_dir = AlgorithmConfig.load_specific_checkpoint
            ckpt_dir = '%s/model.pt' % GlobalConfig.logdir if manual_dir == '' else '%s/%s' % (GlobalConfig.logdir, manual_dir)
            cuda_n = 'cpu' if 'cpu' in self.device else self.device
            strict = True
            
            cpt = torch.load(ckpt_dir, map_location=cuda_n)
            self.policy.load_state_dict(cpt['policy'], strict=strict)
            # https://github.com/pytorch/pytorch/issues/3852
            self.trainer.at_optimizer.load_state_dict(cpt['at_optimizer'])
            self.trainer.ct_optimizer.load_state_dict(cpt['ct_optimizer'])

            print黄('loaded checkpoint:', ckpt_dir)


    def process_framedata(self, traj_framedata):
        ''' 
            hook is called when reward and next moment observation is ready,
            now feed them into trajectory manager.
            Rollout Processor 准备提交Rollout, 以下划线开头和结尾的键值需要对齐(self.n_thread, ...)
            note that keys starting with _ must have shape (self.n_thread, ...), details see fn:mask_paused_env()
        '''
        # strip info, since it is not array
        items_to_pop = ['info', 'Latest-Obs']
        for k in items_to_pop:
            if k in traj_framedata:
                traj_framedata.pop(k)
        # the agent-wise reward is supposed to be the same, so averge them
        if self.ScenarioConfig.RewardAsUnity:
            traj_framedata['reward'] = repeat_at(traj_framedata['reward'], insert_dim=-1, n_times=self.n_agent)
        # change the name of done to be recognised (by trajectory manager)
        traj_framedata['_DONE_'] = traj_framedata.pop('done')
        traj_framedata['_TOBS_'] = traj_framedata.pop(
            'Terminal-Obs-Echo') if 'Terminal-Obs-Echo' in traj_framedata else None
        # mask out pause thread
        traj_framedata = self.mask_paused_env(traj_framedata)
        # put the frag into memory
        self.traj_manager.feed_traj_framedata(traj_framedata)

    def mask_paused_env(self, frag):
        running = ~frag['_SKIP_']
        if running.all():
            return frag
        for key in frag:
            if not key.startswith('_') and hasattr(frag[key], '__len__') and len(frag[key]) == self.n_thread:
                frag[key] = frag[key][running]
        return frag


    def _create_config_fly(self):
        logdir = GlobalConfig.logdir
        self.input_file_dir = '%s/cmd_io.txt' % logdir
        if not os.path.exists(self.input_file_dir):
            with open(self.input_file_dir, 'w+', encoding='utf8') as f: f.writelines(["# Write cmd at next line: ", ""])

    def _config_on_fly(self):
        if not os.path.exists(self.input_file_dir): return

        with open(self.input_file_dir, 'r', encoding='utf8') as f:
            cmdlines = f.readlines()

        cmdlines_writeback = []
        any_change = False

        for cmdline in cmdlines:
            if cmdline.startswith('#') or cmdline=="\n" or cmdline==" \n":
                cmdlines_writeback.append(cmdline)
            else:
                any_change = True
                try:
                    print亮绿('[foundation.py] ------- executing: %s ------'%cmdline)
                    exec(cmdline)
                    cmdlines_writeback.append('# [execute successfully]\t'+cmdline)
                except:
                    print红(traceback.format_exc())
                    cmdlines_writeback.append('# [execute failed]\t'+cmdline)

        if any_change:
            with open(self.input_file_dir, 'w+', encoding='utf8') as f:
                f.writelines(cmdlines_writeback)
