"""
强化学习算法基类模块
定义 RLAlgorithmBase 类，继承自 AlgorithmBase，提供强化学习算法的通用框架。
包含数据完整性检查、轨迹数据处理、模型保存等基础功能。
"""
import time
from UTIL.tensor_ops import __hash__, repeat_at
from UTIL.colorful import *
from .alg_base import AlgorithmBase

# model IO
class RLAlgorithmBase(AlgorithmBase):
    """强化学习算法基类
    
    继承自 AlgorithmBase，为强化学习算法提供通用基础设施。
    包含轨迹数据管理、奖励处理、数据完整性校验等功能。
    
    关键属性:
        _unfi_frag_: 未完成的轨迹片段缓存，用于两阶段提交
        patience (int): 数据完整性检查的容忍次数，耗尽后跳过检查
        batch_traj_manager: 批量轨迹管理器，用于管理多个环境的轨迹
    """
    def __init__(self, n_agent, n_thread, space, mcv=None, team=None):
        """初始化强化学习算法基类
        
        参数:
            n_agent (int): 智能体数量
            n_thread (int): 并行环境线程数
            space (dict): 动作和观测空间字典
            mcv: 监控控制器，可选
            team: 队伍编号，可选
        """
        super().__init__(n_agent, n_thread, space, mcv, team)
        
        # data integraty check
        self._unfi_frag_ = None

        # Skip currupt data integraty check after this patience is exhausted
        self.patience = 1000



    def interact_with_env(self, team_intel):
        """与环境交互（抽象方法，需子类实现）"""
        raise NotImplementedError

    def save_model(self, update_cnt, info=None):
        """保存模型（抽象方法，需子类实现）"""
        raise NotImplementedError

    def process_framedata(self, traj_framedata):
        """处理轨迹帧数据（抽象方法，需子类实现）"""
        raise NotImplementedError

    # Rollout Processor 准备提交Rollout，以下划线开头和结尾的键值需要对齐(self.n_thread, ...)
    # note that keys starting with _ must have shape (self.n_thread, ...), details see fn:mask_paused_env()
    def process_framedata(self, traj_framedata):
        ''' 
            hook is called when reward and next moment observation is ready,
            now feed them into trajectory manager.
            Rollout Processor | 准备提交Rollout, 以下划线开头和结尾的键值需要对齐(self.n_thread, ...)
            note that keys starting with _ must have shape (self.n_thread, ...), details see fn:mask_paused_env()
        '''
        # strip info, since it is not array
        info_allth = traj_framedata.pop('info')
        items_to_pop = ['info', 'Latest-Obs']
        for k in items_to_pop:
            if k in traj_framedata:
                traj_framedata.pop(k)
        # the agent-wise reward is supposed to be the same, so averge them
        if self.ScenarioConfig.RewardAsUnity:
            traj_framedata['reward'] = repeat_at(traj_framedata['reward'], insert_dim=-1, n_times=self.n_agent)
        # change the name of done to be recognised (by trajectory manager)
        traj_framedata['_DONE_'] = traj_framedata.pop('done')

        for th, d in enumerate(traj_framedata['_DONE_']):
            if not d: 
                continue
            info = info_allth[th]
            if 'win' in info:
                win = info['win']
            elif 'team_ranking' in info: 
                win = (info['team_ranking'][self.team] == 0)
            else:
                assert False, 'cannot get win/lose info'
            self.batch_traj_manager.mark_win_or_lose(thread_index=th, res=win)



        traj_framedata['_TOBS_'] = traj_framedata.pop(
            'Terminal-Obs-Echo') if 'Terminal-Obs-Echo' in traj_framedata else None
        # mask out pause thread
        traj_framedata = self.mask_paused_env(traj_framedata)
        # 
        # put the frag into memory
        self.batch_traj_manager.feed_traj(traj_framedata)


    def check_reward_type(self, AlgorithmConfig):
        """检查奖励类型配置一致性
        
        当场景配置的 RewardAsUnity 与算法配置的 TakeRewardAsUnity 不一致时，
        发出警告并等待3秒后继续。
        
        参数:
            AlgorithmConfig: 算法配置对象
        """
        if self.ScenarioConfig.RewardAsUnity != AlgorithmConfig.TakeRewardAsUnity:
            assert self.ScenarioConfig.RewardAsUnity
            assert not AlgorithmConfig.TakeRewardAsUnity
            print亮紫(
                'Warning, the scenario (MISSION) provide `RewardAsUnity`, but AlgorithmConfig does not `TakeRewardAsUnity` !')
            print亮紫(
                'If you continue, team reward will be duplicated to serve as individual rewards, wait 3s to proceed...')
            time.sleep(3)

    def mask_paused_env(self, frag):
        """掩码掉暂停的环境线程
        
        当某些环境线程被暂停时（如完成较早），从数据片段中移除这些线程的数据。
        只有不以 _ 开头的键会被处理，因为这些键代表实际的环境数据。
        
        参数:
            frag (dict): 轨迹数据片段
            
        返回:
            dict: 移除了暂停线程数据后的片段
        """
        running = ~frag['_SKIP_']
        if running.all():
            return frag
        for key in frag:
            if not key.startswith('_') and hasattr(frag[key], '__len__') and len(frag[key]) == self.n_thread:
                frag[key] = frag[key][running]
        return frag


    '''
        Get event from hmp task runner, called when each test rotinue is complete.
    '''
    def on_notify(self, message, **kargs):
        """接收来自 HMP 任务运行器的通知事件
        
        每次测试例程完成时被调用，触发模型保存。
        
        参数:
            message: 通知消息
            **kargs: 附加参数，包含测试相关信息
        """
        self.save_model(
            update_cnt=self.traj_manager.update_cnt,
            info=str(kargs)
        )




    ''' 
        提交轨迹片段的入口函数，在收到奖励时被调用。
        将未完成的轨迹片段缓存起来，等待后续的观测数据填充。
    '''
    def commit_traj_frag(self, unfi_frag, req_hook=True):
        """提交轨迹片段
        
        在奖励数据就绪时调用，缓存未完成的轨迹片段。
        如果 req_hook=True，返回等待钩子函数，由调用方在后续数据就绪时回调。
        
        参数:
            unfi_frag (dict): 未完成的轨迹片段数据
            req_hook (bool): 是否需要返回等待钩子
            
        返回:
            callable or None: 轨迹等待钩子函数或 None
        """
        assert self._unfi_frag_ is None
        self._unfi_frag_ = unfi_frag
        self._check_data_hash()  # check data integraty
        if req_hook:
            # leave a hook
            return self.traj_waiting_hook
        else:
            return None





    def traj_waiting_hook(self, new_frag):
        ''' 
            This function will be called from <multi_team.py::deal_with_hook()>
            hook is called when reward and next moment observation is ready
        '''
        # do data curruption check at beginning, this is important!
        self._check_data_curruption()
        # finish the frame data with new data feedin
        fi_frag = self._unfi_frag_
        fi_frag.update(new_frag)
        # call upper level function to deal with frame data
        self.process_framedata(traj_framedata=fi_frag)
        # delete data reference
        self._unfi_frag_ = None


    def _no_hook(self, new_frag):
        """空的钩子函数，不执行任何操作"""
        return



    # protect data from overwriting
    def _check_data_hash(self):
        """检查数据哈希，用于检测数据写保护错误（调试用）
        
        在轨迹片段提交时记录每个数据的哈希值，
        后续在 _check_data_curruption 中验证数据未被篡改。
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

    # protect data from overwriting
    def _check_data_curruption(self):
        """检查数据是否损坏（验证哈希一致性）
        
        在轨迹等待钩子被调用时，验证之前记录的数据哈希值与当前数据是否一致，
        以检测数据是否被意外覆写。
        
        抛出:
            AssertionError: 检测到数据损坏时抛出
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

