"""
模块：StarCraft II 环境包装器（sc2_env_wrapper）
封装 SMAC 的 StarCraft2Env，提供配置类 ScenarioConfig 和兼容包装器 Env_Compat_Wrapper。
支持地图选择、难度设置、观测/状态/可用动作接口的统一化。
"""
import os,sys
import numpy as np
from smac.env.starcraft2.maps import smac_maps
from UTIL.config_args import ChainVar
map_param_registry = smac_maps.get_smac_map_registry()


class ScenarioConfig(object):
    """StarCraft II 场景配置类。

    配置项可通过 JSONC 文件注入覆盖。
    自动根据选中的地图（map_）加载对应的智能体数量、敌方数量、步数限制等参数。
    支持 ChainVar 链式变量，切换地图时自动更新相关参数。

    主要配置：
    - sc_version: SC2 版本号
    - map_: 地图名称
    - difficulty: 难度等级
    - episode_limit: 回合步数限制
    - n_actions: 动作数量（基础 6 + 敌方数量）
    """
    sc_version = '2.4.10'
    map_ = 'corridor'
    step_mul = 8
    difficulty = '7'
    game_version = 'latest'
    replay_dir = ''

    # automatic select episode length limit
    episode_limit = map_param_registry[map_]['limit'] # sc2map_info[map_]["ep_limit"]
    episode_limit_cv = ChainVar(
        lambda map_: map_param_registry[map_]['limit'],
        chained_with=['map_']
    )

    num_entity = "not avail ?"
    uid_dictionary = "not avail ?"
    N_TEAM = 1
    SINGLE_TEAM_N_AGENT = map_param_registry[map_]['n_agents']
    SINGLE_TEAM_N_AGENT_cv = ChainVar(
        lambda map_:map_param_registry[map_]['n_agents'],
        chained_with=['map_']
    )

    N_AGENT_EACH_TEAM = [map_param_registry[map_]['n_agents'],]
    N_AGENT_EACH_TEAM_cv = ChainVar(
        lambda map_:[map_param_registry[map_]['n_agents'],],
        chained_with=['map_']
    )

    AGENT_ID_EACH_TEAM = [range(0,map_param_registry[map_]['n_agents']),]
    AGENT_ID_EACH_TEAM_cv = ChainVar(
        lambda map_:[range(0,map_param_registry[map_]['n_agents']),],
        chained_with=['map_']
    )

    TEAM_NAMES = [
                    'ALGORITHM.Starcraft.star_foundation->StarFoundation',
                ]
    ActAsUnity = False

    reward_vec = False
    RewardAsUnity = True if not reward_vec else False
    RewardAsUnity_cv = ChainVar(
        lambda reward_vec: (not reward_vec),
        chained_with=['reward_vec']
    )


    StateProvided = True
    AvailActProvided = True


    MaxEpisodeStep = map_param_registry[map_]['limit']
    MaxEpisodeStep_cv = ChainVar(
        lambda map_: map_param_registry[map_]['limit'],
        chained_with=['map_']
    )

    n_actions = 6 + map_param_registry[map_]['n_enemies']
    n_actions_cv = ChainVar(
        lambda map_:6 + map_param_registry[map_]['n_enemies'],
        chained_with=['map_']
    )
    obs_vec_length = -1
    EntityOriented = False

    obs_shape = 'Auto Load'
    state_shape = 'Auto Load'

    return_mat = False
    AvailActProvided = True # sc2 中，需要始终屏蔽掉不可用的动作
    reward_sparse=False
    render = False



def make_sc2_env(env_id, rank):
    """创建 SC2 环境的工厂函数。"""
    return Env_Compat_Wrapper(rank)



class HiddenPrints:
    """上下文管理器，用于临时隐藏标准输出（屏蔽 SMAC 的内部打印）。"""
    def __enter__(self):
        self._original_stdout = sys.stdout
        sys.stdout = open(os.devnull, 'w')

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self._original_stdout




# 一层套一层。。。这层是为了参数对齐
class Env_Compat_Wrapper():
    """SMAC StarCraft2Env 的兼容包装器。

    将 SMAC 环境适配为框架的标准接口（step/reset 格式对齐）。
    内部处理：打印隐藏、观测/状态/可用动作的提取、奖励格式转换。
    """
    def __init__(self, rank):
        from smac.env import StarCraft2Env
        # To solve StarCraft2Env.__init__() got an unexpected keyword argument 'sc_version'
        #       replace file : /home/hmp/.local/lib/python?/site-packages/smac/env/starcraft2/starcraft2.py
        #       with file    : ./DOCS/sc2checkversion
        self.env = StarCraft2Env(
                            sc_version=ScenarioConfig.sc_version,
                            map_name=ScenarioConfig.map_,
                            step_mul=ScenarioConfig.step_mul,
                            difficulty=ScenarioConfig.difficulty,
                            game_version=ScenarioConfig.game_version,
                            reward_sparse=ScenarioConfig.reward_sparse,
                            return_mat=ScenarioConfig.return_mat,
                            reward_vec=ScenarioConfig.reward_vec,
                            seed=int(np.random.rand()*1e5), # 如果已经设定了主线程随机数种子，这里随机出来的数字则是确定的
                            render=True if (rank==0 and ScenarioConfig.render) else False,
                            replay_dir=ScenarioConfig.replay_dir)

        env_info = self.env.get_env_info()
        self.observation_space = {'state_shape': env_info["state_shape"],
                                  'obs_shape':   env_info["obs_shape"]}

        self.action_space =  {'n_actions': env_info["n_actions"],
                              'n_agents':  env_info["n_agents"]}

        assert env_info["n_agents"] == ScenarioConfig.N_AGENT_EACH_TEAM[0], ('Changed a map? Reconfig ScenarioConfig Above!! n_agents:', env_info["n_agents"])
        assert env_info["episode_limit"] == ScenarioConfig.episode_limit, ('Changed a map? Reconfig ScenarioConfig Above!! episode_limit:',env_info["episode_limit"])
        assert env_info["n_actions"] == ScenarioConfig.n_actions, ('Changed a map? Reconfig ScenarioConfig Above!! n_actions:', env_info["n_actions"])

        self.id = rank
        pass

    def step(self, act):
        """执行一步 SC2 环境交互。

        Args:
            act: 动作数组

        Returns:
            ob: 观测数组
            reward: 奖励值
            done: 是否终止
            info: 包含 state 和 avail-act 的字典
        """
        with HiddenPrints():
            reward, terminated, info = self.env.step(act)
            if ScenarioConfig.RewardAsUnity: reward = [reward]
            done = terminated
            ob = np.array(self.env.get_obs())
            info['state'] = self.env.get_state()
            info['avail-act'] = self.env.get_avail_actions()
            if 'battle_won' in info: info['win'] = info['battle_won']
            return (ob, reward, done, info)

    def reset(self):
        """重置 SC2 环境。"""
        with HiddenPrints():
            self.env.reset()
            ob = np.array(self.env.get_obs())
            info = {}
            info['state'] = self.env.get_state()
            info['avail-act'] = self.env.get_avail_actions()
            if 'battle_won' in info: info['win'] = info['battle_won']
            return ob, info

    def render(self):
        return
