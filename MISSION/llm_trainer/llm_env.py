"""
模块：LLM 训练器环境（llm_env）
提供一个简单的 LLM 训练测试环境。
返回全零观测和奖励，用于验证训练流程的基本连通性。
"""
import numpy as np
from UTIL.config_args import ChainVar

def usual_id_arrangment(N_AGENT_EACH_TEAM):
    """
        根据每队智能体数量生成 ID 分配。
        e.g., 
        input [5, 3]
        output [range(0,5), range(5,8)]
    """
    AGENT_ID_EACH_TEAM = []
    p = 0
    for team_agent_num in N_AGENT_EACH_TEAM:
        AGENT_ID_EACH_TEAM.append(range(p, p + team_agent_num))
        p += team_agent_num
    return AGENT_ID_EACH_TEAM

class ScenarioConfig(object):
    """LLM 训练器配置类。

    配置项可通过 JSONC 文件注入覆盖。
    用于测试 LLM 训练与 RL 框架的集成。
    """
    # <Part 1> Needed by the hmp core #
    N_AGENT_EACH_TEAM = [1, ]
    AGENT_ID_EACH_TEAM = usual_id_arrangment(N_AGENT_EACH_TEAM)
    N_TEAM = len(N_AGENT_EACH_TEAM)

    # chained parameters, will change along with 'N_AGENT_EACH_TEAM'
    AGENT_ID_EACH_TEAM_cv = ChainVar(lambda N_AGENT_EACH_TEAM: usual_id_arrangment(N_AGENT_EACH_TEAM), chained_with=['N_AGENT_EACH_TEAM'])
    N_TEAM_cv = ChainVar(lambda N_AGENT_EACH_TEAM: len(N_AGENT_EACH_TEAM), chained_with=['N_AGENT_EACH_TEAM'])

    # algorithm selection
    TEAM_NAMES = ['ALGORITHM.None->None',]

    ActAsUnity = False
    RewardAsUnity = True
    ObsAsUnity = False

    # <Part 2> Needed by env itself #
    MaxEpisodeStep = 100

from ..common.base_env import BaseEnv

class LLM_Trainer(BaseEnv):
    """LLM 训练测试环境。
    
    返回全零观测和奖励，不执行实际逻辑。
    用于验证 LLM 训练流程与 RL 框架的集成是否正确。
    """
    def __init__(self, rank) -> None:
        self.observation_space = None
        self.action_space = None
        self.rank = rank

    def step(self, act):
        obs = np.zeros(shape=(1, 1))
        reward = np.zeros(shape=(1))
        done = False
        info = {}
        return (obs, reward,  done, info)  # choose this if RewardAsUnity

    def reset(self):
        # obs: a Tensor with shape (n_agent, ...)
        # info: a dict
        obs = np.zeros(shape=(1, 1))
        info = {}
        return obs, info


def make_llm_env(env_id, rank):
    """创建 LLM 训练环境的工厂函数。"""
    return LLM_Trainer(rank)
