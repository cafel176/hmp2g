"""
模块：场景工厂函数（scenario）
提供 BaseScenario 基类和 sr_tasks_env 工厂函数。
根据环境名称动态加载对应的场景模块并创建环境。
"""
import numpy as np
import importlib
# defines scenario upon which the world is built
class BaseScenario(object):
    """场景基类，所有场景应继承此类并实现 make_world / reset_world 方法。"""
    # create elements of the world
    def make_world(self):
        raise NotImplementedError()
    # create initial conditions of the world
    def reset_world(self, world):
        raise NotImplementedError()

def sr_tasks_env(env_id, rank):
    """创建 sr_tasks 环境的工厂函数。
    
    Args:
        env_id: 场景标识（如 'cargo', 'hunter_invader3d_v2', 'simple_spread' 等）
        rank: 环境编号
    
    Returns:
        MultiAgentEnv 实例
    """
    Scenario = getattr(importlib.import_module('MISSION.sr_tasks.multiagent.scenarios.'+env_id), 'Scenario')
    scenario = Scenario(process_id=rank)
    world = scenario.make_world()
    if env_id == 'hunter_invader':
        from .environment_hi import MultiAgentEnv
    elif env_id == 'hunter_invader3d_v2':
        from .environment_hi3d import MultiAgentEnv
    elif env_id == 'cargo':
        from .environment_cargo import MultiAgentEnv
    else:
        from .environment import MultiAgentEnv
    env = MultiAgentEnv(world=world,
                        reset_callback=scenario.reset_world,
                        reward_callback=scenario.reward,
                        observation_callback=scenario.observation,
                        info_callback=scenario.info if hasattr(scenario, 'info') else None,
                        discrete_action=True,
                        done_callback=scenario.done)
    return env
