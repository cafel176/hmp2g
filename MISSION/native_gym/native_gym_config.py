"""
模块：原生 Gym 环境配置（native_gym_config）
配置类 ScenarioConfig 用于包装标准 Gym 环境（如 CartPole、MountainCar 等），
使其适配框架的单智能体兼容接口。
"""

class ScenarioConfig(object):
    """原生 Gym 环境配置类。
    
    用于包装标准 Gym 环境（如 CartPole、MountainCar、LunarLander 等），
    通过 SingleAgentCompat 模式使其兼容框架的单智能体训练接口。
    
    配置项可通过 JSONC 文件注入覆盖。
    """
    N_TEAM = 1
    N_AGENT_EACH_TEAM = [1]
    AGENT_ID_EACH_TEAM = [range(1)]
    TEAM_NAMES = ['ALGORITHM.stable_baselines3.my_sac->BaselineFoundation']

    SingleAgentCompat = True

def env_init_function(native_gym_env_name, rank):
    """初始化原生 Gym 环境的工厂函数。
    
    Args:
        native_gym_env_name: Gym 环境名称（如 'CartPole-v1'）
        rank: 环境编号
    
    Returns:
        创建的 Gym 环境实例
    """
    import gym
    env = gym.make(native_gym_env_name)
    return env