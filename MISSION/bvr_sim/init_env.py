"""
模块：BVR 仿真环境初始化（init_env）
提供 BVR（Beyond Visual Range）超视距空战仿真环境的初始化。
管理 XSim 管理器、通信服务、环境运行器、渲染桥接等组件。
"""
import os, sys, math
import numpy as np
from .env.xsim_manager import XSimManager
from .env.communication_service import CommunicationService
from .env.env_runner import EnvRunner
from .agent.env_cmd import CmdEnv
from .render import RenderBridge
from .converter import Converter
from .endgame import EndGame
from UTIL.tensor_ops import MayGoWrong, repeat_at
from UTIL.config_args import ChainVar

class ScenarioConfig(object):
    """BVR 超视距空战场景配置类。

    配置项可通过 JSONC 文件注入覆盖。
    包含：智能体数量、XSim 连接参数、渲染设置等。
    """
    ################ needed by the core of hmp ################
    N_TEAM = 1
    N_AGENT_EACH_TEAM = [5,]
    AGENT_ID_EACH_TEAM = [range(0,5),]
    TEAM_NAMES = ['ALGORITHM.None->None',]

    ## If the length of action array == the number of teams, set ActAsUnity to True
    ## If the length of action array == the number of agents, set ActAsUnity to False
    ActAsUnity = False

    ## If the length of reward array == the number of agents, set RewardAsUnity to False
    ## If the length of reward array == 1, set RewardAsUnity to True
    RewardAsUnity = True

    ## If the length of obs array == the number of agents, set ObsAsUnity to False
    ## If the length of obs array == the number of teams, set ObsAsUnity to True
    ObsAsUnity = True

    StateProvided = False
    AvailActProvided = False
    EntityOriented = False

    n_actions = 3
    obs_vec_length = 16
    MaxEpisodeStep = 100

    ################ needed by the bvr env ################
    # scenario name
    scenario_name = "red_vs_blue"
    # render
    render = False
    # remote port
    port = 53000
    # docker image
    docker_image = ""

    # agent number and types
    agent_init = []
    # initial speed
    v = 200.0
    # weapon
    weapon_number = 4
    weapon_range = 120000
    # radar
    radar_range = 200000
    radar_angle = 60
    # radius
    radius = 180000
    # altitude
    h = 8000.0
    # camera settings
    camera = [0,0,0]

    # if agent dead ,whether to continue watching (if not, we will get shorter obs at each step)
    dead_agent_obs = False
    # whether to output detail info during step
    verbose = False
    # whether to run in fix mode (remove random factors)
    fix_mode = False
