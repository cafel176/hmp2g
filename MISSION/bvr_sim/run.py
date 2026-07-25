"""
模块：BVR 仿真运行器（run）
负责启动和管理 BVR XSim 仿真环境。
"""
from agent.yiteam_final_commit_v7.UTIL.colorful import print亮红
from config import ADDRESS, config, POOL_NUM, ISHOST, XSIM_NUM
from ..env.xsim_env import XSimEnv
from ..env.env_runner import EnvRunner
