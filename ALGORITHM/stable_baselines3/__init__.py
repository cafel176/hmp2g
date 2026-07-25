import os
import sys
# sys.path.append('./algorithm/stable_baselines3')
sys.path.append('./algorithm/')
"""
stable_baselines3 __init__.py - SB3 兼容层包初始化

提供 Stable Baselines3 算法的兼容接口。
"""

from stable_baselines3.a2c import A2C
from stable_baselines3.ddpg import DDPG
from stable_baselines3.dqn import DQN
from stable_baselines3.her import HER
from stable_baselines3.ppo import PPO
from stable_baselines3.sac import SAC
from stable_baselines3.td3 import TD3

# Read version from file
version_file = os.path.join(os.path.dirname(__file__), "version.txt")
with open(version_file, "r") as file_handler:
    __version__ = file_handler.read().strip()
