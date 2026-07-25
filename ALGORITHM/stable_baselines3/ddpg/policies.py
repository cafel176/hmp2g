"""
policies.py - DDPG 策略定义

DDPG 使用 TD3 的策略作为其策略网络。
"""

# DDPG can be view as a special case of TD3
from stable_baselines3.td3.policies import CnnPolicy, MlpPolicy  # noqa:F401
