"""
模块：BVR 仿真渲染桥接（render）
提供 RenderBridge 类，负责 BVR 环境的 3D 渲染输出。
"""
import os, sys, math
import numpy as np

class RenderBridge():
