"""
轨迹数据基类模块
定义 TRAJ_BASE 类，提供轨迹数据存储、管理和操作的基础功能。
用于在强化学习中存储智能体与环境交互的完整轨迹数据。
"""
# cython: language_level=3
import numpy as np
from UTIL.colorful import *
from UTIL.tensor_ops import __hash__

class TRAJ_BASE():
    """轨迹数据基类
    
    管理单条轨迹数据的存储和操作。每条轨迹包含多个时间步的数据，
    每个时间步包含多种数据键（如观测、动作、奖励等）。
    
    类属性:
        key_data_type (dict): 全局数据类型记录
        key_data_shape (dict): 全局数据形状记录
        max_mem_length (int): 历史最大轨迹长度
        
    实例属性:
        traj_limit (int): 轨迹长度上限
        env_id (int): 环境 ID
        readonly_lock (bool): 只读锁，finalize 后不可修改
        key_dict (list): 已注册的数据键列表
        time_pointer (int): 当前时间指针
        need_reward_bootstrap (bool): 是否需要奖励引导
        deprecated_flag (bool): 废弃标志
    """

    key_data_type = {}
    key_data_shape = {}
    max_mem_length = -1

    def __init__(self, traj_limit, env_id):
        """初始化轨迹基类
        
        参数:
            traj_limit (int): 轨迹长度上限
            env_id (int): 环境 ID
        """
        self.traj_limit = traj_limit
        self.env_id = env_id
        self.readonly_lock = False
        self.key_dict = []
        self.time_pointer = 0
        self.need_reward_bootstrap = False
        self.deprecated_flag = False

    def set_scalar(self, key, value):
        """设置标量属性
        
        参数:
            key (str): 属性名
            value: 属性值
        """
        setattr(self, key, value)

    # remember something in a time step, add it to trajectory
    def remember(self, key, content):
        """在时间步中记录数据，添加到轨迹中
        
        如果 key 首次出现，自动初始化跟踪器。
        如果 content 为 None 且 key 首次出现，使用历史类型信息初始化。
        
        参数:
            key (str): 数据键名
            content: 该时间步的数据内容
        """
        assert not self.readonly_lock
        if not (key in self.key_dict) and (content is not None):
            self.init_track(key=key, first_content=content)
            getattr(self, key)[self.time_pointer] = content
        elif not (key in self.key_dict) and (content is None):
            self.init_track_none(key=key)
        elif (key in self.key_dict) and (content is not None):
            getattr(self, key)[self.time_pointer] = content
        else:
            pass
    
    # duplicate/rename a trajectory
    def copy_track(self, origin_key, new_key):
        """复制/重命名轨迹数据
        
        支持嵌套键（使用 > 分隔的主键和子键）。
        
        参数:
            origin_key (str): 原始键名
            new_key (str): 新键名
        """
        if hasattr(self, origin_key):
            origin_handle = getattr(self, origin_key)
            setattr(self, new_key, origin_handle.copy())
            new_handle = getattr(self, new_key)
            self.key_dict.append(new_key)
        else:
            real_key_list = [real_key for real_key in self.__dict__ if (origin_key+'>' in real_key)]
            assert len(real_key_list)>0, ('this key does not exist (yet), check:', origin_key)
            for real_key in real_key_list:
                mainkey, subkey = real_key.split('>')
                self.copy_track(real_key, (new_key+'>'+subkey))

    # make sure dtype is ok
    def check_type_shape(self, key, first_content=None):
        """检查数据类型和形状的一致性
        
        参数:
            key (str): 数据键名
            first_content: 首次出现时的数据内容
            
        返回:
            tuple: (数据类型, 数据形状)
        """
        if first_content is not None:
            content_type = first_content.dtype
            content_shape = first_content.shape
            if key in TRAJ_BASE.key_data_type: 
                assert TRAJ_BASE.key_data_type[key] == content_type
            else: 
                TRAJ_BASE.key_data_type[key] = content_type
                TRAJ_BASE.key_data_shape[key] = content_shape
            return content_type, content_shape
        assert key in TRAJ_BASE.key_data_type, f"key:{key}, key_data_type:{TRAJ_BASE.key_data_type}"
        return TRAJ_BASE.key_data_type[key], TRAJ_BASE.key_data_shape[key]

    # create track, executed used when a key showing up for the first time in 'self.remember'
    def init_track(self, key, first_content):
        """创建新的数据跟踪器
        
        为新的数据键预分配存储空间，使用轨迹长度上限作为第一维。
        
        参数:
            key (str): 数据键名
            first_content: 第一个数据内容，用于确定 dtype 和 shape
        """
        content = first_content
        self.check_type_shape(key, first_content)
        assert isinstance(content, np.ndarray) or isinstance(content, np.ScalarType), (key, content.__class__)
        tensor_size = ((self.traj_limit,) + tuple(content.shape))
        set_item = np.zeros(shape=tensor_size, dtype=content.dtype)
        set_item[:] = np.nan  if np.issubdtype(content.dtype, np.floating) else 0
        setattr(self, key, set_item)
        self.key_dict.append(key)

    # key pop up yet content is None, 
    # read dtype from history dtype dictionary to fill the hole
    def init_track_none(self, key):
        """当 key 首次出现但内容为 None 时初始化跟踪器
        
        从历史数据类型字典中读取 dtype 和 shape。
        
        参数:
            key (str): 数据键名
        """
        content_dtype, content_shape = self.check_type_shape(key)
        tensor_size = ((self.traj_limit,) + tuple(content_shape))
        set_item = np.zeros(shape=tensor_size, dtype=content_dtype)
        set_item[:] = np.nan  if np.issubdtype(content_dtype, np.floating) else 0
        setattr(self, key, set_item)
        self.key_dict.append(key)

    # push the time pointer forward, before you call 'self.remember' again to fill t+1 data
    def time_shift(self):
        """推进时间指针
        
        在完成当前时间步的数据记录后调用，准备写入下一时间步。
        """
        assert self.time_pointer < self.traj_limit
        self.time_pointer += 1

    # cut trajectory tail, when the number of episode time step < traj_limit
    def cut_tail(self): 
        """裁剪轨迹尾部
        
        当实际轨迹步数小于 traj_limit 时，裁剪掉未使用的空间。
        同时记录历史最大轨迹长度用于监控。
        """
        TJ = lambda key: getattr(self, key)
        self.readonly_lock = True
        n_frame = self.time_pointer
        # check is buffer size too big
        if n_frame > TRAJ_BASE.max_mem_length: 
            TRAJ_BASE.max_mem_length = n_frame
            print('max_mem_length：%d, traj_limit:%d'%(TRAJ_BASE.max_mem_length, self.traj_limit))
        # clip tail
        for key in self.key_dict: setattr(self, key, TJ(key)[:n_frame])