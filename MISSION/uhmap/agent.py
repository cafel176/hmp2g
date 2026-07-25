"""
模块：UHMap 智能体类（agent）
定义 UHMap 环境中智能体的数据结构。
负责从 UE 端返回的 JSON 数据中提取并更新智能体属性。
"""
import numpy as np
from .actset_lookup import agent_json2local_attrs

class Agent(object):
    """UHMap 智能体，持有 UE 端的实时属性。
    
    通过 update_agent_attrs 方法从 UE JSON 数据同步状态。
    包含：位置、速度、朝向、血量、武器 CD、类型等。
    """
    def __init__(self, team, team_id, uid) -> None:
        self.team = team
        self.team_id = team_id
        self.uid = uid
        self.attrs = agent_json2local_attrs
        for attr_json, attr_agent in self.attrs: setattr(self, attr_agent, None)
        self.pos3d = np.array([np.nan, np.nan, np.nan])
        self.pos2d = np.array([np.nan, np.nan])

    def update_agent_attrs(self, dictionary):
        """从 UE JSON 字典更新智能体属性。"""
        if (not dictionary['agentAlive']):
            self.alive = False
        else:
            assert dictionary['valid']
            for attr_json, attr_agent in self.attrs:
                setattr(self, attr_agent, dictionary[attr_json])
            assert self.uid == self.uid_remote
            self.pos3d = np.array(self.location)
            self.pos2d = self.pos3d[:2]
            self.vel3d = np.array(self.velocity)
            self.vel2d = self.pos3d[:2]
            self.scale3d = np.array(self.scale3)
            self.scale = self.scale3[0]
            self.yaw = self.rotation[0]
            self.alive = True
            self.team = dictionary['agentTeam']
