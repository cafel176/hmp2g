"""
动作转换器模块
提供多种版本的动作转换器，将算法输出的离散动作索引
转换为环境可执行的动作编码。
"""
import numpy as np
from config import GlobalConfig
from UTIL.colorful import *
from UTIL.tensor_ops import __hash__
from MISSION.uhmap.actset_lookup import encode_action_as_digits
from MISSION.uhmap.actionset_v3 import strActionToDigits, ActDigitLen

class LegacyUmapActionConverter():
    """遗留版本动作转换器（V1）
    
    将离散动作索引转换为 Umap 环境的动作编码。
    支持 RLA_UAV_Support 类型的智能体，包含动作修正逻辑。
    
    关键属性:
        SELF_TEAM_ASSUME (int): 己方队伍编号
        OPP_TEAM_ASSUME (int): 敌方队伍编号
        OPP_NUM_ASSUME (int): 敌方智能体数量
        dictionary_args (list): 动作编码字典
    """
    def __init__(self, SELF_TEAM_ASSUME, OPP_TEAM_ASSUME, OPP_NUM_ASSUME) -> None:
        self.SELF_TEAM_ASSUME = SELF_TEAM_ASSUME
        self.OPP_TEAM_ASSUME = OPP_TEAM_ASSUME
        self.OPP_NUM_ASSUME = OPP_NUM_ASSUME
        # (main_cmd, sub_cmd, x=None, y=None, z=None, UID=None, T=None, T_index=None)
        self.dictionary_args = [
            ('N/A',         'N/A',              None, None, None, None, None, None),   # 0
            ('Idle',        'DynamicGuard',     None, None, None, None, None, None),   # 1
            ('Idle',        'StaticAlert',      None, None, None, None, None, None),   # 2
            ('Idle',        'AsFarAsPossible',              None, None, None, None, None, None),   # 4
            ('Idle',        'StayWhenTargetInRange',        None, None, None, None, None, None),   # 5
            ('SpecificMoving',      'Dir+X',    None, None, None, None, None, None),   # 7
            ('SpecificMoving',      'Dir+Y',    None, None, None, None, None, None),   # 8
            ('SpecificMoving',      'Dir-X',    None, None, None, None, None, None),   # 9
            ('SpecificMoving',      'Dir-Y',    None, None, None, None, None, None),   # 10
        ] 
        for i in range(self.OPP_NUM_ASSUME):
            self.dictionary_args.append( ('SpecificAttacking',   'N/A',      None, None, None, None, OPP_TEAM_ASSUME, i) )

    def convert_act_arr(self, type, a):
        if type == 'RLA_UAV_Support':
            args = self.dictionary_args[a]
            # override wrong actions
            if args[0] == 'SpecificAttacking':
                return encode_action_as_digits('N/A',         'N/A',              None, None, None, None, None, None)
            # override incorrect actions
            if args[0] == 'Idle':
                return encode_action_as_digits('Idle',        'StaticAlert',      None, None, None, None, None, None)
            return encode_action_as_digits(*args)
        else:
            return encode_action_as_digits(*self.dictionary_args[a])

    def get_tp_avail_act(self, type):
        DISABLE = 0
        ENABLE = 1
        n_act = len(self.dictionary_args)
        ret = np.zeros(n_act) + ENABLE
        for i in range(n_act):
            args = self.dictionary_args[i]
            
            # for all kind of agents
            if args[0] == 'PatrolMoving':       ret[i] = DISABLE
            
            if type == 'RLA_UAV_Support':
                if args[0] == 'PatrolMoving':       ret[i] = DISABLE
                if args[0] == 'SpecificAttacking':  ret[i] = DISABLE
                if args[0] == 'Idle':               ret[i] = DISABLE
                if args[1] == 'StaticAlert':        ret[i] = ENABLE
        return ret
    
    def confirm_parameters_are_correct(self, team, agent_num, opp_agent_num):
        assert team == self.SELF_TEAM_ASSUME
        assert self.SELF_TEAM_ASSUME + self.OPP_TEAM_ASSUME == 1
        assert self.SELF_TEAM_ASSUME + self.OPP_TEAM_ASSUME == 1
        assert opp_agent_num == self.OPP_NUM_ASSUME



# ====================================================================
# Action Converter V2
# ====================================================================
class UmapActionConverterV2():
    """动作转换器 V2（ActionSet2）
    
    使用 ActionSet2 格式，支持 Idle、PatrolMoving 和 SpecificAttacking。
    """
    def __init__(self, SELF_TEAM_ASSUME, OPP_TEAM_ASSUME, OPP_NUM_ASSUME) -> None:
        self.SELF_TEAM_ASSUME = SELF_TEAM_ASSUME
        self.OPP_TEAM_ASSUME = OPP_TEAM_ASSUME
        self.OPP_NUM_ASSUME = OPP_NUM_ASSUME
        # (main_cmd, sub_cmd, x=None, y=None, z=None, UID=None, T=None, T_index=None)
        self.dictionary_args = [
            'ActionSet2::N/A;N/A'                        ,
            'ActionSet2::Idle;AsFarAsPossible'           ,
            'ActionSet2::PatrolMoving;Dir+X'             ,
            'ActionSet2::PatrolMoving;Dir+Y'             ,
            'ActionSet2::PatrolMoving;Dir-X'             ,
            'ActionSet2::PatrolMoving;Dir-Y'             ,
        ]
        for i in range(self.OPP_NUM_ASSUME):
            self.dictionary_args.append( f'ActionSet2::SpecificAttacking;T{OPP_TEAM_ASSUME}-{i}')
        self.ActDigitLen = ActDigitLen
        self.n_act = len(self.dictionary_args)

    def convert_act_arr(self, type, a):
        return np.array(strActionToDigits(self.dictionary_args[a]))

    def get_tp_avail_act(self, type):
        DISABLE = 0
        ENABLE = 1
        n_act = len(self.dictionary_args)
        ret = np.zeros(n_act) + ENABLE
        for i in range(n_act):
            args = self.dictionary_args[i]
            
            # for all kind of agents
            if args[0] == 'PatrolMoving':       ret[i] = DISABLE
            
            if type == 'RLA_UAV_Support':
                if args[0] == 'PatrolMoving':       ret[i] = DISABLE
                if args[0] == 'SpecificAttacking':  ret[i] = DISABLE
                if args[0] == 'Idle':               ret[i] = DISABLE
                if args[1] == 'StaticAlert':        ret[i] = ENABLE
        return ret

    def confirm_parameters_are_correct(self, team, agent_num, opp_agent_num):
        assert team == self.SELF_TEAM_ASSUME
        assert self.SELF_TEAM_ASSUME + self.OPP_TEAM_ASSUME == 1
        assert self.SELF_TEAM_ASSUME + self.OPP_TEAM_ASSUME == 1
        assert opp_agent_num == self.OPP_NUM_ASSUME
    



# ====================================================================
# Action Converter V4
# ====================================================================


class UmapActionConverterV4():
    """动作转换器 V4（ActionSet4，8方向移动）
    
    使用 ActionSet4 格式，仅包含 8 个方向的移动动作。
    """
    def __init__(self, SELF_TEAM_ASSUME, OPP_TEAM_ASSUME, OPP_NUM_ASSUME) -> None:
        self.dictionary_args = [
            'ActionSet4::MoveToDirection;X=1.0 Y=0.0 Z=0.0',
            'ActionSet4::MoveToDirection;X=1.0 Y=1.0 Z=0.0',
            'ActionSet4::MoveToDirection;X=0.0 Y=1.0 Z=0.0',
            'ActionSet4::MoveToDirection;X=-1.0 Y=1.0 Z=0.0',
            'ActionSet4::MoveToDirection;X=-1.0 Y=0.0 Z=0.0',
            'ActionSet4::MoveToDirection;X=-1.0 Y=-1.0 Z=0.0',
            'ActionSet4::MoveToDirection;X=0.0 Y=-1.0 Z=0.0',
            'ActionSet4::MoveToDirection;X=1.0 Y=-1.0 Z=0.0',
        ] 
        self.n_act = len(self.dictionary_args)
        self.ActDigitLen = ActDigitLen

    def convert_act_arr(self, type, a):
        return np.array(strActionToDigits(self.dictionary_args[a]))

    def get_tp_avail_act(self, type):
        DISABLE = 0; ENABLE = 1
        ret = np.zeros(self.n_act) + ENABLE  # enable all
        return ret

    def confirm_parameters_are_correct(self, team, agent_num, opp_agent_num):
        return
    



class ActionConvertV1Momentum():
    """动作转换器 V1 Momentum（带冲量的 8 方向移动）
    
    使用 ActionSet1::MoveToDirection2D@Z 格式，支持 8 个方向移动，
    高度 Z 固定为 550.0。
    """
    def __init__(self, SELF_TEAM_ASSUME, OPP_TEAM_ASSUME, OPP_NUM_ASSUME) -> None:
        self.SELF_TEAM_ASSUME = SELF_TEAM_ASSUME
        self.OPP_TEAM_ASSUME = OPP_TEAM_ASSUME
        self.OPP_NUM_ASSUME = OPP_NUM_ASSUME
        # (main_cmd, sub_cmd, x=None, y=None, z=None, UID=None, T=None, T_index=None)
        self.dictionary_args = [
            'ActionSet1::MoveToDirection2D@Z;X=1.0 Y=0.0 Z=550.0',
            'ActionSet1::MoveToDirection2D@Z;X=1.0 Y=1.0 Z=550.0',
            'ActionSet1::MoveToDirection2D@Z;X=0.0 Y=1.0 Z=550.0',
            'ActionSet1::MoveToDirection2D@Z;X=-1.0 Y=1.0 Z=550.0',
            'ActionSet1::MoveToDirection2D@Z;X=-1.0 Y=0.0 Z=550.0',
            'ActionSet1::MoveToDirection2D@Z;X=-1.0 Y=-1.0 Z=550.0',
            'ActionSet1::MoveToDirection2D@Z;X=0.0 Y=-1.0 Z=550.0',
            'ActionSet1::MoveToDirection2D@Z;X=1.0 Y=-1.0 Z=550.0',
        ]
        self.ActDigitLen = ActDigitLen
        self.n_act = len(self.dictionary_args)

    def convert_act_arr(self, type, a):
        return strActionToDigits(self.dictionary_args[a])

    def get_tp_avail_act(self, type):
        DISABLE = 0
        ENABLE = 1
        n_act = len(self.dictionary_args)
        ret = np.zeros(n_act) + ENABLE
        return ret

    def confirm_parameters_are_correct(self, team, agent_num, opp_agent_num):
        assert team == self.SELF_TEAM_ASSUME
        assert self.SELF_TEAM_ASSUME + self.OPP_TEAM_ASSUME == 1
        assert self.SELF_TEAM_ASSUME + self.OPP_TEAM_ASSUME == 1
        assert opp_agent_num == self.OPP_NUM_ASSUME

class ActionConvertAgentsWithCarrier():
    """带载具的智能体动作转换器
    
    支持 Idle、Special(Detach)、SpecificMoving 和 SpecificAttacking 等动作。
    """
    def __init__(self, SELF_TEAM_ASSUME, OPP_TEAM_ASSUME, OPP_NUM_ASSUME) -> None:
        self.SELF_TEAM_ASSUME = SELF_TEAM_ASSUME
        self.OPP_TEAM_ASSUME = OPP_TEAM_ASSUME
        self.OPP_NUM_ASSUME = OPP_NUM_ASSUME
        # (main_cmd, sub_cmd, x=None, y=None, z=None, UID=None, T=None, T_index=None)
        self.dictionary_args = [
            'ActionSet2::N/A;N/A',
            'ActionSet1::Idle;DynamicGuard',
            'ActionSet1::Idle;StaticAlert',
            'ActionSet1::Idle;AsFarAsPossible',
            'ActionSet1::Idle;StayWhenTargetInRange',
            'ActionSet1::Special;Detach',
            'ActionSet1::SpecificMoving;Dir+X',
            'ActionSet1::SpecificMoving;Dir+Y',
            'ActionSet1::SpecificMoving;Dir-X',
            'ActionSet1::SpecificMoving;Dir-Y',
        ] 
        for i in range(self.OPP_NUM_ASSUME):
            self.dictionary_args.append('ActionSet1::SpecificAttacking;T%d-%d'%(OPP_TEAM_ASSUME,i))
    
    def convert_act_arr(self, type, a):
        return strActionToDigits(self.dictionary_args[a])

    def get_tp_avail_act(self, type):
        DISABLE = 0
        ENABLE = 1
        n_act = len(self.dictionary_args)
        ret = np.zeros(n_act) + ENABLE
        return ret
    
    def confirm_parameters_are_correct(self, team, agent_num, opp_agent_num):
        assert team == self.SELF_TEAM_ASSUME
        assert self.SELF_TEAM_ASSUME + self.OPP_TEAM_ASSUME == 1
        assert self.SELF_TEAM_ASSUME + self.OPP_TEAM_ASSUME == 1
        assert opp_agent_num == self.OPP_NUM_ASSUME