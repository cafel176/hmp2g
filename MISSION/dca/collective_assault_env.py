"""
模块：DCA 环境主逻辑（collective_assault_env）
定义了集体突击（Collective Assault）场景的 Gym 环境类 collective_assaultEnvV1。
包含：环境初始化、重置、观测生成、奖励计算、距离矩阵等核心功能。
"""
import time, gym
import numpy as np
from UTIL.tensor_ops import my_view
from .core import World, Agent

class collective_assaultEnvV1(gym.Env):
    """集体突击（DCA）场景的 Gym 环境。
    
    红蓝双方对抗：蓝方（防守方，MARL 策略控制）vs 红方（攻击方，脚本 AI 控制）。
    每个智能体可通过扇形激光攻击敌方，被命中即死亡。
    """
    metadata = {'render.modes': ['human']}
    
    def __init__(self, numguards =5, numattackers = 5, size=1.0):
        """初始化环境。
        
        Args:
            numguards: 防守方智能体数量
            numattackers: 攻击方智能体数量
            size: 地图尺寸缩放因子
        """
        from .collective_assault_parallel_run import ScenarioConfig
        self.init_dis = ScenarioConfig.init_distance
        self.half_death_reward = ScenarioConfig.half_death_reward
        self.random_jam_prob = ScenarioConfig.random_jam_prob
        self.ScenarioConfig = ScenarioConfig
        self.world = World()
        self.world.wall_pos=[-1*size,1*size,-1*size,1*size]
        self.world.init_box=[-1*5,1*5,-1*5,1*5]
        self.world.fortDim = 0.15   # radius
        self.world.doorLoc = np.array([0,0]) #
        self.world.numGuards = numguards  # initial number of guards, attackers and bullets
        self.world.numAttackers = numattackers
        self.world.numAgents = self.world.numGuards + self.world.numAttackers
        self.world.numAliveGuards, self.world.numAliveAttackers, self.world.numAliveAgents = self.world.numGuards, self.world.numAttackers, self.world.numAgents
        self.world.atttacker_reached = False     ## did any attacker succeed to reach the gate?
        self.world.shared_resorce = {}
        self.attacker_reward_sum = 0
        self.guard_reward_sum = 0
        self.world.agents = [Agent(iden=i) for i in range(self.world.numAgents)]
        for i, agent in enumerate(self.world.agents):
            agent.name = 'agent %d' % (i+1)
            agent.collide = False
            agent.collide_wall = True
            agent.silent = True
            agent.bullets_is_limited = False #
            agent.attacker = False if i < self.world.numGuards else True
            agent.accel = ScenarioConfig.agent_acc  ## guard
            agent.max_speed = ScenarioConfig.agent_max_speed  #
            agent.max_rot = ScenarioConfig.agent_max_rot ## a
            agent.action_callback = self.action_callback if agent.attacker else None #

        self.viewers = [None]
        self.render_geoms = None
        self.shared_viewer = True
        self.world.time_step = 0
        self.world.max_time_steps = None #  set inside malib/environments/collective_assault 最大步数为100 在外围初始化
        self.world.vizDead = True         # whether to visualize the dead agents
        self.world.vizAttn = True        # whether to visualize attentions
        self.world.gameResult = np.array([0,0,0,0,0]) #  [guards all win, guard win, attacker all win, attcker win, draw]
        self.reset_world()

    # a fake callback, don't know what's for, do not del it 
    def action_callback(self, agent, world):
        """空动作回调（为攻击方智能体保留，供脚本 AI 使用）。"""
        pass


    def reset_world(self):
        """重置世界到初始状态。
        
        随机生成旋转角度，将蓝方和红方分别放置在地图两侧，
        支持攻击者数量波动（fluctuation）和大量智能体时的缩放布局。
        """
        # light green for guards and light red for attackers
        self.world.render_reset_flag = True
        self.world.time_step = 0
        self.world.bullets = [] ##
        self.world.numAliveAttackers = self.world.numAttackers
        self.world.numAliveGuards = self.world.numGuards
        self.world.numAliveAgents = self.world.numAgents
        self.world.gameResult[:] = 0
        theta = (2*np.random.rand()-1)*np.pi
        self.world.init_theta = theta
        rotate = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])

        init_exclude_attacker = []
        def gen_exclude_list(max, fluct):
            n_attacker = np.random.randint(
                low=(max-fluct), 
                high=(max+1))
            init_exclude_attacker = np.random.choice(np.arange(max), size=max-n_attacker, replace=False).tolist()
            return init_exclude_attacker

        if self.ScenarioConfig.enable_attacker_fluctuation:
            init_exclude_attacker = gen_exclude_list(max=self.ScenarioConfig.num_attackers, fluct=self.ScenarioConfig.attacker_fluctuation)

        cnt_n_attacker = 0
        for i, agent in enumerate(self.world.agents):
            agent.alive = True
            agent.color = np.array([0.0, 1.0, 0.0]) if not agent.attacker else np.array([1.0, 0.0, 0.0])
            agent.vel = np.zeros(self.world.dim_p-1)    ##
            # agent.state.c = np.zeros(self.world.dim_c)
            agent.atk_rad = (theta+np.pi) + (np.random.rand()-0.5)/12 if agent.attacker else (theta + (np.random.rand()-0.5)/12)

            xMin, xMax, yMin, yMax = self.world.init_box
            xMid = xMin/2 + xMax/2
            yMid = yMin/2 + yMax/2
            xInitDis = self.init_dis

            if agent.attacker:
                #随机初始化位置
                x_ = xMid+xInitDis/2
                y_ = (yMax-yMin)/self.world.numAttackers*(agent.iden - self.world.numGuards +0.5) + yMin
                agent.pos = np.array([x_, y_])
                agent.pos += (np.random.randn(2,)-0.5)/10

                if self.world.numAttackers>48:
                    centering = np.array([xMid, yMid])
                    ratio = 1
                    if agent.iden%3 == 0:
                        ratio = 0.5
                    if agent.iden%3 == 1:
                        ratio = 0.75
                    agent.pos = centering + (agent.pos-centering)*ratio

                agent.pos = np.dot(agent.pos, rotate.T)
                if cnt_n_attacker in init_exclude_attacker:
                    agent.alive = False
                    agent.wasHitBy = None
                cnt_n_attacker += 1
                agent.terrain = np.nan

            else:
                #随机初始化位置
                x_ = xMid-xInitDis/2
                y_ = (yMax-yMin)/self.world.numGuards*(agent.iden+0.5) + yMin
                agent.pos = np.array([x_, y_])
                agent.pos += (np.random.randn(2,)-0.5)/10

                if self.world.numGuards>48:
                    centering = np.array([xMid, yMid])
                    ratio = 1
                    if agent.iden%3 == 0:
                        ratio = 0.5
                    if agent.iden%3 == 1:
                        ratio = 0.75
                    agent.pos = centering + (agent.pos-centering)*ratio # 以地图中心为中心，按照ratio放射向量变换位置

                agent.pos = np.dot(agent.pos, rotate.T)

            agent.numHit = 0
            agent.numWasHit = 0
            agent.hit = False
            agent.wasHit = False

    # return all agents that are attackers
    def alive_attackers(self):
        """获取所有存活的攻击方智能体。"""
        return [agent for agent in self.world.agents if ( (agent.alive or agent.justDied) and agent.attacker)]
    # return all agents that are not attackers
    def alive_guards(self):
        """获取所有存活的防守方智能体。"""
        return [agent for agent in self.world.agents if ( (agent.alive or agent.justDied) and not agent.attacker)]


    # return all agents that are attackers
    def attackers(self):
        """获取所有攻击方智能体（包含已死亡）。"""
        return [agent for agent in self.world.agents if (agent.attacker)]
    # return all agents that are not attackers
    def guards(self):
        """获取所有防守方智能体（包含已死亡）。"""
        return [agent for agent in self.world.agents if (not agent.attacker)]

    def reward(self, agent):
        """计算单个智能体的奖励。"""
        if agent.alive or agent.justDied:
            main_reward = self.attacker_reward(agent) if agent.attacker else self.guard_reward(agent)
        else:
            main_reward = 0
        return main_reward

    def attacker_reward(self, agent):
        """计算攻击方的奖励：命中 +1，被命中 -1（或 -0.5 若 half_death_reward 开启）。"""
        rew3, rew4 = 0,0
        for agents in self.alive_attackers():
            if agents.hit:
                rew3 = +1
            if agents.wasHit:
                rew4 = -1 if not self.half_death_reward else -0.5

        self.attacker_reward_sum = rew3+rew4
        return self.attacker_reward_sum

    def guard_reward(self, agent):
        """计算防守方的奖励：命中 +1，被命中 -1（或 -0.5 若 half_death_reward 开启）。"""
        rew5, rew6 = 0,0
        if agent.hit:
            rew5 += 1
        if agent.wasHit:
            rew6 = -1 if not self.half_death_reward else -0.5
        self.guard_reward_sum = rew5+rew6

        return self.guard_reward_sum

    raw_obs_size = -1
    class raw_obs_array(object):
        """内部原始观测数组缓冲区，支持动态和固定大小两种模式。"""
        def __init__(self):
            if collective_assaultEnvV1.raw_obs_size==-1:
                self.guards_group = []
                self.nosize = True
            else:
                self.guards_group = np.zeros(shape=(collective_assaultEnvV1.raw_obs_size), dtype=np.float32)
                self.nosize = False
                self.p = 0

        def append(self, buf):
            if self.nosize:
                self.guards_group.append(buf)
            else:
                L = len(buf)
                self.guards_group[self.p:self.p+L] = buf[:]
                self.p += L

        def get(self):
            if self.nosize:
                self.guards_group = np.concatenate(self.guards_group)
                collective_assaultEnvV1.raw_obs_size = len(self.guards_group)
            return self.guards_group


    @staticmethod
    def get_binary_array(n_int, n_bits=8, dtype=np.float32):
        """将整数数组转换为二进制位表示。
        
        Args:
            n_int: 整数数组
            n_bits: 编码位数
            dtype: 输出数据类型
        
        Returns:
            形状为 (*n_int.shape, n_bits) 的二进制数组
        """
        arr = np.zeros((*n_int.shape, n_bits), dtype=dtype)
        pointer = 0
        for i in range(n_bits):
            arr[:, i] = (n_int%2==1).astype(int)
            n_int = n_int / 2
            n_int = n_int.astype(np.int8)
        return arr

    @staticmethod
    def item_random_mv(src, dst, prob, rand=False):
        """将 src 中的部分元素以概率 prob 随机移动到 dst。
        
        Args:
            src: 源数组
            dst: 目标数组
            prob: 移动概率
            rand: 是否先打乱 src
        
        Returns:
            移动后的 src 和 dst
        """
        assert len(src.shape)==1; assert len(dst.shape)==1
        if rand: np.random.shuffle(src)
        len_src = len(src)
        n_mv = (np.random.rand(len_src) < prob).sum()
        item_mv = src[range(len_src-n_mv,len_src)]
        src = src[range(0,0+len_src-n_mv)]
        dst = np.concatenate((item_mv, dst))
        return src, dst

    def observation(self, agent, world, get_obs_dim=False):
        """生成智能体的观测。
        
        观测包含：
        - 存活标志、位置、攻击角度、速度、ID、地形值、独热编码
        - 可见范围内的友方和敌方信息（支持随机干扰 random_jam_prob）
        
        Args:
            agent: 目标智能体
            world: 世界对象
            get_obs_dim: 若为 True 仅返回观测维度
        
        Returns:
            agent_obs: 观测数组
            info_n: 包含可见友方/敌方 ID 和存活状态的信息字典
        """
        if get_obs_dim: return 12*16
        if agent.iden == 0:
            num_guards = self.world.numGuards
            num_attackers = self.world.numAttackers
            n_int = np.arange(num_guards+num_attackers)
            bi_hot = self.get_binary_array(n_int, 8)

            self.obs_arr = self.raw_obs_array()
            for guard in self.guards():
                self.obs_arr.append([guard.alive])
                self.obs_arr.append(guard.pos)
                self.obs_arr.append([guard.atk_rad])
                self.obs_arr.append(guard.vel)
                self.obs_arr.append([guard.iden])
                self.obs_arr.append([guard.terrain])
                self.obs_arr.append(bi_hot[guard.iden])
            for attacker in self.attackers():
                self.obs_arr.append([attacker.alive])
                self.obs_arr.append(attacker.pos)
                self.obs_arr.append([attacker.atk_rad])
                self.obs_arr.append(attacker.vel)
                self.obs_arr.append([attacker.iden])
                self.obs_arr.append([attacker.terrain])
                self.obs_arr.append(bi_hot[attacker.iden])
            shit = self.obs_arr.get()
            self.new_obs = shit.astype(np.float32)
            self.dec = {'alive':0,
                        'pos':range(1,3),
                        'ang':3,
                        'vel':range(4,6),
                        'id':6,
                        'terrain':7,
                        'bi_hot':range(8, 16)}
            self.obs_range = 2.0
            self.n_object = self.world.numGuards + self.world.numAttackers
            self.obs = my_view(self.new_obs, [self.n_object, -1])
            self.dis = distance_matrix(self.obs[:,self.dec['pos']])
            # set almost inf distance for dead agents
            self.h_alive = np.array([attacker.alive for attacker in self.attackers()])
            self.f_alive = np.array([guard.alive for guard in self.guards()])
            alive_all = np.concatenate((self.f_alive, self.h_alive))
            self.dis[~alive_all,:] = +np.inf
            self.dis[:,~alive_all] = +np.inf
            # 没有考虑智能体是否存活？？？
            guards_uid = range(0,num_guards)
            attackers_uid = range(num_guards,num_attackers+num_guards)
            self.f2h_dis = self.dis[guards_uid, :][:, attackers_uid]
            self.f2f_dis = self.dis[guards_uid, :][:, guards_uid]
            self.agent_emb = self.obs[guards_uid]
            self.hostile_emb = self.obs[attackers_uid]
            self.world.shared_resorce['distance_matrix'] = self.dis
            self.world.shared_resorce['guards_uid'] = np.array(guards_uid)
            self.world.shared_resorce['attackers_uid'] = np.array(attackers_uid)

        A_id = agent.iden
        a2h_dis = self.f2h_dis[A_id]
        a2f_dis = self.f2f_dis[A_id]
        vis_n = 6
        h_iden_sort = np.argsort(a2h_dis)[:vis_n]
        f_iden_sort = np.argsort(a2f_dis)[:vis_n]
        # np.random.shuffle(h_iden_sort)
        # np.random.shuffle(f_iden_sort)
        if not agent.alive:
            agent_obs = np.zeros(shape=(self.agent_emb.shape[-1] *vis_n*2,))
            info_n = {'vis_f': None, 'vis_h':None, 'alive': False}
            return agent_obs, info_n


        # observe hostile:: dis array([4, 6, 3, 5, 2, 7])  shuf array([5, 2, 3, 6, 7, 4])
        a2h_dis_sorted = a2h_dis[h_iden_sort]
        hostile_vis_mask = (a2h_dis_sorted<=self.obs_range) & (self.h_alive[h_iden_sort])
        vis_index = h_iden_sort[hostile_vis_mask]
        invis_index = h_iden_sort[~hostile_vis_mask]
        vis_index, invis_index = self.item_random_mv(src=vis_index, dst=invis_index,prob=self.random_jam_prob, rand=True)
        _ind = np.concatenate((vis_index, invis_index))
        _msk = np.concatenate((vis_index<0, invis_index>=0)) # "<0" project to False; ">=0" project to True
        a2h_sort = self.hostile_emb[_ind]
        a2h_sort[_msk] = 0
        a2h_sort_filtered = a2h_sort

        a2f_dis_sorted = a2f_dis[f_iden_sort]
        friend_vis_mask = (a2f_dis_sorted<=(self.obs_range*1.5)) & (self.f_alive[f_iden_sort])
        vis_index = f_iden_sort[friend_vis_mask]
        self_index = vis_index[:1]  # 自身的索引
        vis_index = vis_index[1:]  # 可见友方的索引
        invis_index = f_iden_sort[~friend_vis_mask] # 不可见友方的索引
        vis_index, invis_index = self.item_random_mv(src=vis_index, dst=invis_index,prob=self.random_jam_prob, rand=True)
        _ind = np.concatenate((self_index, vis_index, invis_index))
        _msk = np.concatenate((self_index<0, vis_index<0, invis_index>=0)) # "<0" project to False; ">=0" project to True
        a2f_sort = self.agent_emb[_ind]
        a2f_sort[_msk] = 0
        a2f_sort_filtered = a2f_sort

        agent_obs = np.concatenate((a2f_sort_filtered.flatten(), a2h_sort_filtered.flatten()))

        info_n = {'vis_f': f_iden_sort, 'vis_h':h_iden_sort[a2h_dis_sorted<self.obs_range], 'alive': True}
        return agent_obs, info_n

def distance_matrix(A):
    """计算点集 A 中所有点两两之间的欧氏距离。
    
    Args:
        A: 形状为 (..., N, 2) 的点集
    
    Returns:
        形状为 (..., N, N) 的距离矩阵
    """
    assert A.shape[-1] == 2 # assert 2D situation
    n_subject = A.shape[-2] # is 2
    A = np.repeat(np.expand_dims(A,-2), n_subject, axis=-2) # =>(64, 100, 100, 2)
    At = np.swapaxes(A,-2,-3) # =>(64, 100, 100, 2)
    dis = At-A # =>(64, 100, 100, 2)
    dis = np.linalg.norm(dis, axis=-1)
    return dis