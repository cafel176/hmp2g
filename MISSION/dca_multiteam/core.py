"""
模块：DCA 多队核心物理引擎（core）
定义了多队（2~3队）对抗场景的实体 Entity、智能体 Agent 和多智能体世界 World 类。
与 DCA 单队版本相比，增加了多队阵营支持、概率命中机制和缩圈（kill circle）功能。
"""
import numpy as np
import time
try:
    from numba import jit
except:
    from UTIL.tensor_ops import dummy_decorator as jit

# written by qth,2021/04/22
from scipy.optimize import linear_sum_assignment
from scipy.cluster.vq import kmeans2
from .cython_func import laser_hit_improve3
# action of the agent


# properties and state of physical world entity
class Entity(object):
    """物理世界实体的基类。
    
    定义位置、速度、碰撞、质量等基本物理属性。
    """
    def __init__(self, size = 0.05 ,color = None):
        # properties:
        self.size = size
        # entity can move / be pushed
        self.movable = False
        # entity collides with others
        self.collide = True
        # material density (affects mass)
        self.density = 25.0
        # max speed and accel
        self.max_speed = None
        self.accel = None
        # state
        self.initial_mass = 1.0
        
    @property
    def mass(self):
        return self.initial_mass



# properties of agent entities
class Agent(Entity):
    """多队环境中的智能体实体。
    
    扩展了 Entity，增加了多队 ID（team/tid/uid）、扇形射击、概率命中等相关属性。
    """
    def __init__(self, iden=None):
        super(Agent, self).__init__()
        # agents are movable by default
        self.movable = True
        # cannot send communication signals
        self.silent = False
        # cannot observe the world
        self.blind = False
        # physical motor noise amount
        self.u_noise = None
        # communication noise amount
        self.c_noise = None
        # control range
        self.u_range = 1.0
        # state
        self.act = None
        # script behavior to execute
        self.action_callback = None
        # script behavior to execute
        self.action_callback_test = None
        ## number of bullets hit
        self.hit = False        # in last time
        self.wasHit = False
        ## shooting cone's radius and width (in radian)
        self.shootRad = 0.4
        self.shootWin = np.pi/4
        self.alive = True   # alive/dead
        self.justDied = False   # helps compute reward for agent when it just died
        self.prevDist = None
        self.uid = -1          # 全局唯一 ID
        self.tid = -1          # 队伍内 ID
        if iden is not None:
            self.iden = iden

# multi-agent world
class World():
    """多队多智能体世界。
    
    与 DCA 单队版本不同，此版本支持多队（2~3队）自由对抗。
    核心特性：
    1. 多队阵营（team 属性区分敌友）
    2. 概率命中机制（基础 80% + 地形优势修正）
    3. 缩圈机制（kill circle）：随时间逐渐缩小的安全区，圈外智能体死亡
    """
    def __init__(self):
        ## lists of agents, entities and bullets (can change at execution-time!)
        self.agents = []
        self.landmarks = []
        self.bullets = []
        # communication channel dimensionality
        self.dim_c = 0
        # position dimensionality
        self.dim_p = 3  ## x, y, angle
        # color dimensionality
        self.dim_color = 3
        # simulation timestep
        self.dt = 0.1
        # physical damping
        self.damping = 0.25
        # contact response parameters
        self.contact_force = 1e+2
        self.contact_margin = 1e-10 # 1e-3
        ## wall positions
        from .collective_assault_parallel_run import ScenarioConfig
        self.s_cfg = ScenarioConfig


    # update state of the world
    def step(self):
        """执行一步世界更新。
        
        流程：
        1. 记录步进前的存活智能体
        2. 应用激光攻击效果（概率命中）
        3. 计算物理力并积分更新
        4. 更新缩圈（kill circle）判定
        """
        self.before_step_alive_agents = [a for a in self.agents if a.alive]
        ## -------- apply effects of laser ------------- ##
        self.apply_laser_effect()
        
        # ------------- Calculate total physical (p_force) on each agent ------------- #
        p_force = [None] * len(self.before_step_alive_agents)
        # apply agent physical controls
        p_force = self.apply_action_force(p_force)
        # calculates new state based on forces
        self.integrate_state(p_force)
        # 
        self.update_kill_circle()

    def update_kill_circle(self):
        """更新缩圈机制。
        
        从初始地图大小逐渐缩小到最终大小（size/3.5），
        在 StepsToNarrowCircle 步内完成。
        圈外的智能体被标记为死亡。
        """
        current_step = self.time_step
        terminal_cri_step = self.s_cfg.StepsToNarrowCircle
        init_cir_radius = self.s_cfg.size
        terminal_cir_radius = self.s_cfg.size/3.5

        self.current_cir_size = init_cir_radius + (terminal_cir_radius - init_cir_radius) * min((current_step/terminal_cri_step),1)
        current_cir_size_square = self.current_cir_size ** 2
        
        for _, agent in enumerate(self.before_step_alive_agents):
            if not agent.alive: continue
            dis_square = agent.pos[0]**2 + agent.pos[1]**2
            if dis_square > current_cir_size_square:
                agent.alive = False
                agent.wasHit = True
                agent.wasHitBy = None
                agent.justDied = True


    # gather agent action forces
    def apply_action_force(self, p_force):
        """收集存活智能体的动作力。"""
        for i,agent in enumerate(self.before_step_alive_agents):
            p_force[i] = agent.act[:2]
        return p_force

    def apply_wall_collision_force(self, p_force):
        """计算并施加墙壁碰撞力。"""
        for a,agent in enumerate(self.before_step_alive_agents):
            f = self.get_wall_collision_force(agent)
            if(f is not None):
                assert p_force[a] is not None
                p_force[a] = f + p_force[a]
        return p_force

    def set_terrain_adv(self):
        """为所有智能体设置地形高度值。"""
        terrain_A = self.s_cfg.terrain_parameters[0]
        terrain_B = self.s_cfg.terrain_parameters[1]
        if self.s_cfg.introduce_terrain:
            pos_arr = np.array([a.pos for a in self.before_step_alive_agents])
            terrain = self.get_terrain(pos_arr, theta=self.init_theta, A=terrain_A, B=terrain_B)
            for i,entity in enumerate(self.before_step_alive_agents):
                entity.terrain = terrain[i]
        else:
            for i,entity in enumerate(self.before_step_alive_agents):
                entity.terrain = 1.0


    def apply_laser_effect(self):
        """计算多队环境中的激光攻击效果。
        
        与单队版本的区别：
        1. 根据 team 区分敌友（不同 team 即为敌人）
        2. 命中为概率判定（基础 80% + 地形优势修正 ±10%）
        3. 不再是一击必杀
        """
        ## reset bullet hitting states
        for i,entity in enumerate(self.before_step_alive_agents):
            entity.hit = False
            entity.wasHit = False
            entity.wasHitBy = None

        for _, entity in enumerate(self.before_step_alive_agents):
            if entity.can_fire:
                for _, entity_b in enumerate(self.before_step_alive_agents):
                    if entity.team == entity_b.team: continue

                    fanRadius  = entity.shootRad*entity.terrain
                    fanOpenRad = entity.shootWin
                    fanDirRad  = entity.atk_rad
                    hit__4 = laser_hit_improve3(
                        entity.pos, entity_b.pos,
                        fanRadius, fanOpenRad, fanDirRad
                    )
                    if hit__4:
                        base_prob = 0.8
                        terrain_advantage_delta_limit = 0.1
                        terrain_advantage = max(min(
                            entity.terrain - entity_b.terrain,
                            terrain_advantage_delta_limit),
                            -terrain_advantage_delta_limit)
                        hit_prob_final = base_prob + terrain_advantage
                        if np.random.rand() < hit_prob_final:
                            entity.hit = True
                            entity_b.wasHit = True
                            entity_b.wasHitBy = entity

        # update just died state of dead agents
        for agent in self.agents:
            if not agent.alive:
                agent.justDied = False

        ## laser directly kills with one shot
        for agent in self.before_step_alive_agents:
            if agent.wasHit:
                agent.alive = False
                agent.justDied = True

    # integrate physical state
    def integrate_state(self, p_force):
        """积分更新智能体的物理状态（位置、速度、攻击角度）。"""
        def reg_angle(rad):
            return (rad + np.pi)%(2*np.pi) -np.pi
        for i,entity in enumerate(self.before_step_alive_agents):
            if not entity.movable: continue
            entity.vel = entity.vel * (1 - self.damping)
            if (p_force[i] is not None):
                entity.vel += (p_force[i] / entity.mass) * self.dt
            if entity.max_speed is not None:
                speed = np.sqrt(np.square(entity.vel[0]) + np.square(entity.vel[1]))
                if speed > entity.max_speed:
                    entity.vel = entity.vel / np.sqrt(np.square(entity.vel[0]) +
                                                                    np.square(entity.vel[1])) * entity.max_speed
            ## simple model for rotation
            if entity.alive:
                entity.atk_rad += entity.act[2]
                entity.atk_rad = reg_angle(entity.atk_rad)
                
            entity.pos += entity.vel * self.dt


    # taking higher position, taking shoot range advantage
    @staticmethod
    @jit
    def get_terrain(arr, theta, A, B):
        """计算地形高度。"""
        # A = 0.05; B=0.2
        X=arr[:,0]; Y=arr[:,1]
        X_ = X*np.cos(theta) + Y*np.sin(theta)
        Y_ = -X*np.sin(theta) + Y*np.cos(theta)
        Z = -1 +B*( (0.1*X_) ** 2 + (0.1*Y_) ** 2 )- A * np.cos(2 * np.pi * (0.3*X_))  - A * np.cos(2 * np.pi * (0.5*Y_))
        return -Z


    #  fanRadius = agent.shootRad*agent.terrain
    #  fanOpenRad = agent.shootWin
    #  fanDirRad = agent.atk_rad
    def get_tri_pts_arr(self, agent):
        """计算智能体扇形攻击区域的三个顶点坐标。"""
        max_fire_range = agent.shootRad
        terrain = agent.terrain
        # assert terrain > 0.7 and terrain <= 1.2, (terrain, 'overflow')
        fire_range_fix = max_fire_range*terrain
        ang = agent.atk_rad
        # pt1 = agent.pos + agent.size*np.array([np.cos(ang), np.sin(ang)]) # 这句代码把发射点从中心点往atk_rad方向偏移一点
        pt1 = agent.pos # 去除掉，使得智能体的size不再影响攻击范围
        pt2 = pt1 + fire_range_fix*np.array([np.cos(ang+agent.shootWin/2), np.sin(ang+agent.shootWin/2)])
        pt3 = pt1 + fire_range_fix*np.array([np.cos(ang-agent.shootWin/2), np.sin(ang-agent.shootWin/2)])
        A = np.array([[pt1[0], pt2[0], pt3[0]],
                      [pt1[1], pt2[1], pt3[1]]])       
        return A, fire_range_fix





    # collision force with wall
    def get_wall_collision_force(self, entity):
        """计算墙壁碰撞排斥力。"""
        if not entity.collide_wall:
            return None # not a collider
        xmin,xmax,ymin,ymax = self.wall_pos
        x,y = entity.pos
        size = entity.size
        dists = np.array([x-(size+xmin), xmax-x-size, y-size-ymin, ymax-y-size])
        if (dists>0).all(): return np.array([0,0])

        # softmax penetration
        k = self.contact_margin
        penetration = np.logaddexp(0, -dists/k)*k
        fx1,fx2,fy1,fy2 = self.contact_force * penetration
        force = [fx1-fx2,fy1-fy2]
        return force