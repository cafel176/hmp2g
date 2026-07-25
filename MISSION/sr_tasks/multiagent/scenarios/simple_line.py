"""
模块：simple_line 场景
智能体需要在两个地标之间形成一条直线的编队场景。
使用二分图匹配（匈牙利算法）计算最优编队位置。
"""
import numpy as np
from ..core import World, Agent, Landmark
from ..scenario import BaseScenario
from scipy.optimize import linear_sum_assignment


class Scenario(BaseScenario):
    def __init__(self, num_agents=4, dist_threshold=0.1, arena_size=1, identity_size=0):
        self.arena_size = arena_size
        self.num_agents = num_agents
        self.total_sep = 1.25*self.arena_size
        self.ideal_sep = self.total_sep / (num_agents-1)
        self.dist_thres = 0.05
        self.identity_size = identity_size

    def make_world(self):
        world = World()
        world.dim_c = 2
        num_agents = self.num_agents
        num_landmarks = 2
        world.collaborative = False
        
        world.agents = [Agent(iden=i) for i in range(num_agents)]
        for i, agent in enumerate(world.agents):
            agent.name = 'agent %d' % i
            agent.collide = True
            agent.silent = True
            agent.size = 0.03
            agent.adversary = False
        
        world.landmarks = [Landmark() for i in range(num_landmarks)]
        for i, landmark in enumerate(world.landmarks):
            landmark.name = 'landmark %d' % i
            landmark.collide = False
            landmark.movable = False
            landmark.size = 0.02

        self.reset_world(world)
        world.dists = []
        return world

    def reset_world(self, world):
        for i, agent in enumerate(world.agents):
            agent.color = np.array([0.35, 0.35, 0.85])

        for i, landmark in enumerate(world.landmarks):
            landmark.color = np.array([0.25, 0.25, 0.25])
        
        for agent in world.agents:
            agent.state.p_pos = np.random.uniform(-self.arena_size, self.arena_size, world.dim_p)
            agent.state.p_vel = np.zeros(world.dim_p)
            agent.state.c = np.zeros(world.dim_c)

        world.landmarks[0].state.p_pos = np.random.uniform(-.25*self.arena_size, .25*self.arena_size, world.dim_p)
        world.landmarks[0].state.p_vel = np.zeros(world.dim_p)
        
        theta = np.random.uniform(0, 2*np.pi)
        loc = world.landmarks[0].state.p_pos + self.total_sep*np.array([np.cos(theta), np.sin(theta)])
        while not(abs(loc[0])<self.arena_size and abs(loc[1])<self.arena_size):
            theta += np.radians(5)
            loc = world.landmarks[0].state.p_pos + self.total_sep*np.array([np.cos(theta), np.sin(theta)])

        world.landmarks[1].state.p_pos = loc
        world.landmarks[1].state.p_vel = np.zeros(world.dim_p)

        self.expected_positions = [world.landmarks[0].state.p_pos + i*self.ideal_sep*np.array([np.cos(theta), np.sin(theta)]) 
                                   for i in range(len(world.agents))]

        world.steps = 0
        world.dists = []

    def reward(self, agent, world):
        if agent.iden == 0:
            dists = np.array([[np.linalg.norm(a.state.p_pos - pos) for pos in self.expected_positions] for a in world.agents])
            self.delta_dists = self._bipartite_min_dists(dists) 
            world.dists = self.delta_dists

            total_penalty = np.mean(np.clip(self.delta_dists, 0, 2))
            self.joint_reward = -total_penalty
            
        return self.joint_reward

    def _bipartite_min_dists(self, dists):
        ri, ci = linear_sum_assignment(dists)
        min_dists = dists[ri, ci]
        return min_dists

    def observation(self, agent, world):
        entity_pos = [entity.state.p_pos - agent.state.p_pos for entity in world.landmarks]
        default_obs = np.concatenate([agent.state.p_vel] + [agent.state.p_pos] + entity_pos)
        if self.identity_size != 0:
            identified_obs = np.append(np.eye(self.identity_size)[agent.iden],default_obs)
            return identified_obs
        return default_obs

    def done(self, agent, world):
        condition1 = world.steps >= world.MaxEpisodeStep
        self.is_success = np.all(self.delta_dists < self.dist_thres)
        return condition1 or self.is_success

    def info(self, agent, world):
        return {'is_success': self.is_success, 'world_steps': world.steps,
                'reward':self.joint_reward, 'dists':self.delta_dists.mean()}
