"""
模块：simple_formation 编队场景
智能体需要围绕一个中心地标形成圆形编队。
使用角度排序和匈牙利算法进行最优位置匹配。
"""
import numpy as np
from ..core import World, Agent, Landmark
from ..scenario import BaseScenario
from scipy.optimize import linear_sum_assignment


def get_thetas(poses):
    thetas = [None]*len(poses)
    for i in range(len(poses)):
        thetas[i] = find_angle(poses[i])
    return thetas


def find_angle(pose):
    angle = np.arctan2(pose[1], pose[0])
    if angle<0:
        angle += 2*np.pi
    return angle

class ScenarioConfig(object):
    '''编队场景配置类'''
    num_agents = 9
    num_landmarks = 3
    dist_threshold = 0.1
    arena_size = 1
    identity_size = 0

class Scenario(BaseScenario):
    def __init__(self, num_agents=4, dist_threshold=0.1, arena_size=1, identity_size=0, process_id=-1):
        self.num_agents = ScenarioConfig.num_agents
        self.target_radius = 0.5
        self.ideal_theta_separation = (2*np.pi)/self.num_agents
        self.arena_size = arena_size
        self.dist_thres = 0.05
        self.theta_thres = 0.1
        self.identity_size = identity_size

    def make_world(self):
        world = World()
        world.dim_c = 2
        num_agents = self.num_agents
        num_landmarks = 3
        world.collaborative = False
        
        world.agents = [Agent(iden=i) for i in range(num_agents)]
        for i, agent in enumerate(world.agents):
            agent.name = 'agent %d' % i
            agent.collide = True
            agent.silent = True
            agent.size = 0.05
            agent.adversary = False
        
        world.landmarks = [Landmark() for i in range(num_landmarks)]
        for i, landmark in enumerate(world.landmarks):
            landmark.name = 'landmark %d' % i
            landmark.collide = False
            landmark.movable = False
            landmark.size = 0.03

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
        for i, landmark in enumerate(world.landmarks):
            landmark.state.p_pos = np.random.uniform(-.5*self.arena_size, .5*self.arena_size, world.dim_p)
            landmark.state.p_vel = np.zeros(world.dim_p)

        world.steps = 0
        world.dists = []

    def reward(self, agent, world):
        if agent.iden == 0:
            landmark_pose = world.landmarks[0].state.p_pos
            relative_poses = [agent.state.p_pos - landmark_pose for agent in world.agents]
            thetas = get_thetas(relative_poses)
            theta_min = min(thetas)
            expected_poses = [landmark_pose + self.target_radius * np.array(
                              [np.cos(theta_min + i*self.ideal_theta_separation), 
                               np.sin(theta_min + i*self.ideal_theta_separation)])
                              for i in range(self.num_agents)]
            
            dists = np.array([[np.linalg.norm(a.state.p_pos - pos) for pos in expected_poses] for a in world.agents])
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
        index_onehot = np.zeros(shape=(9,), dtype=int)
        index_onehot[agent.iden] = 1
        default_obs = np.concatenate([agent.state.p_vel] + [agent.state.p_pos] + entity_pos + [index_onehot])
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
