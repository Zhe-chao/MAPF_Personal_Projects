import numpy as np
import gymnasium as gym
from typing import List, Dict, Tuple, Optional, Any

class MultiAgentEnvWrapper:
    """
    多智能体环境的包装器，用于与MADDPG算法接口
    提供统一的接口，简化多智能体环境的交互
    """
    
    def __init__(
        self, 
        env: gym.Env,
        global_state_extraction: Optional[callable] = None
    ):
        """
        初始化包装器
        
        参数:
            env: 原始环境，要求有reset和step方法
            global_state_extraction: 用于从环境提取全局状态的函数，如果为None则使用默认方法
        """
        self.env = env
        self.num_agents = env.num_agents
        self.observation_space = env.observation_space
        self.action_space = env.action_space
        self.global_state_extraction = global_state_extraction
        
    def reset(self, **kwargs):
        """重置环境并返回初始观察和信息"""
        observations, info = self.env.reset(**kwargs)
        
        # 提取全局状态
        global_state = self._extract_global_state(observations, info)
        
        return observations, global_state, info
    
    def step(self, actions):
        """
        执行一步环境交互
        
        参数:
            actions: 每个智能体的动作列表
            
        返回:
            observations: 每个智能体的观察
            global_state: 全局状态
            rewards: 每个智能体的奖励
            terminated: 是否结束
            truncated: 是否截断
            info: 额外信息
        """
        observations, rewards, terminated, truncated, info = self.env.step(actions)
        
        # 提取全局状态
        global_state = self._extract_global_state(observations, info)
        
        # 封装终止标志
        dones = [terminated] * self.num_agents
        if truncated:
            dones = [True] * self.num_agents
            
        return observations, global_state, rewards, dones, truncated, info
    
    def _extract_global_state(self, observations, info):
        """
        从环境提取全局状态
        默认将所有智能体的观察拼接作为全局状态
        
        参数:
            observations: 每个智能体的观察
            info: 环境信息
            
        返回:
            global_state: 全局状态
        """
        if self.global_state_extraction is not None:
            return self.global_state_extraction(observations, info)
        
        # 默认将所有智能体的观察拼接作为全局状态
        return np.concatenate(observations, axis=0)
    
    def get_env_info(self):
        """获取环境信息"""
        return {
            'num_agents': self.num_agents,
            'obs_shape': self.observation_space.shape[0],
            'action_shape': (1 if isinstance(self.action_space, gym.spaces.Discrete) 
                            else self.action_space.shape[0]),
            'discrete_action': isinstance(self.action_space, gym.spaces.Discrete),
            'action_dim': (self.action_space.n if isinstance(self.action_space, gym.spaces.Discrete)
                          else self.action_space.shape[0])
        }
    
    @property
    def unwrapped(self):
        """获取原始环境"""
        return self.env
    
    def render(self, *args, **kwargs):
        """渲染环境"""
        return self.env.render(*args, **kwargs)
    
    def close(self):
        """关闭环境"""
        return self.env.close() 