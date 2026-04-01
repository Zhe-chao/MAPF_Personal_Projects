#!/usr/bin/env python
# 测试模块导入

import os
import sys
import torch
import numpy as np

# 将项目根目录添加到系统路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """测试各个模块的导入"""
    print("开始测试模块导入...")
    
    try:
        # 测试环境模块
        print("\n测试环境模块...")
        from src.env import LMAPFEnv
        print("✓ 环境模块导入成功")
        
        # 测试网络模块
        print("\n测试网络模块...")
        from src.models import Actor, Critic, AttentionCritic
        print("✓ 网络模块导入成功")
        
        # 测试工具模块
        print("\n测试工具模块...")
        from src.utils import ReplayBuffer, PrioritizedReplayBuffer
        print("✓ 工具模块导入成功")
        
        # 测试配置模块
        print("\n测试配置模块...")
        from src.configs import ENV_CONFIG, AGENT_CONFIG, TRAIN_CONFIG, DIR_CONFIG
        print("✓ 配置模块导入成功")
        
        # 测试MADDPG模块
        print("\n测试MADDPG模块...")
        from src.maddpg import MADDPG, MADDPGAgent
        print("✓ MADDPG模块导入成功")
        
        # 测试创建一个简单的环境
        print("\n测试创建环境...")
        env = LMAPFEnv(grid_size=10, num_agents=3)
        print(f"✓ 环境创建成功，状态维度: {env.state_dim}, 动作数量: {env.action_space}")
        
        # 测试创建智能体
        print("\n测试创建智能体...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        agent = MADDPGAgent(
            agent_id=0, 
            state_dim=env.state_dim, 
            action_dim=env.action_space,
            num_agents=env.num_agents,
            device=device
        )
        print("✓ 智能体创建成功")
        
        # 完成测试
        print("\n所有模块测试完成，导入正常！")
    
    except Exception as e:
        print(f"测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_imports() 