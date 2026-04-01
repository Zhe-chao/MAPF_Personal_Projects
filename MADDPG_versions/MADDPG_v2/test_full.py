#!/usr/bin/env python
# 完整的功能测试脚本

import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# 将项目根目录添加到系统路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.env import LMAPFEnv
from src.models import Actor, Critic, AttentionCritic
from src.utils import ReplayBuffer, PrioritizedReplayBuffer
from src.configs import ENV_CONFIG, AGENT_CONFIG, TRAIN_CONFIG, DIR_CONFIG
from src.maddpg import MADDPG, MADDPGAgent


def test_environment():
    """测试环境功能"""
    print("\n========== 测试环境 ==========")
    
    # 创建环境
    env = LMAPFEnv(grid_size=8, num_agents=4, max_steps=50, obstacle_density=0.2)
    print(f"创建环境: grid_size={env.grid_size}, num_agents={env.num_agents}")
    print(f"状态维度: {env.state_dim}, 动作空间: {env.action_space}")
    
    # 测试重置环境
    states = env.reset()
    print(f"重置环境, 状态数量: {len(states)}, 状态维度: {states[0].shape}")
    
    # 测试执行一步
    actions = [np.random.randint(0, env.action_space) for _ in range(env.num_agents)]
    next_states, rewards, dones, info = env.step(actions)
    print(f"执行一步, 奖励: {rewards}, 完成状态: {dones}")
    print(f"信息: 步数={info['steps']}, 成功率={info['success_rate']}")
    
    # 测试渲染
    try:
        plt.figure()
        env.render()
        plt.close()
        print("渲染测试成功")
    except Exception as e:
        print(f"渲染测试失败: {e}")
    
    # 测试保存渲染
    try:
        if not os.path.exists('results/test'):
            os.makedirs('results/test')
        env.save_render('results/test/test_render.png')
        print("保存渲染测试成功")
    except Exception as e:
        print(f"保存渲染测试失败: {e}")
    
    return env


def test_networks(state_dim, action_dim, num_agents):
    """测试神经网络模型"""
    print("\n========== 测试神经网络 ==========")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 4
    
    # 创建Actor网络
    actor = Actor(state_dim, action_dim).to(device)
    print(f"Actor网络创建成功, 参数数量: {sum(p.numel() for p in actor.parameters())}")
    
    # 测试Actor前向传播
    state = torch.randn(batch_size, state_dim).to(device)
    action_probs = actor(state)
    print(f"Actor前向传播, 输入形状: {state.shape}, 输出形状: {action_probs.shape}")
    
    # 创建Critic网络
    critic = Critic(state_dim, action_dim, num_agents).to(device)
    print(f"Critic网络创建成功, 参数数量: {sum(p.numel() for p in critic.parameters())}")
    
    # 测试Critic前向传播
    states = torch.randn(batch_size, state_dim * num_agents).to(device)
    actions = torch.randn(batch_size, action_dim * num_agents).to(device)
    q_value = critic(states, actions)
    print(f"Critic前向传播, 状态输入形状: {states.shape}, 动作输入形状: {actions.shape}, 输出形状: {q_value.shape}")
    
    # 创建注意力Critic网络
    attention_critic = AttentionCritic(state_dim, action_dim, num_agents).to(device)
    print(f"AttentionCritic网络创建成功, 参数数量: {sum(p.numel() for p in attention_critic.parameters())}")
    
    # 测试注意力Critic前向传播
    q_value_att = attention_critic(states, actions)
    print(f"AttentionCritic前向传播, 状态输入形状: {states.shape}, 动作输入形状: {actions.shape}, 输出形状: {q_value_att.shape}")
    
    return actor, critic, attention_critic


def test_replay_buffer(state_dim, action_dim):
    """测试经验回放缓冲区"""
    print("\n========== 测试经验回放缓冲区 ==========")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    capacity = 1000
    batch_size = 64
    
    # 创建标准回放缓冲区
    buffer = ReplayBuffer(capacity, batch_size, device)
    print(f"标准回放缓冲区创建成功, 容量: {buffer.capacity}, 批量大小: {buffer.batch_size}")
    
    # 添加经验
    for i in range(200):
        state = np.random.randn(state_dim)
        action = np.random.randint(0, action_dim)
        reward = np.random.randn()
        next_state = np.random.randn(state_dim)
        done = np.random.randint(0, 2)
        buffer.add(state, action, reward, next_state, done)
    
    print(f"添加经验成功, 当前缓冲区大小: {len(buffer)}")
    
    # 采样经验
    states, actions, rewards, next_states, dones = buffer.sample()
    print(f"采样经验成功, 批次大小: {states.shape[0]}")
    print(f"状态形状: {states.shape}, 动作形状: {actions.shape}, 奖励形状: {rewards.shape}")
    
    # 创建优先级回放缓冲区
    pri_buffer = PrioritizedReplayBuffer(capacity, batch_size, device)
    print(f"优先级回放缓冲区创建成功, 容量: {pri_buffer.capacity}, 批量大小: {pri_buffer.batch_size}")
    
    # 添加经验
    for i in range(200):
        state = np.random.randn(state_dim)
        action = np.random.randint(0, action_dim)
        reward = np.random.randn()
        next_state = np.random.randn(state_dim)
        done = np.random.randint(0, 2)
        pri_buffer.add(state, action, reward, next_state, done)
    
    print(f"添加经验成功, 当前缓冲区大小: {len(pri_buffer)}")
    
    # 采样经验
    states, actions, rewards, next_states, dones, indices, weights = pri_buffer.sample()
    print(f"采样经验成功, 批次大小: {states.shape[0]}")
    print(f"权重形状: {weights.shape}")
    
    # 更新优先级
    td_errors = np.random.randn(len(indices))
    pri_buffer.update_priorities(indices, td_errors)
    print("更新优先级成功")
    
    return buffer, pri_buffer


def test_agent(env):
    """测试MADDPG智能体"""
    print("\n========== 测试MADDPG智能体 ==========")
    
    state_dim = env.state_dim
    action_dim = env.action_space
    num_agents = env.num_agents
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 创建智能体
    agent = MADDPGAgent(
        agent_id=0,
        state_dim=state_dim,
        action_dim=action_dim,
        num_agents=num_agents,
        device=device
    )
    print(f"创建智能体成功, state_dim={state_dim}, action_dim={action_dim}")
    
    # 测试动作选择
    state = np.random.randn(state_dim)
    action = agent.select_action(state)
    print(f"动作选择测试成功, 选择的动作: {action}")
    
    # 创建多个智能体
    agents = [
        MADDPGAgent(
            agent_id=i,
            state_dim=state_dim,
            action_dim=action_dim,
            num_agents=num_agents,
            device=device
        )
        for i in range(num_agents)
    ]
    print(f"创建{num_agents}个智能体成功")
    
    # 测试学习功能 - 修复维度问题
    try:
        batch_size = 4
        states = torch.randn(batch_size, state_dim).to(device)
        actions = torch.randint(0, action_dim, (batch_size,)).to(device)
        rewards = torch.randn(batch_size, 1).to(device)
        next_states = torch.randn(batch_size, state_dim).to(device)
        dones = torch.zeros(batch_size, 1).to(device)
        
        # 为每个智能体准备状态和动作
        all_states = torch.cat([states for _ in range(num_agents)], dim=1)
        
        # 为每个智能体准备动作（修复）
        action_one_hot = torch.zeros(batch_size, action_dim).to(device)
        batch_indices = torch.arange(batch_size).to(device)
        action_one_hot[batch_indices, actions] = 1.0
        all_actions = torch.cat([action_one_hot for _ in range(num_agents)], dim=1)
        
        all_next_states = torch.cat([next_states for _ in range(num_agents)], dim=1)
        
        print(f"学习数据准备: all_states形状: {all_states.shape}, all_actions形状: {all_actions.shape}")
        
        # 测试学习功能
        loss = agent.learn(
            experiences=(states, actions, rewards, next_states, dones),
            all_states=all_states,
            all_actions=all_actions,
            all_next_states=all_next_states,
            all_agents=agents
        )
        print(f"智能体学习测试成功, loss: {loss}")
    except Exception as e:
        print(f"智能体学习测试失败: {e}")
        import traceback
        traceback.print_exc()
    
    return agents


def test_maddpg(env):
    """测试MADDPG算法"""
    print("\n========== 测试MADDPG算法 ==========")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 创建临时目录
    log_dir = 'logs/test'
    model_dir = 'models/test'
    results_dir = 'results/test'
    
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    
    # 创建MADDPG
    maddpg = MADDPG(
        env=env,
        num_agents=env.num_agents,
        state_dim=env.state_dim,
        action_dim=env.action_space,
        batch_size=64,
        buffer_size=1000,
        device=device,
        log_dir=log_dir,
        model_dir=model_dir,
        results_dir=results_dir
    )
    print(f"创建MADDPG成功, 智能体数量: {len(maddpg.agents)}")
    
    # 测试评估功能
    try:
        print("开始评估测试...")
        results = maddpg.evaluate(num_episodes=1, render=False)
        print(f"评估测试成功, 结果: {results}")
    except Exception as e:
        print(f"评估测试失败: {e}")
        import traceback
        traceback.print_exc()
    
    # 测试简单训练
    try:
        print("开始简单训练测试...")
        maddpg.train(num_episodes=2, max_steps_per_episode=10, curriculum_learning=False)
        print("简单训练测试成功")
    except Exception as e:
        print(f"简单训练测试失败: {e}")
        import traceback
        traceback.print_exc()
    
    # 测试保存和加载模型
    try:
        print("测试保存模型...")
        maddpg.save_models(suffix="test")
        print("保存模型测试成功")
        
        print("测试加载模型...")
        maddpg.load_models(suffix="test")
        print("加载模型测试成功")
    except Exception as e:
        print(f"保存/加载模型测试失败: {e}")
        import traceback
        traceback.print_exc()
    
    # 测试结果绘制
    try:
        print("测试结果绘制...")
        maddpg.plot_results()
        print("结果绘制测试成功")
    except Exception as e:
        print(f"结果绘制测试失败: {e}")
        import traceback
        traceback.print_exc()
    
    return maddpg


def main():
    """主测试函数"""
    print("==================================================")
    print("             MADDPG完整功能测试                    ")
    print("==================================================")
    
    # 测试环境
    env = test_environment()
    
    # 测试神经网络
    actor, critic, attention_critic = test_networks(env.state_dim, env.action_space, env.num_agents)
    
    # 测试回放缓冲区
    buffer, pri_buffer = test_replay_buffer(env.state_dim, env.action_space)
    
    # 测试智能体
    agents = test_agent(env)
    
    # 测试MADDPG算法
    maddpg = test_maddpg(env)
    
    print("\n==================================================")
    print("              所有测试完成!                         ")
    print("==================================================")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"测试失败: {e}")
        import traceback
        traceback.print_exc() 