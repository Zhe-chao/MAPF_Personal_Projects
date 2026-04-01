from environment import MultiAgentPathFindingEnv
from dqn_agent import MultiAgentDQN
import numpy as np
import matplotlib.pyplot as plt
import os

def train(map_name="empty-32-32", num_agents=4):
    # 创建环境和智能体
    env = MultiAgentPathFindingEnv(map_name=map_name, num_agents=num_agents)
    state_size = 4 * num_agents  # 每个智能体4个值：当前位置(x,y)和目标位置(x,y)
    action_size = 5  # 上下左右停留五个动作
    agent = MultiAgentDQN(num_agents, state_size, action_size)
    
    # 训练参数
    episodes = 1000
    max_steps = 200
    update_target_every = 100  # 每100个episode更新一次目标网络
    
    # 记录训练过程
    rewards_history = []
    success_history = []
    
    # 创建保存目录
    save_dir = "models"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # 开始训练
    for episode in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        episode_steps = 0
        
        print(f"\n开始第 {episode + 1} 轮训练")
        print(f"初始状态: {state}")
        
        for step in range(max_steps):
            episode_steps += 1
            print(f"\n第 {step + 1} 步:")
            
            # 选择动作
            actions = agent.act(state)
            print(f"选择的动作: {actions}")
            
            # 执行动作
            next_state, rewards, done, info = env.step(actions)
            
            # 存储经验
            agent.remember(state, actions, rewards, next_state, done)
            
            # 训练智能体
            agent.replay()
            
            total_reward += np.mean(rewards)
            state = next_state
            
            if done:
                print(f"回合结束，总步数: {episode_steps}")
                break
                
        # 更新目标网络
        if episode % update_target_every == 0:
            agent.update_target_models()
            print(f"更新目标网络，当前epsilon: {agent.epsilon:.2f}")
            
        # 记录训练数据
        rewards_history.append(total_reward)
        success_history.append(1 if total_reward > 0 else 0)
        
        # 打印训练进度
        if (episode + 1) % 10 == 0:
            success_rate = np.mean(success_history[-100:])
            avg_reward = np.mean(rewards_history[-100:])
            print(f"\n训练进度报告:")
            print(f"Episode: {episode + 1}")
            print(f"平均奖励: {avg_reward:.2f}")
            print(f"成功率: {success_rate:.2%}")
            print(f"探索率: {agent.epsilon:.2f}")
            print(f"经验池大小: {len(agent.memory)}")
            
    # 保存模型
    model_path = os.path.join(save_dir, f"multi_agent_{map_name}")
    agent.save(model_path)
    
    # 绘制训练结果
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(rewards_history)
    plt.title("Episode Rewards")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    
    plt.subplot(1, 2, 2)
    plt.plot(np.convolve(success_history, np.ones(100)/100, mode='valid'))
    plt.title("Success Rate (100-episode moving average)")
    plt.xlabel("Episode")
    plt.ylabel("Success Rate")
    
    plt.tight_layout()
    plt.savefig(f"training_results_{map_name}.png")
    plt.close()

def evaluate(map_name="empty-32-32", num_agents=4, num_episodes=100):
    # 创建环境和智能体
    env = MultiAgentPathFindingEnv(map_name=map_name, num_agents=num_agents)
    state_size = 4 * num_agents
    action_size = 5
    agent = MultiAgentDQN(num_agents, state_size, action_size)
    
    # 加载训练好的模型
    model_path = os.path.join("models", f"multi_agent_{map_name}")
    agent.load(model_path)
    agent.epsilon = 0  # 关闭探索
    
    success_count = 0
    total_steps = []
    
    for episode in range(num_episodes):
        
        state, _ = env.reset()
        steps = 0
        
        while steps < 200:  # 添加最大步数限制
            actions = agent.act(state)
            next_state, rewards, done, info = env.step(actions)
            steps += 1
            
            # # 添加调试信息
            # print(f"Episode: {episode}, Step: {steps}, Actions: {actions}, Rewards: {rewards}, Done: {done}")
            
            if done:
                if np.mean(rewards) > 0:  # 所有智能体都到达目标
                    success_count += 1
                    total_steps.append(steps)
                break
                
            state = next_state
    
    success_rate = success_count / num_episodes
    avg_steps = np.mean(total_steps) if total_steps else 0
    
    print(f"\nEvaluation Results for {map_name}:")
    print(f"Success Rate: {success_rate:.2%}")
    print(f"Average Steps to Goal: {avg_steps:.2f}")

if __name__ == "__main__":
    # 定义要训练的地图
    maps = ["empty-32-32", "room-32-32-4", "maze-32-32-2"]
    num_agents = 4
    
    for map_name in maps:
        print(f"\n开始训练地图: {map_name}")
        train(map_name, num_agents)
        print(f"\n评估地图: {map_name}")
        evaluate(map_name, num_agents)
    
    print("\n所有地图训练完成！按回车键退出...")
    input()  # 等待用户按回车键 