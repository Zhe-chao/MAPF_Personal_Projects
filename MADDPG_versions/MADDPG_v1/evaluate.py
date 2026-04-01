import argparse
import numpy as np
import torch
import os
import time
import matplotlib.pyplot as plt
from tqdm import tqdm

from env.mapf_env import LifelongMAPFEnv
from env.env_wrappers import MultiAgentEnvWrapper
from algorithms.maddpg import MADDPG

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser("Evaluate MADDPG for Lifelong MAPF")
    
    # 环境参数
    parser.add_argument("--map_size", type=int, default=20, help="Size of the map")
    parser.add_argument("--num_agents", type=int, default=10, help="Number of agents")
    parser.add_argument("--obstacle_density", type=float, default=0.3, help="Density of obstacles")
    parser.add_argument("--sensor_range", type=int, default=5, help="Sensor range of agents")
    parser.add_argument("--max_episode_steps", type=int, default=500, help="Maximum steps per episode")
    parser.add_argument("--difficulty_level", type=int, default=3, help="Difficulty level (1-5)")
    
    # 模型参数
    parser.add_argument("--model_path", type=str, required=True, help="Path to the saved model dir")
    parser.add_argument("--model_episode", type=str, default="best", help="Episode of the model to load (or 'best')")
    parser.add_argument("--use_attention", action="store_true", default=True, help="Use attention mechanism")
    parser.add_argument("--use_hierarchical", action="store_true", default=True, help="Use hierarchical decision making")
    parser.add_argument("--hidden_dims", type=int, nargs="+", default=[256, 256], help="Hidden dims for networks")
    
    # 评估参数
    parser.add_argument("--episodes", type=int, default=10, help="Number of evaluation episodes")
    parser.add_argument("--render", action="store_true", default=True, help="Render the environment")
    parser.add_argument("--render_delay", type=float, default=0.1, help="Delay between rendered frames (seconds)")
    parser.add_argument("--save_video", action="store_true", default=False, help="Save rendered frames as video")
    parser.add_argument("--video_dir", type=str, default="./videos", help="Directory to save videos")
    parser.add_argument("--use_gpu", action="store_true", default=True, help="Use GPU if available")
    
    return parser.parse_args()

def evaluate(agent, env, episodes, render=False, render_delay=0.1, save_video=False, video_dir=None):
    """
    评估智能体
    
    参数:
        agent: MADDPG智能体
        env: 环境
        episodes: 评估轮数
        render: 是否渲染
        render_delay: 渲染帧之间的延迟(秒)
        save_video: 是否保存视频
        video_dir: 视频保存目录
        
    返回:
        metrics: 评估指标
    """
    total_rewards = []
    completion_rates = []
    collision_rates = []
    path_efficiencies = []
    
    if save_video and video_dir is not None:
        os.makedirs(video_dir, exist_ok=True)
        frames = []
    
    for ep in tqdm(range(episodes), desc="Evaluating"):
        obs, global_state, info = env.reset()
        
        episode_reward = 0
        done = False
        truncated = False
        step = 0
        
        initial_active_agents = env.unwrapped.num_agents
        task_completions = 0
        collisions = 0
        
        while not (done or truncated):
            if render:
                frame = env.render()
                if save_video and frame is not None:
                    frames.append(frame)
                time.sleep(render_delay)
            
            # 选择动作（评估模式）
            actions = agent.choose_action(obs, evaluation=True)
            
            # 执行动作
            next_obs, next_global_state, rewards, dones, truncated, info = env.step(actions)
            
            # 更新状态
            obs = next_obs
            global_state = next_global_state
            
            # 累加奖励
            step_reward = sum(rewards) / len(rewards)
            episode_reward += step_reward
            
            # 累计完成的任务数和碰撞数
            if 'completed_tasks' in info:
                task_completions = info['completed_tasks']
            
            # 检查碰撞
            for i, reward in enumerate(rewards):
                if reward < -0.5:  # 假设碰撞会有较大的负奖励
                    collisions += 1
            
            # 检查是否结束
            done = all(dones)
            step += 1
        
        # 计算指标
        total_rewards.append(episode_reward)
        
        # 计算完成率
        completion_rate = task_completions / initial_active_agents
        completion_rates.append(completion_rate)
        
        # 计算碰撞率
        collision_rate = collisions / (step * initial_active_agents)
        collision_rates.append(collision_rate)
        
        # 计算路径效率（完成任务数除以总步数）
        path_efficiency = task_completions / step if step > 0 else 0
        path_efficiencies.append(path_efficiency)
        
        print(f"Episode {ep+1}: Reward={episode_reward:.2f}, Completion={completion_rate:.2f}, "
              f"Collisions={collision_rate:.4f}, Efficiency={path_efficiency:.4f}")
    
    # 保存视频
    if save_video and frames:
        try:
            import cv2
            import numpy as np
            
            # 创建视频写入器
            height, width, layers = frames[0].shape
            video_path = os.path.join(video_dir, f"eval_{time.strftime('%Y%m%d_%H%M%S')}.mp4")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video = cv2.VideoWriter(video_path, fourcc, 10, (width, height))
            
            # 写入帧
            for frame in frames:
                # 转换RGB为BGR
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                video.write(frame_bgr)
            
            # 释放资源
            video.release()
            print(f"Video saved to {video_path}")
        except ImportError:
            print("Failed to save video. OpenCV not installed.")
    
    # 汇总指标
    metrics = {
        "avg_reward": np.mean(total_rewards),
        "avg_completion_rate": np.mean(completion_rates),
        "avg_collision_rate": np.mean(collision_rates),
        "avg_path_efficiency": np.mean(path_efficiencies),
    }
    
    return metrics

def visualize_metrics(metrics):
    """可视化评估指标"""
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))
    
    # 平均奖励
    axs[0, 0].bar(['Average Reward'], [metrics['avg_reward']], color='blue')
    axs[0, 0].set_title('Average Reward')
    axs[0, 0].set_ylim(bottom=0)
    
    # 平均完成率
    axs[0, 1].bar(['Average Completion Rate'], [metrics['avg_completion_rate']], color='green')
    axs[0, 1].set_title('Average Completion Rate')
    axs[0, 1].set_ylim([0, 1])
    
    # 平均碰撞率
    axs[1, 0].bar(['Average Collision Rate'], [metrics['avg_collision_rate']], color='red')
    axs[1, 0].set_title('Average Collision Rate')
    axs[1, 0].set_ylim([0, 0.1])
    
    # 平均路径效率
    axs[1, 1].bar(['Average Path Efficiency'], [metrics['avg_path_efficiency']], color='purple')
    axs[1, 1].set_title('Average Path Efficiency')
    axs[1, 1].set_ylim(bottom=0)
    
    plt.tight_layout()
    plt.savefig('./evaluation_metrics.png')
    plt.show()

def main():
    # 解析命令行参数
    args = parse_args()
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() and args.use_gpu else "cpu")
    print(f"Using device: {device}")
    
    # 创建环境
    env = LifelongMAPFEnv(
        map_size=args.map_size,
        num_agents=args.num_agents,
        obstacle_density=args.obstacle_density,
        sensor_range=args.sensor_range,
        max_episode_steps=args.max_episode_steps,
        difficulty_level=args.difficulty_level,
        render_mode='rgb_array' if args.render or args.save_video else None
    )
    
    # 包装环境
    env = MultiAgentEnvWrapper(env)
    
    # 获取环境信息
    env_info = env.get_env_info()
    print(f"Environment info: {env_info}")
    
    # 创建MADDPG智能体
    agent = MADDPG(
        env_info=env_info,
        use_attention=args.use_attention,
        use_hierarchical=args.use_hierarchical,
        hidden_dims=args.hidden_dims,
        device=device,
        models_dir=args.model_path
    )
    
    # 加载模型
    agent.load_models(episode=args.model_episode)
    
    # 评估智能体
    print("\n=== Starting evaluation ===")
    metrics = evaluate(
        agent=agent,
        env=env,
        episodes=args.episodes,
        render=args.render,
        render_delay=args.render_delay,
        save_video=args.save_video,
        video_dir=args.video_dir
    )
    
    # 打印评估结果
    print("\n=== Evaluation Results ===")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    
    # 可视化指标
    visualize_metrics(metrics)
    
    # 关闭环境
    env.close()

if __name__ == "__main__":
    main() 