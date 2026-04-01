import argparse
import numpy as np
import matplotlib.pyplot as plt
import os
import json
import pickle
from glob import glob
import pandas as pd
import seaborn as sns

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser("Visualize MADDPG training results")
    
    parser.add_argument("--log_dir", type=str, required=True, help="Directory containing training logs")
    parser.add_argument("--smooth", type=int, default=50, help="Window size for smoothing rewards")
    parser.add_argument("--compare", action="store_true", default=False, help="Compare multiple runs")
    parser.add_argument("--save_dir", type=str, default="./plots", help="Directory to save plots")
    parser.add_argument("--format", type=str, default="png", choices=["png", "pdf", "svg"], help="Plot format")
    
    return parser.parse_args()

def load_training_data(log_path):
    """
    加载训练数据
    
    参数:
        log_path: 日志文件路径
        
    返回:
        data: 训练数据字典
    """
    # 检查文件扩展名
    ext = os.path.splitext(log_path)[1]
    
    if ext == '.json':
        with open(log_path, 'r') as f:
            data = json.load(f)
    elif ext == '.pkl':
        with open(log_path, 'rb') as f:
            data = pickle.load(f)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")
    
    return data

def smooth_data(data, window=50):
    """
    使用滑动窗口平滑数据
    
    参数:
        data: 需要平滑的数据
        window: 窗口大小
        
    返回:
        smoothed_data: 平滑后的数据
    """
    if len(data) < window:
        return data
        
    smoothed_data = np.zeros_like(data, dtype=float)
    
    for i in range(len(data)):
        start = max(0, i - window // 2)
        end = min(len(data), i + window // 2)
        smoothed_data[i] = np.mean(data[start:end])
    
    return smoothed_data

def visualize_single_run(data, args):
    """
    可视化单次训练运行的结果
    
    参数:
        data: 训练数据
        args: 命令行参数
    """
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 提取数据
    rewards = np.array(data.get('rewards', []))
    actor_losses = np.array(data.get('actor_loss', []))
    critic_losses = np.array(data.get('critic_loss', []))
    difficulty_history = np.array(data.get('difficulty_history', []))
    
    # 平滑数据
    if args.smooth > 0:
        rewards_smooth = smooth_data(rewards, args.smooth)
        actor_losses_smooth = smooth_data(actor_losses, args.smooth)
        critic_losses_smooth = smooth_data(critic_losses, args.smooth)
    
    # 设置绘图样式
    plt.style.use('seaborn-v0_8-darkgrid')
    
    # 创建图形
    fig, axes = plt.subplots(3, 1, figsize=(12, 18), sharex=True)
    
    # 绘制奖励
    ax = axes[0]
    episodes = np.arange(1, len(rewards) + 1)
    ax.plot(episodes, rewards, alpha=0.3, color='blue', label='Raw')
    if args.smooth > 0:
        ax.plot(episodes, rewards_smooth, linewidth=2, color='blue', label=f'Smoothed (window={args.smooth})')
    ax.set_ylabel('Episode Reward')
    ax.set_title('Training Rewards')
    ax.legend()
    
    # 绘制Actor和Critic损失
    ax = axes[1]
    if len(actor_losses) > 0:
        episodes = np.arange(1, len(actor_losses) + 1)
        ax.plot(episodes, actor_losses, alpha=0.3, color='red', label='Actor Loss (Raw)')
        if args.smooth > 0:
            ax.plot(episodes, actor_losses_smooth, linewidth=2, color='red', label=f'Actor Loss (Smoothed)')
    
    if len(critic_losses) > 0:
        episodes = np.arange(1, len(critic_losses) + 1)
        ax.plot(episodes, critic_losses, alpha=0.3, color='green', label='Critic Loss (Raw)')
        if args.smooth > 0:
            ax.plot(episodes, critic_losses_smooth, linewidth=2, color='green', label=f'Critic Loss (Smoothed)')
    
    ax.set_ylabel('Loss')
    ax.set_title('Network Losses')
    ax.legend()
    
    # 绘制课程学习难度变化（如果有）
    ax = axes[2]
    if len(difficulty_history) > 0:
        ax.step(
            np.arange(len(difficulty_history)), 
            difficulty_history, 
            linewidth=2, 
            color='purple', 
            where='post',
            label='Difficulty Level'
        )
        ax.set_ylabel('Difficulty Level')
        ax.set_title('Curriculum Learning Progress')
        ax.legend()
    else:
        ax.set_visible(False)
    
    # 设置x轴标签
    ax = axes[-1]
    ax.set_xlabel('Episodes')
    
    # 保存图形
    plt.tight_layout()
    plt.savefig(os.path.join(args.save_dir, f'training_metrics.{args.format}'), dpi=300, bbox_inches='tight')
    plt.show()

def visualize_multiple_runs(log_files, args):
    """
    比较多个训练运行的结果
    
    参数:
        log_files: 日志文件路径列表
        args: 命令行参数
    """
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 加载所有数据
    all_data = []
    for log_file in log_files:
        try:
            data = load_training_data(log_file)
            run_name = os.path.basename(os.path.dirname(log_file))
            data['run_name'] = run_name
            all_data.append(data)
        except Exception as e:
            print(f"Error loading {log_file}: {e}")
    
    if not all_data:
        print("No valid log files found.")
        return
    
    # 准备数据框
    rewards_data = []
    for data in all_data:
        run_name = data['run_name']
        rewards = data.get('rewards', [])
        for i, reward in enumerate(rewards):
            rewards_data.append({
                'Run': run_name,
                'Episode': i + 1,
                'Reward': reward
            })
    
    rewards_df = pd.DataFrame(rewards_data)
    
    # 设置绘图样式
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("husl")
    
    # 绘制奖励比较
    plt.figure(figsize=(12, 8))
    
    for run_name, group_df in rewards_df.groupby('Run'):
        episodes = group_df['Episode'].values
        rewards = group_df['Reward'].values
        
        if args.smooth > 0:
            rewards = smooth_data(rewards, args.smooth)
            
        plt.plot(episodes, rewards, linewidth=2, label=run_name)
    
    plt.xlabel('Episodes')
    plt.ylabel('Episode Reward')
    plt.title('Training Rewards Comparison')
    plt.legend()
    plt.grid(True)
    
    # 保存图形
    plt.tight_layout()
    plt.savefig(os.path.join(args.save_dir, f'rewards_comparison.{args.format}'), dpi=300, bbox_inches='tight')
    plt.show()
    
    # 如果有课程学习数据，绘制难度比较
    difficulty_data = []
    for data in all_data:
        if 'difficulty_history' in data and data['difficulty_history']:
            run_name = data['run_name']
            difficulty_history = data['difficulty_history']
            
            for i, difficulty in enumerate(difficulty_history):
                difficulty_data.append({
                    'Run': run_name,
                    'Level': i + 1,
                    'Difficulty': difficulty
                })
    
    if difficulty_data:
        difficulty_df = pd.DataFrame(difficulty_data)
        
        plt.figure(figsize=(12, 6))
        
        for run_name, group_df in difficulty_df.groupby('Run'):
            levels = group_df['Level'].values
            difficulties = group_df['Difficulty'].values
            
            plt.step(levels, difficulties, linewidth=2, where='post', label=run_name)
        
        plt.xlabel('Curriculum Level')
        plt.ylabel('Difficulty')
        plt.title('Curriculum Learning Progress Comparison')
        plt.legend()
        plt.grid(True)
        
        # 保存图形
        plt.tight_layout()
        plt.savefig(os.path.join(args.save_dir, f'curriculum_comparison.{args.format}'), dpi=300, bbox_inches='tight')
        plt.show()

def main():
    args = parse_args()
    
    # 检查日志目录是否存在
    if not os.path.exists(args.log_dir):
        print(f"Error: Log directory '{args.log_dir}' does not exist.")
        return
    
    # 查找日志文件
    log_files = []
    for ext in ['.json', '.pkl']:
        log_files.extend(glob(os.path.join(args.log_dir, f"*{ext}")))
        log_files.extend(glob(os.path.join(args.log_dir, f"*/*{ext}")))
    
    if not log_files:
        print(f"Error: No log files found in '{args.log_dir}'.")
        return
    
    print(f"Found {len(log_files)} log files.")
    
    if args.compare:
        # 比较多个运行
        visualize_multiple_runs(log_files, args)
    else:
        # 使用第一个日志文件
        log_file = log_files[0]
        print(f"Using log file: {log_file}")
        
        try:
            data = load_training_data(log_file)
            visualize_single_run(data, args)
        except Exception as e:
            print(f"Error processing log file: {e}")

if __name__ == "__main__":
    main() 