import numpy as np
import matplotlib.pyplot as plt
import time
from datetime import datetime
import os
import json
import pickle
import sys
import logging

class Logger:
    """
    记录训练和评估过程的日志
    
    支持控制台、文件和TensorBoard输出
    """
    
    def __init__(
        self,
        log_dir="./logs",
        exp_name=None,
        use_tensorboard=False,
        use_console=True,
        log_level=logging.INFO
    ):
        """
        初始化日志记录器
        
        参数:
            log_dir: 日志目录
            exp_name: 实验名称，如果为None则使用时间戳
            use_tensorboard: 是否使用TensorBoard记录
            use_console: 是否在控制台输出
            log_level: 日志级别
        """
        self.log_dir = log_dir
        self.exp_name = exp_name or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.use_tensorboard = use_tensorboard
        self.use_console = use_console
        
        # 创建日志目录
        self.exp_dir = os.path.join(log_dir, self.exp_name)
        os.makedirs(self.exp_dir, exist_ok=True)
        
        # 初始化数据存储
        self.data = {
            "rewards": [],
            "episode_lengths": [],
            "actor_loss": [],
            "critic_loss": [],
            "difficulty_history": [],
            "eval_rewards": [],
            "metadata": {
                "start_time": time.time(),
                "exp_name": self.exp_name
            }
        }
        
        # 设置日志记录器
        self.logger = logging.getLogger(self.exp_name)
        self.logger.setLevel(log_level)
        self.logger.handlers = []  # 清除之前的处理器
        
        # 添加控制台处理器
        if use_console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            ))
            self.logger.addHandler(console_handler)
        
        # 添加文件处理器
        file_handler = logging.FileHandler(os.path.join(self.exp_dir, "train.log"))
        file_handler.setFormatter(logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        ))
        self.logger.addHandler(file_handler)
        
        # 初始化TensorBoard
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb_writer = SummaryWriter(log_dir=self.exp_dir)
            except ImportError:
                self.logger.warning("TensorBoard not available, falling back to file logging only")
                self.use_tensorboard = False
    
    def log_episode(self, episode, reward, length, actor_loss=None, critic_loss=None, info=None):
        """
        记录一个训练回合的信息
        
        参数:
            episode: 回合索引
            reward: 回合奖励
            length: 回合长度（步数）
            actor_loss: Actor网络的损失值
            critic_loss: Critic网络的损失值
            info: 额外信息字典
        """
        # 存储数据
        self.data["rewards"].append(reward)
        self.data["episode_lengths"].append(length)
        
        if actor_loss is not None:
            self.data["actor_loss"].append(actor_loss)
        
        if critic_loss is not None:
            self.data["critic_loss"].append(critic_loss)
        
        # 记录日志
        msg = f"Episode {episode}: reward={reward:.2f}, length={length}"
        if actor_loss is not None:
            msg += f", actor_loss={actor_loss:.4f}"
        if critic_loss is not None:
            msg += f", critic_loss={critic_loss:.4f}"
            
        self.logger.info(msg)
        
        # 记录TensorBoard
        if self.use_tensorboard:
            self.tb_writer.add_scalar("train/reward", reward, episode)
            self.tb_writer.add_scalar("train/episode_length", length, episode)
            
            if actor_loss is not None:
                self.tb_writer.add_scalar("train/actor_loss", actor_loss, episode)
            
            if critic_loss is not None:
                self.tb_writer.add_scalar("train/critic_loss", critic_loss, episode)
            
            if info:
                for k, v in info.items():
                    if isinstance(v, (int, float)):
                        self.tb_writer.add_scalar(f"train/{k}", v, episode)
    
    def log_evaluation(self, episode, reward, info=None):
        """
        记录一次评估结果
        
        参数:
            episode: 回合索引
            reward: 评估奖励
            info: 额外信息字典
        """
        # 存储数据
        self.data["eval_rewards"].append((episode, reward))
        
        # 记录日志
        msg = f"Evaluation at episode {episode}: reward={reward:.2f}"
        self.logger.info(msg)
        
        # 记录TensorBoard
        if self.use_tensorboard:
            self.tb_writer.add_scalar("eval/reward", reward, episode)
            
            if info:
                for k, v in info.items():
                    if isinstance(v, (int, float)):
                        self.tb_writer.add_scalar(f"eval/{k}", v, episode)
    
    def log_difficulty_change(self, difficulty):
        """
        记录难度变化（用于课程学习）
        
        参数:
            difficulty: 新的难度级别
        """
        self.data["difficulty_history"].append(difficulty)
        self.logger.info(f"Difficulty level changed to {difficulty:.2f}")
        
        if self.use_tensorboard:
            step = len(self.data["difficulty_history"]) - 1
            self.tb_writer.add_scalar("curriculum/difficulty", difficulty, step)
    
    def save(self, filename=None):
        """
        保存日志数据
        
        参数:
            filename: 文件名，如果为None则使用默认名称
        """
        if filename is None:
            filename = f"training_data_{time.strftime('%Y%m%d_%H%M%S')}"
        
        # 更新元数据
        self.data["metadata"]["end_time"] = time.time()
        self.data["metadata"]["duration"] = self.data["metadata"]["end_time"] - self.data["metadata"]["start_time"]
        
        # 保存为JSON
        json_path = os.path.join(self.exp_dir, f"{filename}.json")
        with open(json_path, 'w') as f:
            json.dump(self.data, f, indent=2)
        
        # 保存为Pickle
        pkl_path = os.path.join(self.exp_dir, f"{filename}.pkl")
        with open(pkl_path, 'wb') as f:
            pickle.dump(self.data, f)
        
        self.logger.info(f"Training data saved to {json_path} and {pkl_path}")
    
    def plot_training_curves(self, smooth_window=50, save=True):
        """
        绘制训练曲线
        
        参数:
            smooth_window: 平滑窗口大小
            save: 是否保存图形
        """
        # 检查是否有足够的数据
        if len(self.data["rewards"]) < 2:
            self.logger.warning("Not enough data to plot training curves")
            return
        
        # 平滑函数
        def smooth(data, window=50):
            if len(data) < window:
                return data
            
            smoothed = np.zeros_like(data, dtype=float)
            for i in range(len(data)):
                start = max(0, i - window // 2)
                end = min(len(data), i + window // 2)
                smoothed[i] = np.mean(data[start:end])
            
            return smoothed
        
        # 绘制奖励曲线
        plt.figure(figsize=(12, 8))
        rewards = np.array(self.data["rewards"])
        episodes = np.arange(1, len(rewards) + 1)
        
        plt.plot(episodes, rewards, alpha=0.3, color='blue', label='Raw')
        
        if smooth_window > 0 and len(rewards) >= smooth_window:
            smooth_rewards = smooth(rewards, smooth_window)
            plt.plot(episodes, smooth_rewards, linewidth=2, color='blue', label=f'Smoothed (window={smooth_window})')
        
        # 绘制评估奖励
        if self.data["eval_rewards"]:
            eval_episodes, eval_rewards = zip(*self.data["eval_rewards"])
            plt.scatter(eval_episodes, eval_rewards, color='red', marker='o', label='Evaluation')
        
        plt.xlabel('Episodes')
        plt.ylabel('Reward')
        plt.title('Training Rewards')
        plt.legend()
        plt.grid(True)
        
        if save:
            plt.savefig(os.path.join(self.exp_dir, "rewards.png"), dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def close(self):
        """关闭日志记录器"""
        if self.use_tensorboard:
            self.tb_writer.close()
        
        # 关闭文件处理器
        for handler in self.logger.handlers:
            if isinstance(handler, logging.FileHandler):
                handler.close()
                self.logger.removeHandler(handler)
        
        # 保存数据
        self.save("final_training_data")
        
        self.logger.info("Logger closed") 