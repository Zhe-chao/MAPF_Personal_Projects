import argparse
import numpy as np
import tensorflow as tf
import time
import os
import pickle
import matplotlib.pyplot as plt

import maddpg.common.tf_util as U
from maddpg.trainer.maddpg import MADDPGAgentTrainer, MultiAgentDDPGAgentTrainer

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser("使用MADDPG_v3进行多智能体强化学习训练")
    
    # 环境设置
    parser.add_argument("--scenario", type=str, default="simple", help="场景名称")
    parser.add_argument("--max-episode-len", type=int, default=25, help="每个episode的最大步数")
    parser.add_argument("--num-episodes", type=int, default=60000, help="总训练episode数量")
    parser.add_argument("--num-adversaries", type=int, default=0, help="对抗智能体数量")
    parser.add_argument("--good-policy", type=str, default="maddpg", help="友方智能体策略")
    parser.add_argument("--adv-policy", type=str, default="maddpg", help="敌方智能体策略")
    
    # 核心训练参数
    parser.add_argument("--lr", type=float, default=1e-2, help="学习率")
    parser.add_argument("--gamma", type=float, default=0.95, help="折扣因子")
    parser.add_argument("--batch-size", type=int, default=1024, help="优化批次大小")
    parser.add_argument("--num-units", type=int, default=64, help="网络隐层单元数")
    parser.add_argument("--buffer-size", type=int, default=1e6, help="回放缓冲区大小")
    
    # MADDPG_v3特有增强功能
    parser.add_argument("--use-gnn", action="store_true", default=True, 
                        help="是否使用GNN作为Critic网络")
    parser.add_argument("--use-per", action="store_true", default=True,
                       help="是否使用优先经验回放")
    parser.add_argument("--per-alpha", type=float, default=0.6, 
                       help="优先级采样指数")
    parser.add_argument("--per-beta", type=float, default=0.4,
                       help="重要性采样初始值")
    parser.add_argument("--threshold-distance", type=float, default=None,
                       help="GNN邻接矩阵的距离阈值，不指定则为全连接")
    
    # 检查点设置
    parser.add_argument("--exp-name", type=str, default=None, 
                        help="实验名称，用于保存文件")
    parser.add_argument("--save-dir", type=str, default="./saved_policy/", 
                        help="策略保存目录")
    parser.add_argument("--save-rate", type=int, default=1000, 
                        help="策略保存频率(episodes)")
    parser.add_argument("--load-dir", type=str, default="", 
                        help="加载策略的目录")
    
    # 评估设置
    parser.add_argument("--restore", action="store_true", default=False, 
                        help="是否恢复之前的训练")
    parser.add_argument("--display", action="store_true", default=False, 
                        help="是否显示训练过程")
    parser.add_argument("--benchmark", action="store_true", default=False, 
                        help="是否进行基准测试")
    parser.add_argument("--benchmark-iters", type=int, default=100000, 
                        help="基准测试迭代次数")
    parser.add_argument("--benchmark-dir", type=str, default="./benchmark_files/", 
                        help="基准测试数据保存目录")
    parser.add_argument("--plots-dir", type=str, default="./learning_curves/", 
                        help="学习曲线保存目录")
    
    return parser.parse_args()

# 替换tensorflow.contrib.layers的fully_connected函数
def fully_connected(inputs, num_outputs, activation_fn=None, scope=None):
    """实现fully_connected层，替代tensorflow.contrib.layers"""
    with tf.variable_scope(scope, default_name="fully_connected"):
        input_shape = inputs.get_shape()
        input_dim = int(input_shape[-1])
        
        # 创建权重和偏置
        w = tf.get_variable("weights", [input_dim, num_outputs], 
                            initializer=tf.initializers.glorot_uniform())
        b = tf.get_variable("biases", [num_outputs], 
                            initializer=tf.zeros_initializer())
        
        # 计算全连接层输出
        outputs = tf.matmul(inputs, w) + b
        
        # 应用激活函数（如果提供）
        if activation_fn is not None:
            outputs = activation_fn(outputs)
            
        return outputs

def mlp_model(input, num_outputs, scope, reuse=False, num_units=64, rnn_cell=None):
    """
    创建多层感知机网络模型
    用于Actor网络
    """
    with tf.variable_scope(scope, reuse=reuse):
        out = input
        # 使用我们自定义的fully_connected函数替代tensorflow.contrib.layers
        out = fully_connected(out, num_outputs=num_units, activation_fn=tf.nn.relu)
        out = fully_connected(out, num_outputs=num_units, activation_fn=tf.nn.relu)
        out = fully_connected(out, num_outputs=num_outputs, activation_fn=None)
        return out

def make_env(scenario_name, arglist, benchmark=False):
    """
    创建多智能体环境
    
    参数:
        scenario_name: 场景名称
        arglist: 参数列表
        benchmark: 是否进行基准测试
        
    返回:
        env: 多智能体环境
    """
    from multiagent.environment import MultiAgentEnv
    import multiagent.scenarios as scenarios

    # 加载场景
    scenario = scenarios.load(scenario_name + ".py").Scenario()
    # 创建世界
    world = scenario.make_world()
    # 创建多智能体环境
    if benchmark:
        env = MultiAgentEnv(world, scenario.reset_world, scenario.reward, scenario.observation, scenario.benchmark_data)
    else:
        env = MultiAgentEnv(world, scenario.reset_world, scenario.reward, scenario.observation)
    return env

def get_trainers(env, num_adversaries, obs_shape_n, arglist):
    """
    创建智能体训练器
    
    参数:
        env: 多智能体环境
        num_adversaries: 对抗智能体数量
        obs_shape_n: 观察空间形状列表
        arglist: 参数列表
        
    返回:
        trainers: 训练器列表
    """
    trainers = []
    model = mlp_model
    # 创建对抗智能体的训练器
    for i in range(num_adversaries):
        if arglist.adv_policy == 'maddpg':
            # 使用MADDPG算法
            trainer = MADDPGAgentTrainer
        else:
            # 使用DDPG算法
            trainer = MultiAgentDDPGAgentTrainer
        trainers.append(trainer(
            f"agent_{i}", model, obs_shape_n, env.action_space, i, arglist,
            local_q_func=(arglist.adv_policy=='ddpg')))
    
    # 创建友方智能体的训练器
    for i in range(num_adversaries, env.n):
        if arglist.good_policy == 'maddpg':
            # 使用MADDPG算法
            trainer = MADDPGAgentTrainer
        else:
            # 使用DDPG算法
            trainer = MultiAgentDDPGAgentTrainer
        trainers.append(trainer(
            f"agent_{i}", model, obs_shape_n, env.action_space, i, arglist,
            local_q_func=(arglist.good_policy=='ddpg')))
            
    return trainers

def train(arglist):
    """
    执行训练过程
    
    参数:
        arglist: 参数列表
    """
    with U.single_threaded_session():
        # 创建环境
        env = make_env(arglist.scenario, arglist, arglist.benchmark)
        
        # 创建目录
        if not os.path.exists(arglist.save_dir):
            os.makedirs(arglist.save_dir)
        if not os.path.exists(arglist.plots_dir):
            os.makedirs(arglist.plots_dir)
            
        # 创建智能体训练器
        obs_shape_n = [env.observation_space[i].shape for i in range(env.n)]
        num_adversaries = min(env.n, arglist.num_adversaries)
        trainers = get_trainers(env, num_adversaries, obs_shape_n, arglist)
        print(f'使用 {"GNN" if arglist.use_gnn else "MLP"} Critic和 {"PER" if arglist.use_per else "普通回放缓冲区"}')
        print(f'友方策略: {arglist.good_policy}, 敌方策略: {arglist.adv_policy}')

        # 初始化TensorFlow
        U.initialize()

        # 加载已训练的模型
        if arglist.load_dir == "":
            arglist.load_dir = arglist.save_dir
        if arglist.display or arglist.restore or arglist.benchmark:
            print('加载已训练的模型...')
            U.load_state(arglist.load_dir)

        # 初始化统计数据
        episode_rewards = [0.0]  # 所有智能体的奖励总和
        agent_rewards = [[0.0] for _ in range(env.n)]  # 每个智能体的奖励
        final_ep_rewards = []  # 训练曲线数据
        final_ep_ag_rewards = []  # 每个智能体的训练曲线数据
        agent_info = [[[]]]  # 基准测试信息
        
        # 保存模型的Saver
        saver = tf.train.Saver()
        
        # 初始化环境
        obs_n = env.reset()
        episode_step = 0
        train_step = 0
        t_start = time.time()
        
        # 开始迭代训练
        print('开始训练...')
        while True:
            # 获取动作
            action_n = [agent.action(obs) for agent, obs in zip(trainers, obs_n)]
            # 环境交互
            new_obs_n, rew_n, done_n, info_n = env.step(action_n)
            episode_step += 1
            done = all(done_n)
            terminal = (episode_step >= arglist.max_episode_len)
            
            # 收集经验
            for i, agent in enumerate(trainers):
                agent.experience(obs_n[i], action_n[i], rew_n[i], new_obs_n[i], done_n[i], terminal)
            
            # 更新观察
            obs_n = new_obs_n

            # 更新奖励统计
            for i, rew in enumerate(rew_n):
                episode_rewards[-1] += rew
                agent_rewards[i][-1] += rew

            # 如果episode结束
            if done or terminal:
                obs_n = env.reset()
                episode_step = 0
                episode_rewards.append(0)
                for a in agent_rewards:
                    a.append(0)
                agent_info.append([[]])

            # 更新全局计数器
            train_step += 1

            # 基准测试
            if arglist.benchmark:
                for i, info in enumerate(info_n):
                    agent_info[-1][i].append(info_n['n'])
                if train_step > arglist.benchmark_iters and (done or terminal):
                    file_name = arglist.benchmark_dir + arglist.exp_name + '.pkl'
                    print('完成基准测试，正在保存...')
                    with open(file_name, 'wb') as fp:
                        pickle.dump(agent_info[:-1], fp)
                    break
                continue

            # 如果是展示模式
            if arglist.display:
                time.sleep(0.1)
                env.render()
                continue

            # 每个智能体进行经验回放训练
            loss = None
            for agent in trainers:
                agent.preupdate()
            for agent in trainers:
                loss = agent.update(trainers, train_step)

            # 保存模型，并记录和绘制结果
            if terminal and (len(episode_rewards) % arglist.save_rate == 0):
                # 保存模型
                save_path = os.path.join(arglist.save_dir, 'model.ckpt')
                print(f"正在保存模型到 {save_path}")
                saver.save(U.get_session(), save_path)
                U.save_state(save_path)
                
                # 加入新的统计数据
                mean_ep_reward = np.mean(episode_rewards[-arglist.save_rate:])
                final_ep_rewards.append(mean_ep_reward)
                for rew in agent_rewards:
                    final_ep_ag_rewards.append(np.mean(rew[-arglist.save_rate:]))

                # 保存数据
                if arglist.exp_name is not None:
                    file_name = arglist.exp_name
                else:
                    file_name = arglist.scenario + "_" + time.strftime("%Y%m%d_%H%M%S")
                rew_file_name = arglist.plots_dir + file_name + '_rewards.pkl'
                with open(rew_file_name, 'wb') as fp:
                    pickle.dump(final_ep_rewards, fp)
                agrew_file_name = arglist.plots_dir + file_name + '_agrewards.pkl'
                with open(agrew_file_name, 'wb') as fp:
                    pickle.dump(final_ep_ag_rewards, fp)
                
                # 绘制曲线
                plt.figure()
                plt.plot(range(len(final_ep_rewards)), final_ep_rewards)
                plt.xlabel('Episode')
                plt.ylabel('Mean Episode Reward')
                plt.title(f'平均奖励曲线（Scenario: {arglist.scenario}）')
                plt.savefig(arglist.plots_dir + file_name + '_rewards.png')
                plt.close()
                
                # 打印训练信息
                print(f"步数: {train_step}, Episode: {len(episode_rewards)}")
                print(f"平均奖励: {mean_ep_reward}")
                print(f"时间: {time.time() - t_start}")
                t_start = time.time()
                
                # 检查是否达到终止条件
                if len(episode_rewards) > arglist.num_episodes:
                    print('完成训练.')
                    break

if __name__ == '__main__':
    arglist = parse_args()
    train(arglist) 