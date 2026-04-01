import numpy as np
import tensorflow as tf
import maddpg.common.tf_util as U
from maddpg.common.distributions import make_pdtype
from maddpg import AgentTrainer
from maddpg.trainer.replay_buffer import MultiAgentReplayBuffer, ReplayBuffer
from maddpg.common.gnn import create_adjacency_matrix, gnn_model

def discount_with_dones(rewards, dones, gamma):
    """计算折扣奖励"""
    discounted = []
    r = 0
    for reward, done in zip(rewards[::-1], dones[::-1]):
        r = reward + gamma * r
        r = r * (1. - done)
        discounted.append(r)
    return discounted[::-1]

def make_update_exp(vals, target_vals):
    """创建目标网络软更新操作"""
    polyak = 1.0 - 1e-2  # 软更新参数 (0.99)
    expression = []
    for var, var_target in zip(sorted(vals, key=lambda v: v.name), sorted(target_vals, key=lambda v: v.name)):
        expression.append(var_target.assign(polyak * var_target + (1.0-polyak) * var))
    expression = tf.group(*expression)
    return U.function([], [], updates=[expression])

def mlp_model(input, num_outputs, scope, reuse=False, num_units=64):
    """
    创建MLP网络
    用于Actor网络，确保分散式执行
    """
    with tf.variable_scope(scope, reuse=reuse):
        out = input
        out = tf.layers.dense(out, num_units, activation=tf.nn.relu)
        out = tf.layers.dense(out, num_units, activation=tf.nn.relu)
        out = tf.layers.dense(out, num_outputs, activation=None)
        return out

def p_train(make_obs_ph_n, act_space_n, p_index, p_func, q_func, optimizer, 
            grad_norm_clipping=None, scope="trainer", reuse=None, num_units=64):
    """
    构建Actor网络训练操作
    使用MLP网络，确保分散式执行
    """
    with tf.variable_scope(scope, reuse=reuse):
        # 创建动作分布
        act_pdtype_n = [make_pdtype(act_space) for act_space in act_space_n]
        
        # 设置占位符
        obs_ph_n = make_obs_ph_n
        act_ph_n = [act_pdtype_n[i].sample_placeholder([None], name=f"action{i}") 
                   for i in range(len(act_space_n))]
        
        # Actor网络输入只包含自己的观察
        p_input = obs_ph_n[p_index]
        
        # 构建策略网络 (MLP)
        p = p_func(p_input, int(act_pdtype_n[p_index].param_shape()[0]), 
                  scope="p_func", num_units=num_units)
        p_func_vars = U.scope_vars(U.absolute_scope_name("p_func"))
        
        # 创建动作分布
        act_pd = act_pdtype_n[p_index].pdfromflat(p)
        
        # 采样动作
        act_sample = act_pd.sample()
        # 策略正则化项
        p_reg = tf.reduce_mean(tf.square(act_pd.flatparam()))
        
        # 为策略梯度准备输入
        act_input_n = act_ph_n + []
        act_input_n[p_index] = act_pd.sample()
        
        # 将所有智能体的观察和动作连接作为Q网络输入
        q_input = tf.concat(obs_ph_n + act_input_n, 1)
        q = q_func(q_input, 1, scope="q_func", reuse=True, num_units=num_units)[:,0]
        
        # 策略梯度损失
        pg_loss = -tf.reduce_mean(q)
        
        # 总损失 = 策略梯度损失 + 正则化项
        loss = pg_loss + p_reg * 1e-3
        
        # 优化操作
        optimize_expr = U.minimize_and_clip(optimizer, loss, p_func_vars, grad_norm_clipping)
        
        # 创建可调用函数
        train = U.function(inputs=obs_ph_n + act_ph_n, outputs=loss, updates=[optimize_expr])
        act = U.function(inputs=[obs_ph_n[p_index]], outputs=act_sample)
        p_values = U.function([obs_ph_n[p_index]], p)
        
        # 目标网络
        target_p = p_func(p_input, int(act_pdtype_n[p_index].param_shape()[0]), 
                          scope="target_p_func", num_units=num_units)
        target_p_func_vars = U.scope_vars(U.absolute_scope_name("target_p_func"))
        update_target_p = make_update_exp(p_func_vars, target_p_func_vars)
        
        target_act_sample = act_pdtype_n[p_index].pdfromflat(target_p).sample()
        target_act = U.function(inputs=[obs_ph_n[p_index]], outputs=target_act_sample)
        
        return act, train, update_target_p, {'p_values': p_values, 'target_act': target_act}

def q_train(make_obs_ph_n, act_space_n, q_index, q_func, optimizer, 
            grad_norm_clipping=None, scope="trainer", reuse=None, num_units=64,
            use_gnn=True, gnn_layer_sizes=[64, 64]):
    """
    构建Critic网络训练操作
    可以使用GNN或MLP
    """
    with tf.variable_scope(scope, reuse=reuse):
        # 创建动作分布
        act_pdtype_n = [make_pdtype(act_space) for act_space in act_space_n]
        
        # 设置占位符
        obs_ph_n = make_obs_ph_n
        act_ph_n = [act_pdtype_n[i].sample_placeholder([None], name=f"action{i}") 
                   for i in range(len(act_space_n))]
        target_ph = tf.placeholder(tf.float32, [None], name="target")
        
        if use_gnn:
            # 使用GNN作为Critic网络
            # 将每个智能体的观察和动作拼接作为节点特征
            batch_size = tf.shape(obs_ph_n[0])[0]
            n_agents = len(obs_ph_n)
            
            # 准备节点特征
            node_features = []
            for i in range(n_agents):
                # 连接智能体的观察和动作作为节点特征
                agent_features = tf.concat([obs_ph_n[i], act_ph_n[i]], axis=1)
                node_features.append(agent_features)
            
            # 将特征堆叠为 [batch_size, n_agents, feature_dim]
            stacked_features = tf.stack(node_features, axis=1)
            
            # 创建邻接矩阵
            # 对于合作环境，使用全连接图
            adj_matrix = tf.ones([batch_size, n_agents, n_agents])
            # 移除自环
            adj_matrix = adj_matrix - tf.eye(n_agents, batch_shape=[batch_size])
            
            # 使用GNN处理
            gnn_output = gnn_model(
                stacked_features, 
                adj_matrix, 
                64,  # 输出特征维度
                scope="q_gnn",
                reuse=reuse,
                training=True,
                num_layers=2
            )
            
            # 提取当前智能体的GNN输出
            agent_gnn_output = gnn_output[:, q_index]
            
            # 最终MLP层获得Q值
            q = tf.layers.dense(agent_gnn_output, 64, activation=tf.nn.relu, name="q_dense1")
            q = tf.layers.dense(q, 1, activation=None, name="q_dense2")[:,0]
        else:
            # 使用传统MLP作为Critic网络 (原始MADDPG实现)
            q_input = tf.concat(obs_ph_n + act_ph_n, 1)
            q = q_func(q_input, 1, scope="q_func", num_units=num_units)[:,0]
        
        # 获取Critic网络参数
        q_func_vars = U.scope_vars(U.absolute_scope_name("q_func"))
        if use_gnn:
            # 添加GNN的参数
            q_func_vars += U.scope_vars(U.absolute_scope_name("q_gnn"))
        
        # 计算损失和优化操作
        q_loss = tf.reduce_mean(tf.square(q - target_ph))
        # Bellman方程的数值解的正则化项
        q_reg = tf.reduce_mean(tf.square(q))
        loss = q_loss  # 移除了正则化项，因为通常没有必要
        
        optimize_expr = U.minimize_and_clip(optimizer, loss, q_func_vars, grad_norm_clipping)
        
        # 创建可调用函数
        train = U.function(inputs=obs_ph_n + act_ph_n + [target_ph], outputs=loss, updates=[optimize_expr])
        q_values = U.function(obs_ph_n + act_ph_n, q)
        
        # 目标网络
        if use_gnn:
            # 目标GNN
            target_gnn_output = gnn_model(
                stacked_features, 
                adj_matrix, 
                64,
                scope="target_q_gnn",
                reuse=reuse,
                training=False,
                num_layers=2
            )
            
            # 提取当前智能体的目标GNN输出
            agent_target_gnn_output = target_gnn_output[:, q_index]
            
            # 最终MLP层获得目标Q值
            target_q = tf.layers.dense(agent_target_gnn_output, 64, activation=tf.nn.relu, name="target_q_dense1")
            target_q = tf.layers.dense(target_q, 1, activation=None, name="target_q_dense2")[:,0]
            
            # 获取目标网络参数
            target_q_func_vars = U.scope_vars(U.absolute_scope_name("target_q_gnn"))
            target_q_func_vars += U.scope_vars(U.absolute_scope_name("target_q_dense1"))
            target_q_func_vars += U.scope_vars(U.absolute_scope_name("target_q_dense2"))
        else:
            # 传统MLP目标网络
            target_q = q_func(q_input, 1, scope="target_q_func", num_units=num_units)[:,0]
            target_q_func_vars = U.scope_vars(U.absolute_scope_name("target_q_func"))
        
        update_target_q = make_update_exp(q_func_vars, target_q_func_vars)
        
        target_q_values = U.function(obs_ph_n + act_ph_n, target_q)
        
        return train, update_target_q, {'q_values': q_values, 'target_q_values': target_q_values}

class MADDPGAgentTrainer(AgentTrainer):
    """
    MADDPG智能体训练器
    实现了基于GNN的Critic和PER的训练过程
    """
    def __init__(self, name, model, obs_shape_n, act_space_n, agent_index, args, local_q_func=False):
        """
        初始化MADDPG训练器
        
        参数:
            name: 智能体名称
            model: 模型函数 (mlp_model)
            obs_shape_n: 所有智能体的观察空间形状
            act_space_n: 所有智能体的动作空间
            agent_index: 当前智能体的索引
            args: 训练参数
            local_q_func: 是否使用局部Q函数
        """
        self.name = name
        self.n = len(obs_shape_n)
        self.agent_index = agent_index
        self.args = args
        self.use_gnn = args.use_gnn
        self.use_per = args.use_per
        
        # 创建观察占位符
        obs_ph_n = []
        for i in range(self.n):
            obs_ph_n.append(U.BatchInput(obs_shape_n[i], name=f"observation{i}").get())
        
        # 创建策略和Q函数
        self.q_train, self.q_update, self.q_debug = q_train(
            scope=self.name,
            make_obs_ph_n=obs_ph_n,
            act_space_n=act_space_n,
            q_index=agent_index,
            q_func=model,
            optimizer=tf.train.AdamOptimizer(learning_rate=args.lr),
            grad_norm_clipping=0.5,
            use_gnn=self.use_gnn,
            num_units=args.num_units
        )
        
        self.act, self.p_train, self.p_update, self.p_debug = p_train(
            scope=self.name,
            make_obs_ph_n=obs_ph_n,
            act_space_n=act_space_n,
            p_index=agent_index,
            p_func=model,
            q_func=model,
            optimizer=tf.train.AdamOptimizer(learning_rate=args.lr),
            grad_norm_clipping=0.5,
            num_units=args.num_units
        )
        
        # 创建经验回放缓冲区
        if self.use_per:
            self.replay_buffer = ReplayBuffer(args.buffer_size)
        else:
            self.replay_buffer = ReplayBuffer(args.buffer_size)
            
        self.max_replay_buffer_len = args.batch_size * args.max_episode_len
        self.replay_sample_index = None
        
        # 保存额外调试和统计信息
        self.td_errors = []  # 用于跟踪TD误差
        self.q_values = []   # 用于跟踪Q值
        self.loss_values = [] # 用于跟踪损失
        
    def action(self, obs):
        """根据观察返回动作"""
        return self.act(obs[None])[0]
    
    def experience(self, obs, act, rew, new_obs, done, terminal):
        """存储经验到回放缓冲区"""
        # 存储转换到回放缓冲区
        self.replay_buffer.add(obs, act, rew, new_obs, float(done))
    
    def preupdate(self):
        """更新前的准备工作"""
        self.replay_sample_index = None
    
    def update(self, agents, t):
        """
        执行策略更新
        
        参数:
            agents: 所有智能体的列表
            t: 当前时间步
            
        返回:
            更新信息
        """
        if len(self.replay_buffer) < self.max_replay_buffer_len:
            # 缓冲区不够大，暂不更新
            return
        
        if not t % 100 == 0:  # 每100步更新一次
            return
        
        # 收集来自所有智能体的回放样本
        if self.use_per:
            # 使用优先经验回放采样
            # 获取批次、重要性权重和索引
            if self.replay_sample_index is None:
                # 如果是第一次采样，获取一个新的批次
                batch, weights, self.replay_sample_index = self.replay_buffer.sample(self.args.batch_size)
                if batch is None:
                    return
            
            # 从所有智能体收集样本
            obs_n = []
            obs_next_n = []
            act_n = []
            
            # 使用相同的索引从所有智能体的缓冲区采样
            for i in range(self.n):
                if i == self.agent_index:
                    # 当前智能体已经采样过
                    obs, act, rew, obs_next, done = batch
                else:
                    # 从其他智能体采样相同索引
                    obs, act, rew, obs_next, done = agents[i].replay_buffer.sample_index(self.replay_sample_index)
                
                obs_n.append(obs)
                obs_next_n.append(obs_next)
                act_n.append(act)
            
            # 获取当前智能体的样本
            obs, act, rew, obs_next, done = batch
            
        else:
            # 使用普通经验回放
            if self.replay_sample_index is None:
                # 随机采样
                self.replay_sample_index = self.replay_buffer.make_index(self.args.batch_size)
            
            # 收集回放样本
            obs_n = []
            obs_next_n = []
            act_n = []
            
            for i in range(self.n):
                obs, act, rew, obs_next, done = agents[i].replay_buffer.sample_index(self.replay_sample_index)
                obs_n.append(obs)
                obs_next_n.append(obs_next)
                act_n.append(act)
            
            # 获取当前智能体的样本
            obs, act, rew, obs_next, done = self.replay_buffer.sample_index(self.replay_sample_index)
            
            # 对于普通经验回放，权重都是1
            weights = np.ones(self.args.batch_size)
        
        # 训练Q网络
        target_q = 0.0
        target_act_next_n = [agents[i].p_debug['target_act'](obs_next_n[i]) for i in range(self.n)]
        target_q_next = self.q_debug['target_q_values'](*(obs_next_n + target_act_next_n))
        target_q = rew + self.args.gamma * (1.0 - done) * target_q_next
        
        # 计算TD误差 (用于优先经验回放)
        current_q = self.q_debug['q_values'](*(obs_n + act_n))
        td_errors = np.abs(target_q - current_q)
        
        if self.use_per:
            # 使用重要性权重调整损失
            q_loss = self.q_train(*(obs_n + act_n + [target_q * weights]))
        else:
            # 常规Q学习
            q_loss = self.q_train(*(obs_n + act_n + [target_q]))
        
        # 训练P网络
        p_loss = self.p_train(*(obs_n + act_n))
        
        # 更新目标网络
        self.p_update()
        self.q_update()
        
        # 如果使用优先经验回放，更新样本优先级
        if self.use_per:
            # 更新优先级
            self.replay_buffer.update_priorities(self.replay_sample_index, td_errors)
        
        # 保存调试信息
        self.td_errors.append(np.mean(td_errors))
        self.q_values.append(np.mean(current_q))
        self.loss_values.append([q_loss, p_loss])
        
        return [q_loss, p_loss, np.mean(target_q), np.mean(rew), np.mean(target_q_next), np.std(target_q)]
    
    def save_model(self, path):
        """保存模型到指定路径"""
        saver = tf.train.Saver()
        saver.save(tf.get_default_session(), path + '/' + self.name)
    
    def load_model(self, path):
        """从指定路径加载模型"""
        saver = tf.train.Saver()
        saver.restore(tf.get_default_session(), path + '/' + self.name)
    
class MultiAgentDDPGAgentTrainer(AgentTrainer):
    """
    DDPG训练器 (分散式评估，非集中式训练)
    主要用于对比实验
    """
    def __init__(self, name, model, obs_shape, act_space, agent_index, args):
        """初始化DDPG训练器"""
        self.name = name
        self.agent_index = agent_index
        self.args = args
        
        # 创建观察占位符
        obs_ph = U.BatchInput(obs_shape, name="observation").get()
        
        # 创建策略网络
        with tf.variable_scope(name):
            # 创建动作分布
            act_pdtype = make_pdtype(act_space)
            act_ph = act_pdtype.sample_placeholder([None], name="action")
            
            # 策略网络
            p = model(obs_ph, int(act_pdtype.param_shape()[0]), scope="p_func")
            p_func_vars = U.scope_vars(U.absolute_scope_name("p_func"))
            
            # 采样动作
            act_pd = act_pdtype.pdfromflat(p)
            act_sample = act_pd.sample()
            
            # 创建Q网络
            q_input = tf.concat([obs_ph, act_ph], 1)
            q = model(q_input, 1, scope="q_func")[:,0]
            q_func_vars = U.scope_vars(U.absolute_scope_name("q_func"))
            
            # 使用Q值引导策略优化
            q_input_policy = tf.concat([obs_ph, act_pd.sample()], 1)
            q_policy = model(q_input_policy, 1, scope="q_func", reuse=True)[:,0]
            pg_loss = -tf.reduce_mean(q_policy)
            p_reg = tf.reduce_mean(tf.square(act_pd.flatparam()))
            p_loss = pg_loss + p_reg * 1e-3
            
            # 优化操作
            p_optimizer = tf.train.AdamOptimizer(args.lr)
            p_train_op = p_optimizer.minimize(p_loss, var_list=p_func_vars)
            
            # Q网络优化
            q_target_ph = tf.placeholder(tf.float32, [None], name="q_target")
            q_loss = tf.reduce_mean(tf.square(q - q_target_ph))
            q_optimizer = tf.train.AdamOptimizer(args.lr)
            q_train_op = q_optimizer.minimize(q_loss, var_list=q_func_vars)
            
            # 目标网络
            target_p = model(obs_ph, int(act_pdtype.param_shape()[0]), scope="target_p_func")
            target_p_func_vars = U.scope_vars(U.absolute_scope_name("target_p_func"))
            
            target_q_input = tf.concat([obs_ph, act_ph], 1)
            target_q = model(target_q_input, 1, scope="target_q_func")[:,0]
            target_q_func_vars = U.scope_vars(U.absolute_scope_name("target_q_func"))
            
            # 目标网络更新操作
            update_target_p = make_update_exp(p_func_vars, target_p_func_vars)
            update_target_q = make_update_exp(q_func_vars, target_q_func_vars)
            
            # 创建可调用函数
            self.act = U.function(inputs=[obs_ph], outputs=act_sample)
            
            # Q训练函数
            self.q_train = U.function(
                inputs=[obs_ph, act_ph, q_target_ph],
                outputs=q_loss,
                updates=[q_train_op]
            )
            
            # 策略训练函数
            self.p_train = U.function(
                inputs=[obs_ph],
                outputs=p_loss,
                updates=[p_train_op]
            )
            
            # 目标网络更新函数
            self.update_target_p = U.function([], [], updates=[update_target_p])
            self.update_target_q = U.function([], [], updates=[update_target_q])
            
            # 辅助函数
            target_act_sample = act_pdtype.pdfromflat(target_p).sample()
            self.target_act = U.function(inputs=[obs_ph], outputs=target_act_sample)
            self.q_values = U.function([obs_ph, act_ph], q)
            self.target_q_values = U.function([obs_ph, act_ph], target_q)
        
        # 创建经验回放缓冲区
        self.replay_buffer = ReplayBuffer(args.buffer_size)
        self.max_replay_buffer_len = args.batch_size * args.max_episode_len
        self.replay_sample_index = None
    
    def action(self, obs):
        """根据观察返回动作"""
        return self.act(obs[None])[0]
    
    def experience(self, obs, act, rew, new_obs, done, terminal):
        """存储经验"""
        self.replay_buffer.add(obs, act, rew, new_obs, float(done))
    
    def preupdate(self):
        """更新前准备"""
        self.replay_sample_index = None
    
    def update(self, agents, t):
        """执行策略更新"""
        if len(self.replay_buffer) < self.max_replay_buffer_len:
            return
        if not t % 100 == 0:  # 每100步更新一次
            return
        
        # 从经验回放中采样
        if self.replay_sample_index is None:
            self.replay_sample_index = self.replay_buffer.make_index(self.args.batch_size)
        
        obs, act, rew, obs_next, done = self.replay_buffer.sample_index(self.replay_sample_index)
        
        # 计算目标Q值
        target_act_next = self.target_act(obs_next)
        target_q_next = self.target_q_values(obs_next, target_act_next)
        target_q = rew + self.args.gamma * (1.0 - done) * target_q_next
        
        # 更新Q网络
        q_loss = self.q_train(obs, act, target_q)
        
        # 更新策略网络
        p_loss = self.p_train(obs)
        
        # 更新目标网络
        self.update_target_p()
        self.update_target_q()
        
        return [q_loss, p_loss, np.mean(target_q), np.mean(rew), np.mean(target_q_next)]
    
    def save_model(self, path):
        """保存模型"""
        saver = tf.train.Saver()
        saver.save(tf.get_default_session(), path + '/' + self.name)
    
    def load_model(self, path):
        """加载模型"""
        saver = tf.train.Saver()
        saver.restore(tf.get_default_session(), path + '/' + self.name)