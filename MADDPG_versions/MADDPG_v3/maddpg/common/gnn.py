import tensorflow as tf
import numpy as np

class GATLayer:
    """
    图注意力网络层 (Graph Attention Network Layer)
    实现了基于注意力机制的节点间消息传递
    """
    def __init__(self, input_dim, output_dim, num_heads=4, 
                 dropout_rate=0.1, activation=tf.nn.elu, 
                 residual=False, name="gat_layer"):
        """
        初始化GAT层
        
        参数:
            input_dim: 输入特征维度
            output_dim: 输出特征维度
            num_heads: 注意力头数量
            dropout_rate: Dropout概率
            activation: 激活函数
            residual: 是否使用残差连接
            name: 层名称
        """
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_heads = num_heads
        self.dropout_rate = dropout_rate
        self.activation = activation
        self.residual = residual
        self.name = name
        
        # 每个注意力头的输出维度
        self.head_dim = output_dim // num_heads
        assert self.head_dim * num_heads == output_dim, "输出维度必须能被注意力头数量整除"
        
        # 初始化权重
        self._initialize_weights()
        
    def _initialize_weights(self):
        """初始化GAT层所需的权重矩阵和向量"""
        with tf.variable_scope(self.name):
            # 特征变换矩阵，为每个注意力头创建一个
            self.W = []
            self.a = []
            
            for i in range(self.num_heads):
                head_name = f"head_{i}"
                with tf.variable_scope(head_name):
                    # 特征转换矩阵
                    self.W.append(tf.get_variable(
                        "W", [self.input_dim, self.head_dim],
                        initializer=tf.glorot_uniform_initializer()
                    ))
                    
                    # 注意力计算的权重向量 (节点特征连接操作的参数)
                    self.a.append(tf.get_variable(
                        "a", [2 * self.head_dim, 1],
                        initializer=tf.glorot_uniform_initializer()
                    ))
            
            # 如果使用残差连接且维度不匹配，需要投影矩阵
            if self.residual and self.input_dim != self.output_dim:
                self.residual_W = tf.get_variable(
                    "W_residual", [self.input_dim, self.output_dim],
                    initializer=tf.glorot_uniform_initializer()
                )
    
    def __call__(self, inputs, adjacency_matrix, training=True):
        """
        执行图注意力网络层计算
        
        参数:
            inputs: 形状为 [num_agents, input_dim] 的节点特征矩阵
            adjacency_matrix: 形状为 [num_agents, num_agents] 的邻接矩阵
                             用于指示哪些节点之间有连接
            training: 是否在训练模式
            
        返回:
            输出特征: 形状为 [num_agents, output_dim] 的特征矩阵
        """
        num_agents = tf.shape(inputs)[0]
        outputs_list = []
        
        # 为每个注意力头计算输出
        for head in range(self.num_heads):
            with tf.name_scope(f"head_{head}"):
                # 特征变换
                Wh = tf.matmul(inputs, self.W[head])  # [num_agents, head_dim]
                
                # 准备计算注意力分数
                # 为每个边对创建特征对
                # 复制特征以便进行连接操作
                query = tf.tile(tf.expand_dims(Wh, 1), [1, num_agents, 1])  # [num_agents, num_agents, head_dim]
                key = tf.tile(tf.expand_dims(Wh, 0), [num_agents, 1, 1])  # [num_agents, num_agents, head_dim]
                
                # 连接操作: [source_node_features || target_node_features]
                edge_features = tf.concat([query, key], axis=-1)  # [num_agents, num_agents, 2*head_dim]
                
                # 计算未归一化的注意力分数
                attention_scores = tf.reshape(
                    tf.matmul(tf.reshape(edge_features, [-1, 2*self.head_dim]), self.a[head]),
                    [num_agents, num_agents]
                )  # [num_agents, num_agents]
                
                # 应用LeakyReLU激活
                attention_scores = tf.nn.leaky_relu(attention_scores, alpha=0.2)
                
                # 掩盖不相连的节点 (设置为非常大的负值)
                mask = -10e9 * (1.0 - adjacency_matrix)
                attention_scores_masked = attention_scores + mask
                
                # 对注意力分数进行softmax归一化
                attention_weights = tf.nn.softmax(attention_scores_masked, axis=1)  # 按行归一化
                
                # 如果在训练中，应用dropout
                if training:
                    attention_weights = tf.nn.dropout(attention_weights, rate=self.dropout_rate)
                
                # 聚合邻居信息
                head_output = tf.matmul(attention_weights, Wh)  # [num_agents, head_dim]
                outputs_list.append(head_output)
        
        # 合并所有注意力头的输出
        multi_head_output = tf.concat(outputs_list, axis=1)  # [num_agents, output_dim]
        
        # 应用激活函数
        if self.activation:
            multi_head_output = self.activation(multi_head_output)
        
        # 添加残差连接(如果启用)
        if self.residual:
            if self.input_dim == self.output_dim:
                multi_head_output = multi_head_output + inputs
            else:
                multi_head_output = multi_head_output + tf.matmul(inputs, self.residual_W)
                
        return multi_head_output


def create_adjacency_matrix(agent_states, threshold_distance=None, scenario_type="cooperative"):
    """
    根据智能体状态创建邻接矩阵
    
    参数:
        agent_states: 智能体状态，形状为[batch_size, num_agents, state_dim]
        threshold_distance: 如果基于距离建立连接，则为距离阈值
        scenario_type: 场景类型，可以是"cooperative"(全连接)、"competitive"(组内连接)或"mixed"
        
    返回:
        邻接矩阵，形状为[batch_size, num_agents, num_agents]
    """
    batch_size = tf.shape(agent_states)[0]
    num_agents = tf.shape(agent_states)[1]
    
    if scenario_type == "cooperative":
        # 全连接图 - 所有智能体相互连接
        adj_matrix = tf.ones([batch_size, num_agents, num_agents])
        # 移除自环 (对角线元素设为0)
        identity = tf.eye(num_agents, batch_shape=[batch_size])
        adj_matrix = adj_matrix - identity
        
    elif threshold_distance is not None:
        # 基于距离的连接
        # 提取位置信息 (假设前2维是x,y坐标)
        positions = agent_states[:, :, :2]
        
        # 计算成对欧氏距离
        # 扩展维度以便进行广播
        pos_i = tf.expand_dims(positions, 2)  # [batch, num_agents, 1, 2]
        pos_j = tf.expand_dims(positions, 1)  # [batch, 1, num_agents, 2]
        
        # 计算欧氏距离
        distances = tf.sqrt(tf.reduce_sum(tf.square(pos_i - pos_j), axis=3))  # [batch, num_agents, num_agents]
        
        # 创建邻接矩阵：如果距离小于阈值则为1，否则为0
        adj_matrix = tf.cast(distances < threshold_distance, tf.float32)
        # 移除自环
        identity = tf.eye(num_agents, batch_shape=[batch_size])
        adj_matrix = adj_matrix - identity
        
    else:
        # 默认：全连接图
        adj_matrix = tf.ones([batch_size, num_agents, num_agents])
        # 移除自环
        identity = tf.eye(num_agents, batch_shape=[batch_size])
        adj_matrix = adj_matrix - identity
    
    return adj_matrix


def gnn_model(inputs, adjacency_matrix, num_outputs, scope, reuse=False, training=True, num_layers=2):
    """
    完整的GNN模型实现，基于GAT
    
    参数:
        inputs: 节点特征，形状为[batch_size, num_agents, feature_dim]
        adjacency_matrix: 邻接矩阵，形状为[batch_size, num_agents, num_agents]
        num_outputs: 输出维度
        scope: 变量作用域
        reuse: 是否重用变量
        training: 是否处于训练模式
        num_layers: GNN层数
        
    返回:
        节点嵌入，形状为[batch_size, num_agents, num_outputs]
    """
    with tf.variable_scope(scope, reuse=reuse):
        batch_size = tf.shape(inputs)[0]
        num_agents = tf.shape(inputs)[1]
        feature_dim = inputs.get_shape().as_list()[2]
        
        # 处理每个批次
        outputs_list = []
        
        for b in range(batch_size):
            # 提取当前批次的数据
            batch_inputs = inputs[b]  # [num_agents, feature_dim]
            batch_adj = adjacency_matrix[b]  # [num_agents, num_agents]
            
            # 第一个GAT层
            h = batch_inputs
            hidden_dim = 64
            
            # 多层GNN
            for l in range(num_layers):
                layer_name = f"gat_layer_{l}"
                is_last_layer = (l == num_layers - 1)
                out_dim = num_outputs if is_last_layer else hidden_dim
                
                # 使用GAT层
                h = GATLayer(
                    input_dim=h.get_shape().as_list()[-1],
                    output_dim=out_dim,
                    num_heads=4 if not is_last_layer else 1,
                    dropout_rate=0.1,
                    activation=None if is_last_layer else tf.nn.elu,
                    residual=True if l > 0 else False,
                    name=layer_name
                )(h, batch_adj, training=training)
                
                if not is_last_layer:
                    h = tf.nn.elu(h)
            
            outputs_list.append(h)
        
        # 合并所有批次的输出
        outputs = tf.stack(outputs_list, axis=0)
        return outputs 