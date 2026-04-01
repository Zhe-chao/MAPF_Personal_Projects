class AgentTrainer(object):
    """
    基础Agent训练器抽象类，定义了Agent训练器必须实现的接口方法
    """
    def __init__(self, name, model, obs_shape, act_space, args):
        raise NotImplementedError()

    def action(self, obs):
        """根据观察返回动作"""
        raise NotImplementedError()

    def experience(self, obs, act, rew, new_obs, done, terminal):
        """存储经验到回放缓冲区"""
        raise NotImplementedError()

    def preupdate(self):
        """更新前的预处理工作"""
        raise NotImplementedError()

    def update(self, agents):
        """执行策略更新"""
        raise NotImplementedError()
        
    def save_model(self, path):
        """保存模型"""
        raise NotImplementedError()
        
    def load_model(self, path):
        """加载模型"""
        raise NotImplementedError() 