from train import evaluate

if __name__ == "__main__":
    # 测试evaluate函数
    map_name = "empty-32-32"
    num_agents = 4
    num_episodes = 10  # 使用较小的episode数量进行测试
    evaluate(map_name, num_agents, num_episodes) 