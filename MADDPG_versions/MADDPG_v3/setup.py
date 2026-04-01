from setuptools import setup, find_packages

setup(name='maddpg_v3',
      version='0.1.0',
      description='Multi-Agent DDPG with GNN and PER Enhancements',
      author='Claude AI',
      packages=find_packages(),
      include_package_data=True,
      zip_safe=False,
      install_requires=[
          'tensorflow>=2.10.0',
          'torch>=1.13.0',
          'gymnasium>=0.28.0',
          'pettingzoo>=1.22.0',  # 多智能体环境
          'numpy>=1.22.0',
          'matplotlib>=3.6.0',
          'scipy>=1.9.0',
          'pillow>=9.3.0',
          'tensorboard>=2.10.0',  # 可视化工具
          'dgl>=1.0.0',  # 图神经网络库
          'sortedcontainers>=2.4.0',  # 优先经验回放
          'tqdm>=4.64.0',  # 进度条
          'pandas>=1.5.0'  # 数据分析
      ]
) 