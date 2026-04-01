#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
MADDPG 终身多智能体寻路问题示例运行脚本 (Windows版本)
"""

import os
import sys
import time
import datetime
import subprocess

def main():
    # 创建必要的目录
    for directory in ["models", "logs", "videos", "plots"]:
        os.makedirs(directory, exist_ok=True)
    
    # 设置实验名称 - 使用时间戳作为默认名称
    exp_name = f"maddpg_mapf_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    print(f"实验名称: {exp_name}")
    
    # 训练模型
    print("===== 开始训练模型 =====")
    train_cmd = f"python main.py --mode train --exp_name {exp_name} --seed 42"
    print(f"执行命令: {train_cmd}")
    subprocess.run(train_cmd, shell=True)
    
    # 评估模型
    print("\n===== 开始评估模型 =====")
    eval_cmd = f"python main.py --mode evaluate --model_path .\\models\\{exp_name}\\model_10000.pt --model_episode 10000"
    print(f"执行命令: {eval_cmd}")
    subprocess.run(eval_cmd, shell=True)
    
    # 可视化训练结果
    print("\n===== 开始可视化训练结果 =====")
    vis_cmd = f"python main.py --mode visualize --log_dir .\\logs\\{exp_name}"
    print(f"执行命令: {vis_cmd}")
    subprocess.run(vis_cmd, shell=True)
    
    # 完成信息
    print("\n示例运行完成！")
    print(f"- 训练模型保存在: .\\models\\{exp_name}\\")
    print(f"- 日志保存在: .\\logs\\{exp_name}\\")
    print("- 评估视频保存在: .\\videos\\")
    print("- 可视化结果保存在: .\\plots\\")

if __name__ == "__main__":
    main() 