#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
MADDPG 终身多智能体寻路问题主入口脚本
"""

import argparse
import os
import sys
from datetime import datetime


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="MADDPG终身多智能体寻路")
    
    # 主要操作模式
    parser.add_argument("--mode", type=str, default="train", 
                      choices=["train", "evaluate", "visualize"],
                      help="运行模式: 训练、评估或可视化")
    
    # 配置文件路径
    parser.add_argument("--config", type=str, default=None,
                      help="自定义配置文件路径，默认使用configs/default_config.py")
    
    # 模型相关参数
    parser.add_argument("--model_path", type=str, default=None,
                      help="模型路径，用于评估模式")
    parser.add_argument("--model_episode", type=int, default=None,
                      help="模型训练的轮数，用于评估模式")
    
    # 日志相关参数
    parser.add_argument("--log_dir", type=str, default=None,
                      help="日志目录，用于可视化模式")
    parser.add_argument("--exp_name", type=str, default=None,
                      help="实验名称，用于标识不同的实验")
    
    # 可视化相关参数
    parser.add_argument("--smooth", type=int, default=50,
                      help="可视化平滑窗口大小")
    parser.add_argument("--compare", action="store_true",
                      help="比较多个实验结果")
    
    # 其他参数
    parser.add_argument("--seed", type=int, default=None,
                      help="随机种子")
    parser.add_argument("--no_cuda", action="store_true",
                      help="禁用CUDA")
    
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()
    
    # 根据模式执行不同的脚本
    if args.mode == "train":
        cmd_args = []
        
        if args.config:
            print(f"使用自定义配置: {args.config}")
            # 将自定义配置转换为命令行参数 (由train.py解析)
            # 这里简化处理，实际可能需要更复杂的逻辑
        
        if args.exp_name:
            cmd_args.extend(["--run_name", args.exp_name])
        
        if args.seed is not None:
            cmd_args.extend(["--seed", str(args.seed)])
        
        if args.no_cuda:
            cmd_args.extend(["--use_gpu", "False"])
        
        # 构建完整的命令行参数并执行train.py
        train_args = " ".join(cmd_args)
        os.system(f"python train.py {train_args}")
        
    elif args.mode == "evaluate":
        if not args.model_path:
            print("评估模式需要指定模型路径，使用 --model_path")
            return
            
        cmd_args = [f"--model_path {args.model_path}"]
        
        if args.model_episode:
            cmd_args.append(f"--model_episode {args.model_episode}")
            
        if args.no_cuda:
            cmd_args.append("--use_gpu False")
            
        # 构建完整的命令行参数并执行evaluate.py
        eval_args = " ".join(cmd_args)
        os.system(f"python evaluate.py {eval_args}")
        
    elif args.mode == "visualize":
        if not args.log_dir:
            print("可视化模式需要指定日志目录，使用 --log_dir")
            return
            
        cmd_args = [f"--log_dir {args.log_dir}"]
        
        if args.smooth:
            cmd_args.append(f"--smooth {args.smooth}")
            
        if args.compare:
            cmd_args.append("--compare")
            
        # 构建完整的命令行参数并执行visualize.py
        vis_args = " ".join(cmd_args)
        os.system(f"python visualize.py {vis_args}")
    
    else:
        print(f"不支持的模式: {args.mode}")


if __name__ == "__main__":
    main() 