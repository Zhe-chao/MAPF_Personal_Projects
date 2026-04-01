#!/bin/bash

# MADDPG 终身多智能体寻路问题示例运行脚本

# 创建必要的目录
mkdir -p models logs videos plots

# 设置实验名称 - 使用时间戳作为默认名称
EXP_NAME="maddpg_mapf_$(date +%Y%m%d_%H%M%S)"
echo "实验名称: $EXP_NAME"

# 训练模型
echo "===== 开始训练模型 ====="
python main.py --mode train --exp_name $EXP_NAME --seed 42

# 评估模型
echo "===== 开始评估模型 ====="
python main.py --mode evaluate --model_path "./models/$EXP_NAME/model_10000.pt" --model_episode 10000

# 可视化训练结果
echo "===== 开始可视化训练结果 ====="
python main.py --mode visualize --log_dir "./logs/$EXP_NAME"

echo "示例运行完成！"
echo "- 训练模型保存在: ./models/$EXP_NAME/"
echo "- 日志保存在: ./logs/$EXP_NAME/"
echo "- 评估视频保存在: ./videos/"
echo "- 可视化结果保存在: ./plots/" 