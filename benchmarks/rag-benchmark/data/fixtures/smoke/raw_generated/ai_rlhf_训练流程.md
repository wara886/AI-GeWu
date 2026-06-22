# RLHF 训练流程

## 三阶段流程

SFT（监督微调）→ Reward Model（奖励模型）→ PPO（强化学习优化）。PPO 阶段 RM 为生成结果打分，策略网络据此更新。

## DPO 替代

Direct Preference Optimization 无需显式 RM。直接基于偏好对优化策略。训练更稳定、资源更少。
