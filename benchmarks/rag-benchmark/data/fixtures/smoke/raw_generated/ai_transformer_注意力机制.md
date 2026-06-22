# Transformer 注意力机制

## Self-Attention

Scaled Dot-Product Attention：Q 和 K 做点积、除以 sqrt(d_k) 缩放、Softmax 归一化后与 V 加权求和。缩放防止大维度下梯度消失。

## Multi-Head Attention

将 Q/K/V 拆为 h 个头，各头独立计算注意力后拼接。每个头关注不同的语义子空间。

## 位置编码

Transformer 没有时序概念，需注入位置编码。正弦余弦函数在绝对位置上编码相对位置信息。
