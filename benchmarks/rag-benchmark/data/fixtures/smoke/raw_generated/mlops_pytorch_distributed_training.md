# PyTorch Distributed Training

## DDP 数据并行

DistributedDataParallel 每个 GPU 独立进程。梯度 AllReduce 同步。推荐取代 DataParallel。

## FSDP 深度拆分

Fully Sharded Data Parallel。参数/梯度/优化器状态分片到各 GPU。训练千亿参数模型实际。

## 弹性训练

torch elastic 增加/移除节点不中断训练。Rendezvous 实现节点发现。容错利器。
