# 容器网络 CNI 比较

## Flannel

VXLAN 覆盖网络。简单易用，性能约物理网络的 85%。适合中小集群。

## Calico

BGP 路由模式，无封装开销。性能接近物理网络。网络策略支持 Kubernetes NetworkPolicy 完整语义。

## Cilium

基于 eBPF 的新一代 CNI。性能佳，安全策略丰富（L3-L7）。Hubble 提供网络可观测性。
