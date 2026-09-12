# 论文核心思想

本文面向**单模态客户端（unimodal client）参与多模态任务（multimodal task）的分割学习（Split Learning）场景**，设计一个兼顾模态感知调度（modality-aware scheduling）与端侧协同加速（on-device cooperative acceleration）的多模态分布式训练系统。

## 创新点 1：无模态标签的潜在模态簇发现

利用客户端预训练后的编码器（encoder）提取指纹（fingerprint），在不直接依赖模态标签（modality label）的情况下，用 ISODATA 对客户端聚类。在未知模态数量（number of modalities）时，自动发现潜在的模态簇（latent modality cluster）。

## 创新点 2：模态感知客户端调度

基于聚类得到的簇隶属（cluster membership）进行模态感知客户端调度（modality-aware client scheduling），使每轮训练尽可能覆盖不同模态。相比纯随机调度（random scheduling），提升多模态参与的完整性、稳定性与训练效率。

## 创新点 3：异构端侧协同加速

针对不同客户端编码器计算速度不一致造成的掉队者（straggler）问题，引入端侧协同计算（on-device cooperative computation）。在保持客户端模型更新关系正确的前提下，减少同步分割学习中的服务器等待时间。

## 总体框架

该方法形成从**客户端模态结构发现、模态感知调度到异构端侧协同加速**的完整框架。服务器无需预先掌握真实模态标签，即可提高多模态分割学习的训练有效性与系统效率。

当前仓库已实现创新点 1 与创新点 2，以及层级组感知融合（hierarchical group-aware fusion）。创新点 3 为论文规划中的系统能力，代码尚未实现。
