# Source Code for GFS: A Preemption-aware Scheduling Framework for GPU Clusters with Predictive Spot Instance Management

## Overview

This system simulates GPU cluster scheduling with support for spot instances and job preemption. It includes components for cluster management, job scheduling, and performance analysis.

## Project Structure

```text

├── cluster.py          # Cluster and node management implementation
├── job.py              # Job class and trace handling
├── simulator.py        # Main simulation driver
├── utils.py            # Utility functions and trace processing
├── policy/             # Scheduling policy implementations
├── estimator/          # Performance estimators
├── data/               # Input trace data (should contain node_info_df.csv and job_info_df.csv)
├── log/                # Output logs and results
├── requirements.txt    # Python dependencies
└── run.sh              # Execution script
```


## Installation

1. Install dependencies
```python
pip install -r requirements.txt
```

2. Running the Simulation

```python
python simulator.py
```
With custom options:
```python
python simulator.py --experiment-name my_exp --trace-dir ./data/my_trace --scheduler spot_scheduler
python simulator.py --experiment-name my_exp --trace-dir ./data/experiment --scheduler spot_scheduler
```
### Key Arguments
```text
--experiment-name: Name for the experiment (default: "experiment")
--trace-dir: Directory containing trace files (default: "./data/experiment")
--scheduler: Scheduling policy to use (options: "fifo_spot", "spot_scheduler")
```

### Training the Estimator
```python
from estimator.gpu_request_estimator import GPURequestEstimator

estimator = GPURequestEstimator(args)
estimator.train(data, timestamp)
predictions = estimator.test(data, timestamp)
```

## Input Data Requirements
The system requires two CSV files in the trace directory:
1. node_info_df.csv - Cluster node information
2. job_info_df.csv - Job submission trace data

Both datasets are publicly available at https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2026-spot-gpu




# **GFS 源代码：一种具备抢占感知能力的 GPU 集群调度框架，并带有预测型的 Spot 实例管理**

## 概述

该系统用于模拟 GPU 集群调度，支持 **Spot 实例**（抢占式实例）和作业抢占功能。  
它包含集群管理、作业调度以及性能分析等组件。

## 项目结构

```text
├── cluster.py          # 集群与节点管理的实现
├── job.py              # 作业类和作业追踪处理
├── simulator.py        # 主模拟驱动程序
├── utils.py            # 工具函数与追踪数据处理
├── policy/             # 调度策略实现
├── estimator/          # 性能估算器
├── data/               # 输入的追踪数据（应包含 node_info_df.csv 和 job_info_df.csv）
├── log/                # 输出日志与结果
├── requirements.txt    # Python 依赖包
└── run.sh              # 执行脚本
```

## 安装

1. 安装依赖
```python
pip install -r requirements.txt
```

2. 运行模拟

```python
python simulator.py
```

使用自定义参数运行：
```python
python simulator.py --experiment-name my_exp --trace-dir ./data/my_trace --scheduler spot_scheduler
```

### 关键参数说明
```text
--experiment-name: 实验名称（默认值："experiment"）
--trace-dir: 包含追踪文件的目录（默认值："./data/experiment"）
--scheduler: 所使用的调度策略（可选值："fifo_spot"、"spot_scheduler"）
```

### 训练估算器
```python
from estimator.gpu_request_estimator import GPURequestEstimator

estimator = GPURequestEstimator(args)
estimator.train(data, timestamp)
predictions = estimator.test(data, timestamp)
```

## 输入数据要求
系统需要在追踪目录中包含两个 CSV 文件：
1. **node_info_df.csv** —— 集群节点信息
2. **job_info_df.csv** —— 作业提交追踪数据

这两个数据集可在以下地址公开获取：  
[https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2026-spot-gpu](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2026-spot-gpu)

