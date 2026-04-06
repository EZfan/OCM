# OCM: Online Coverage Memory Model

![](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python&logoColor=white)
![](https://img.shields.io/badge/PyTorch-2.0+-red?style=flat-square&logo=pytorch&logoColor=white)
![](https://img.shields.io/badge/Qwen2--VL-7B-blueviolet?style=flat-square&logo=huggingface&logoColor=white)

[English](#english) | [中文](#中文)

---

## English

### Project Introduction

**OCM (Online Coverage Memory)** is a training-free visual token compression method for Video Large Language Models (VLLMs). By modeling video token compression as a submodular Facility Location problem, OCM achieves **+10.16% accuracy improvement** over baseline while retaining only **6-10% tokens**.

### Key Features

![](https://img.shields.io/badge/Compression-10x-blue?style=flat-square) 6-10% token retention (10-16x compression)

![](https://img.shields.io/badge/Accuracy-+10.16%25-green?style=flat-square) +10.16% improvement on MLVU (90.24% vs 80.08%)

![](https://img.shields.io/badge/Training--Free-green?style=flat-square) No model fine-tuning required

![](https://img.shields.io/badge/Theory-1%2F2%20Approximation-blue?style=flat-square) Submodular optimization guarantee

![](https://img.shields.io/badge/Qwen2--VL-Integrated-blueviolet?style=flat-square) Seamless with Qwen2-VL-7B-Instruct

### Evaluation Results

#### MLVU Benchmark (502 samples)

| Model | Accuracy | Compression |
|-------|----------|-------------|
| **OCM + Qwen2-VL-7B** | **90.24%** | 6-10% tokens |
| Baseline Qwen2-VL-7B | 80.08% | 100% (none) |

#### Per-Task Results

| Task Type | Baseline | OCM | Compression | Improvement |
|-----------|----------|------|-------------|-------------|
| anomaly_reco | 64.10% | 82.05% | 6.14% | +17.95% |
| count | 76.67% | 95.00% | 5.11% | +18.33% |
| ego | 77.36% | 77.36% | 3.80% | +0.00% |
| needleQA | 85.00% | 98.33% | 10.11% | +13.33% |
| order | 65.71% | 78.57% | 7.27% | +12.86% |
| plotQA | 82.00% | 94.00% | 3.65% | +12.00% |
| sportsQA | 88.89% | 100.00% | 8.37% | +11.11% |
| topic_reasoning | 93.41% | 98.90% | 3.96% | +5.49% |
| tutorialQA | 81.40% | 83.72% | 7.28% | +2.32% |

### Technical Details

#### Core Algorithm

OCM uses a **greedy coverage-based frame selection** based on Facility Location:

```
Input: Visual tokens V = {v1, v2, ..., vn}, Memory budget B
Output: Selected frames S ⊆ V, |S| ≤ B

For each frame x:
    coverage(x; S) = max_{s ∈ S} sim(x, s)
    if coverage(x; S) < θ:
        S = S ∪ {x}  # Admit
    else:
        skip  # Covered by memory

Theoretical guarantee: Greedy achieves ≥ 1/2 of optimal coverage
```

#### Compression Pipeline

```
Video Frames → Visual Encoder → ALL Tokens → OCM Compressor → Compressed Tokens
                                              ↓
                                    1. Temporal: Greedy frame selection (τ=128)
                                    2. Spatial: Adaptive pooling if needed
                                    3. Output: [T', H', W', dim]
```

#### Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ocm_max_total_tokens` | 2048 | Target max tokens after compression |
| `ocm_max_memory_frames` | 128 | Max frames to keep in memory |
| `ocm_similarity_threshold` | 0.93 | Coverage threshold θ |
| `ocm_enable_spatial_compression` | True | Enable adaptive pooling |
| `ocm_min_frames_to_keep` | 4 | Minimum frames to preserve |

### Project Structure

```
OCM/
├── code/ocm/                        # OCM core implementation
│   ├── __init__.py
│   ├── ocm.py                       # Main OCM class
│   ├── streaming_compressor.py       # Compression algorithms
│   ├── coverage.py                  # Coverage functions
│   ├── dual_memory.py               # Memory management
│   └── prototype.py                 # Prototype extraction
├── lmms_eval_models/
│   ├── __init__.py
│   └── ocm_qwen2_vl_monkeypatch.py # Qwen2-VL integration
├── results/mlvu_ocm_eval/            # Evaluation results
│   ├── run_20260405_231101/        # OCM results (90.24%)
│   └── run_20260404_020848/        # Baseline results (80.08%)
├── OCM-Proposal.md                   # Technical proposal
└── run_mlvu_ocm_eval.py            # Evaluation script
```

### Quick Start

#### 1. Installation

```bash
git clone https://github.com/EZfan/online-coverage-memory-model.git
cd online-coverage-memory-model
pip install -r requirements.txt
```

#### 2. Run Evaluation

```bash
# Run OCM evaluation on MLVU benchmark
python run_mlvu_ocm_eval.py
```

#### 3. Integrate OCM

```python
from lmms_eval.models import OCM_Qwen2_VL

model = OCM_Qwen2_VL(
    pretrained="Qwen/Qwen2-VL-7B-Instruct",
    ocm_max_total_tokens=2048,
    ocm_max_memory_frames=128,
    ocm_similarity_threshold=0.93,
)
```

### License

---

## 中文

### 项目介绍

**OCM (Online Coverage Memory)** 是一种无需训练的视觉 Token 压缩方法，专为视频大语言模型 (VLLMs) 设计。通过将视频 Token 压缩建模为次模设施选址问题，OCM 在仅保留 **6-10% Token** 的同时，实现了 **准确率提升 10.16%**。

### 核心特性

| 特性 | 描述 |
|------|------|
| ![](https://img.shields.io/badge/压缩-10x-blue?style=flat-square) | 保留 6-10% Token（10-16倍压缩） |
| ![](https://img.shields.io/badge/准确率-+10.16%25-green?style=flat-square) | MLVU 提升 +10.16%（90.24% vs 80.08%） |
| ![](https://img.shields.io/badge/训练--Free-green?style=flat-square) | 无需模型微调 |
| ![](https://img.shields.io/badge/理论-1%2F2%20近似-blue?style=flat-square) | 次模优化近似比保证 |
| ![](https://img.shields.io/badge/Qwen2--VL-集成-blueviolet?style=flat-square) | 与 Qwen2-VL-7B-Instruct 无缝对接 |

### 评估结果

#### MLVU 基准测试 (502 样本)

| 模型 | 准确率 | Token 保留 |
|------|--------|-----------|
| **OCM + Qwen2-VL-7B** | **90.24%** | 6-10% |
| Baseline Qwen2-VL-7B | 80.08% | 100%（无压缩） |

#### 各任务结果

| 任务类型 | Baseline | OCM | 压缩比 | 提升 |
|---------|----------|------|--------|------|
| anomaly_reco | 64.10% | 82.05% | 6.14% | +17.95% |
| count | 76.67% | 95.00% | 5.11% | +18.33% |
| ego | 77.36% | 77.36% | 3.80% | +0.00% |
| needleQA | 85.00% | 98.33% | 10.11% | +13.33% |
| order | 65.71% | 78.57% | 7.27% | +12.86% |
| plotQA | 82.00% | 94.00% | 3.65% | +12.00% |
| sportsQA | 88.89% | 100.00% | 8.37% | +11.11% |
| topic_reasoning | 93.41% | 98.90% | 3.96% | +5.49% |
| tutorialQA | 81.40% | 83.72% | 7.28% | +2.32% |

### 技术细节

#### 核心算法

OCM 使用基于设施选址的**贪心覆盖选帧**算法：

```
输入: 视觉 Token V = {v1, v2, ..., vn}, 记忆预算 B
输出: 选中的帧 S ⊆ V, |S| ≤ B

对每帧 x:
    coverage(x; S) = max_{s ∈ S} sim(x, s)
    if coverage(x; S) < θ:
        S = S ∪ {x}  # 准入
    else:
        skip  # 被记忆覆盖

理论保证: 贪心算法达到最优覆盖的 ≥ 1/2
```

#### 压缩流程

```
视频帧 → 视觉编码器 → 所有 Token → OCM 压缩器 → 压缩后 Token
                                          ↓
                                1. 时间压缩: 贪心选帧（τ=128）
                                2. 空间压缩: 自适应池化（如需要）
                                3. 输出: [T', H', W', dim]
```

#### 配置参数

| 参数 | 默认值 | 描述 |
|------|--------|------|
| `ocm_max_total_tokens` | 2048 | 压缩后目标最大 Token 数 |
| `ocm_max_memory_frames` | 128 | 记忆最多保留帧数 |
| `ocm_similarity_threshold` | 0.93 | 覆盖阈值 θ |
| `ocm_enable_spatial_compression` | True | 启用自适应池化 |
| `ocm_min_frames_to_keep` | 4 | 最少保留帧数 |

### 快速开始

#### 1. 安装

```bash
git clone https://github.com/EZfan/online-coverage-memory-model.git
cd online-coverage-memory-model
pip install -r requirements.txt
```

#### 2. 运行评估

```bash
# 运行 OCM 评估
python run_mlvu_ocm_eval.py
```

#### 3. 集成 OCM

```python
from lmms_eval.models import OCM_Qwen2_VL

model = OCM_Qwen2_VL(
    pretrained="Qwen/Qwen2-VL-7B-Instruct",
    ocm_max_total_tokens=2048,
    ocm_max_memory_frames=128,
    ocm_similarity_threshold=0.93,
)
```

### 许可证

![](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

*Last updated: 2026-04-06*
