# 光谱智析

土壤可见-近红外光谱数据分析平台

![光谱智析界面](docs/dashboard.png)

## 项目简介

光谱智析是一个基于Python的土壤光谱数据分析平台，提供光谱数据管理、预处理、机器学习建模和数据查询等功能。

## 核心功能

| 功能 | 描述 |
|------|------|
| 数据查询 | 基于关键词规则提取本地数据，结合AI生成解释性回答 |
| 相似检索 | 基于FAISS向量检索，快速找到光谱特征相似的样本 |
| 分析报告 | 生成专业分析报告，支持Markdown/纯文本导出 |
| 光谱预处理 | 8种预处理方法（SNV、MSC、导数、SG平滑等） |
| 光谱预测 | PLSR、RF、SVR、GBR等多种机器学习模型，支持交叉验证 |
| 光谱指纹 | 极坐标光谱可视化，便于直觉化比较样本差异 |
| 数据上传 | 支持自定义CSV数据上传，自动解析建索引 |
| 数据概览 | 数据质量评估报告（完整性、光谱质量、分布健康度） |

<div align="center">
<img src="docs/fingerprint.png" width="400" alt="光谱指纹图">
<p>极坐标光谱指纹 — 不同盐渍化等级呈现不同形态</p>
</div>

## 功能边界说明

- **数据查询**：基于关键词规则提取数据，非语义级结构化查询
- **健康度评分**：启发式指标，用于快速筛查数据质量，非发表级标准方法
- **光谱指纹**：一种可视化方法，显示归一化半径而非原始反射率值
- **AI功能**：需要设置 `DASHSCOPE_API_KEY` 环境变量，无API Key时部分功能降级

## 技术架构

```mermaid
graph TB
    subgraph "数据层"
        CSV[CSV数据文件]
        FAISS[FAISS向量索引]
    end
    
    subgraph "服务层"
        PRE[预处理模块]
        MODEL[模型服务]
        AI[AI服务]
    end
    
    subgraph "应用层"
        APP[Streamlit应用]
        PAGE[11个功能页面]
    end
    
    CSV --> PRE
    CSV --> MODEL
    CSV --> FAISS
    AI --> PAGE
    PRE --> PAGE
    MODEL --> PAGE
    APP --> PAGE
```

## 技术选型说明

### 为什么选择PLSR？

偏最小二乘回归（PLSR）是光谱分析领域的经典方法，专门为高维共线性数据设计。相比普通线性回归，PLSR通过降维在保持预测能力的同时大幅减少过拟合风险。

### 为什么选择FAISS？

FAISS是Facebook开源的向量检索库，在百万级向量检索中性能优异。本项目使用L2距离的Flat索引，适合光谱向量的相似性度量。

### 为什么需要预处理？

原始光谱数据常受仪器噪声、样品颗粒不均、装填密度差异等因素影响。预处理可以消除这些干扰，突出化学吸收特征，提高模型预测精度。

## 安装部署

### 环境要求

- Python 3.10+
- 4GB+ RAM

### 安装步骤

```bash
# 克隆项目
git clone https://github.com/gqasdq/spectrum-analyzer.git
cd spectrum-analyzer

# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/macOS
# 或 venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt

# 配置API Key（用于AI功能，可选）
export DASHSCOPE_API_KEY="your-api-key"  # Linux/macOS
set DASHSCOPE_API_KEY=your-api-key       # Windows
```

### 启动应用

```bash
# 标准启动
streamlit run app.py

# 指定端口
streamlit run app.py --server.port 8501
```

### 数据准备

默认使用 `data/soil_data.csv` 作为示例数据。数据格式要求：

```csv
id,values,wavelengths,studyArea,admin,soilEc_mScm
S001,0.123;0.145;0.167;...,350;351;352;...1075,黄河三角洲,山东省,3.5
```

- **必需列**：`id`, `values`（分号分隔的光谱值）
- **可选列**：`wavelengths`, `studyArea`, `admin`, `soilEc_mScm`

> **波长范围说明**：当前版本假定光谱波长范围为 350–1075nm（可见-近红外，VNIR）。光谱指纹、峰值检测等可视化功能基于此区间设计。若您的数据使用其他波长区间（如 SWIR 1000–2500nm），部分图表标注可能不准确，需自行调整。

## 数据上传

支持自定义CSV数据上传。上传后：
1. 系统验证数据格式
2. 将数据保存到 `data/uploaded_data.csv`
3. 自动重新加载数据并构建索引
4. 清除缓存，刷新应用

## 模型说明

### 支持的模型

- **PLSR**：偏最小二乘回归，适合高维共线性数据
- **RF**：随机森林回归，非线性方法
- **SVR**：支持向量回归，高维友好
- **GBR**：梯度提升回归，集成方法

### 评估指标

- R²：模型解释方差比例
- RMSE：预测误差标准差
- RPD：SD/RMSE，≥3.0为优秀
- RPIQ：IQR/RMSE，对异常值更鲁棒

## 无API Key时的功能

| 功能 | 有API Key | 无API Key |
|------|----------|-----------|
| 数据查询 | AI辅助生成解释 | 基础规则匹配 |
| 分析报告 | AI生成 | 模板生成 |
| 知识库 | AI增强 | 静态内容 |

## 项目结构

```
spectrum-analyzer/
├── app.py                 # 主入口
├── config.py              # 配置文件
├── requirements.txt       # 依赖清单
├── README.md              # 本文件
├── data/                  # 数据目录
│   └── soil_data.csv     # 示例数据
├── src/
│   ├── ai_service.py     # AI服务
│   ├── data_service.py   # 数据服务
│   ├── model_service.py  # 模型服务
│   ├── preprocessing.py   # 预处理模块
│   ├── spectral_fingerprint.py  # 光谱指纹
│   ├── components.py      # 共享UI组件
│   ├── styles.py          # 样式
│   └── pages/             # 页面模块
│       ├── dashboard.py
│       ├── query.py
│       ├── overview.py
│       ├── visualization.py
│       ├── preprocessing_page.py
│       ├── fingerprint.py
│       ├── similarity.py
│       ├── prediction.py
│       ├── knowledge.py
│       ├── upload.py
│       └── report.py
└── .github/workflows/     # CI配置
    └── test.yml
```

## 许可证

本项目基于 MIT License 开源，详见 [LICENSE](LICENSE) 文件。

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 贡献

欢迎提交 Issue 和 Pull Request。
