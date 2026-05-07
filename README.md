\# 光谱智析 - AI驱动的土壤光谱数据分析平台



> 将传统GIS光谱数据库系统，用AI技术重构为智能Web应用

> Python + 通义千问 + FAISS + Streamlit



\---



\## 项目简介



光谱智析是一个基于AI大模型的土壤可见-近红外光谱数据分析平台，支持自然语言查询、光谱相似检索、智能分析报告生成等功能。将传统GIS领域的光谱数据与大模型能力结合，实现了从手动查询到AI对话的升级。



\## 核心功能



\- AI智能问答：用中文提问，AI自动查询数据并给出专业分析

\- 光谱相似检索：基于FAISS向量检索，找到光谱特征最相似的样本

\- 智能分析报告：一键生成专业分析报告，支持导出

\- 数据总览：地区分布、含盐量统计等可视化图表

\- 光谱可视化：多样本光谱曲线对比展示



\## 技术栈



\- Web框架：Streamlit

\- 大模型：通义千问 API (Qwen)

\- 向量检索：FAISS

\- 数据处理：Pandas + NumPy

\- 可视化：Matplotlib



\## 快速开始



1\. 克隆项目并安装依赖：

pip install -r requirements.txt



2\. 配置API Key（阿里云百炼平台获取）：

$env:DASHSCOPE\_API\_KEY="sk-你的key"



3\. 运行：

streamlit run app.py



\## 项目结构



spectrum-analyzer/

├── app.py

├── requirements.txt

├── .gitignore

├── README.md

├── data/

│   └── sample\_data.csv

└── docs/

&#x20;   └── screenshots/



\## License



MIT

