# -*- coding: utf-8 -*-
"""
知识库页面 - 专业知识检索

适配大地色调深色主题
"""

import streamlit as st
import pandas as pd

from src.components import card, badge, divider


def render(df: pd.DataFrame, vectors: np.ndarray, sample_ids: np.ndarray, 
           faiss_index, client, wavelengths: np.ndarray = None) -> None:
    """渲染知识库页面"""
    
    st.title("知识库")
    st.markdown("土壤光谱分析与盐渍化改良专业知识")
    
    # 知识库内容
    knowledge_sections = {
        "光谱基础": [
            {
                "title": "可见-近红外光谱原理",
                "content": """可见-近红外(VIS-NIR)光谱(350-2500nm)技术在土壤分析中广泛应用。
                
**基本原理：**
- 分子振动吸收：土壤中的O-H、C-H、N-H等化学键在近红外区产生特征吸收
- 电子跃迁：铁、锰等过渡金属离子在可见区产生颜色特征
- 散射效应：颗粒大小、湿度影响光谱的散射特性

**优势：**
- 无损、快速检测
- 多组分同时分析
- 适合现场快速筛查"""
            },
            {
                "title": "土壤光谱特征波段",
                "content": """**关键波段及其化学意义：**

| 波段(nm) | 对应物质/特征 |
|----------|----------------|
| 400-500 | 铁氧化物、有机质 |
| 500-600 | 粘土矿物、氧化铁 |
| 1400-1450 | 水分O-H伸缩 |
| 1900-2000 | 水分、粘粒 |
| 2100-2200 | 蒙脱石、伊利石 |
| 2200-2300 | 高岭石、碳酸盐 |

**盐渍化相关波段：**
- 含盐量变化会影响整体光谱响应
- 可溶盐影响光谱散射特性
- 电导率与光谱反射率存在相关性"""
            }
        ],
        "预处理方法": [
            {
                "title": "SNV (标准正态变量变换)",
                "content": """**方法原理：**
$$SNV = \\frac{x - \\mu}{\\sigma}$$

其中 $\\mu$ 为单条光谱均值，$\\sigma$ 为标准差。

**适用场景：**
- 消除光谱间亮度差异
- 校正颗粒不均匀导致的光谱变异
- 常用于土壤、谷物等颗粒样品

**注意事项：**
- 每条光谱单独处理
- 不改变光谱形状，仅缩放"""
            },
            {
                "title": "MSC (多元散射校正)",
                "content": """**方法原理：**
1. 计算参考光谱（通常为平均光谱）
2. 对每条光谱与参考光谱做线性回归
3. 校正：$x_{MSC} = \\frac{x - a}{b}$

其中 a 为截距，b 为斜率。

**适用场景：**
- 样品间散射差异大
- 需要保留光谱形状特征
- 比SNV更适用于散射主导的数据"""
            },
            {
                "title": "导数光谱",
                "content": """**一阶导数：**
- 消除基线漂移
- 放大吸收峰边界
- 增强重叠峰分辨率

**二阶导数：**
- 更精确的峰位定位
- 对弱吸收更敏感
- 可识别细微光谱特征

**参数选择：**
- 窗口大小：影响平滑程度和分辨率
- 多项式阶数：2-3阶最常用"""
            }
        ],
        "建模方法": [
            {
                "title": "PLSR (偏最小二乘回归)",
                "content": """**方法特点：**
- 结合主成分分析与回归
- 特别适合高维、共线性数据
- 可同时对多个响应变量建模

**VIP Scores (变量重要性投影)：**
$$VIP_j = \\sqrt{\\frac{p \\sum_{a=1}^{A} w_{aj}^2 \\cdot SS_a}{A \\sum_{a=1}^{A} SS_a}}$$

其中 p 为变量数，A 为主成分数，$w_{aj}$ 为权重。

**VIP > 1 的波段被认为对预测最重要**"""
            },
            {
                "title": "模型评估指标",
                "content": """**常用指标：**

| 指标 | 公式/说明 | 解读 |
|------|----------|------|
| R² | 1 - SS_res/SS_tot | 模型解释方差比例 |
| RMSE | √(Σ(y-ŷ)²/n) | 预测误差标准差 |
| MAE | Σ|y-ŷ|/n | 平均绝对误差 |

**土壤科学专用指标：**

**RPD = SD/RMSE**
- ≥3.0: 优秀
- 2.5-3.0: 良好
- 2.0-2.5: 可接受
- 1.5-2.0: 粗略估计
- <1.5: 不可用

**RPIQ = IQR/RMSE**
- 使用四分位距，对异常值更鲁棒
- 解读标准同RPD"""
            }
        ],
        "盐渍化改良": [
            {
                "title": "盐渍化分级标准",
                "content": """**电导率(EC)分级（mS/cm）：**

| 分级 | EC范围 | 特征 |
|------|--------|------|
| 非盐渍化 | <2 | 无盐害 |
| 轻度盐渍化 | 2-4 | 部分植物受限 |
| 中度盐渍化 | 4-8 | 多数植物受限 |
| 重度盐渍化 | 8-16 | 仅耐盐植物 |
| 盐土 | >16 | 改良困难 |

**改良措施：**
- 灌溉淋洗：利用水分溶解并排出盐分
- 施用有机肥：改善土壤结构
- 客土改良：置换表层盐土
- 种植耐盐植物：盐地碱蓬、柽柳等"""
            },
            {
                "title": "光谱监测应用",
                "content": """**遥感监测：**
- 无人机搭载光谱传感器
- 卫星影像（Landsat、Sentinel）
- 快速绘制盐渍化分布图

**现场快速检测：**
- 便携式光谱仪
- 手机+光谱附件
- 现场即时评估

**动态监测：**
- 灌溉前后对比
- 改良效果跟踪
- 预警盐分表聚"""
            }
        ]
    }
    
    # 展示知识库
    for category, articles in knowledge_sections.items():
        st.markdown(f"### {category}")
        
        for article in articles:
            with st.expander(f"{article['title']}"):
                st.markdown(article['content'])
        
        divider()
    
    # 搜索功能
    st.markdown("### 知识搜索")
    
    search_query = st.text_input("搜索关键词", placeholder="输入搜索内容...")
    
    if search_query:
        st.markdown(f"**搜索结果：{search_query}**")
        found = False
        
        for category, articles in knowledge_sections.items():
            for article in articles:
                if search_query.lower() in article['title'].lower() or search_query.lower() in article['content'].lower():
                    st.markdown(f"**{article['title']}** ({category})")
                    st.markdown(article['content'][:300] + "...")
                    found = True
        
        if not found:
            st.info("未找到相关内容")
