# -*- coding: utf-8 -*-
"""
数据概览页面 - 数据质量评估报告

核心变化：
- 从"统计数字展示"变成"数据质量评估报告"
- 使用plotly图表替代matplotlib
- 自动生成数据洞察
- 基于 data_service.py 的实际返回值格式重构
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.components import card, divider, health_score, insight_box, badge
from src.data_service import (
    completeness_score, spectral_quality, distribution_health,
    modeling_readiness, generate_data_insights
)


def render(df: pd.DataFrame, vectors: np.ndarray, sample_ids: np.ndarray, 
           faiss_index, client, wavelengths: np.ndarray = None) -> None:
    """渲染数据概览页面"""
    
    st.title("数据概览")
    st.markdown("数据质量评估报告 — 基于完整性、光谱质量、分布健康度多维度分析")
    
    # 计算各项评分
    completeness = completeness_score(df)
    spec_quality = spectral_quality(vectors)
    dist_health = distribution_health(df)
    model_ready = modeling_readiness(df, vectors)
    
    # 综合健康度
    overall_health = round(
        completeness['overall'] * 0.25 +
        spec_quality['overall'] * 0.25 +
        dist_health['overall'] * 0.25 +
        model_ready['overall'] * 0.25
    )
    
    # ========== 顶部健康度评分 ==========
    col_h1, col_h2, col_h3 = st.columns([1, 2, 1])
    
    with col_h2:
        st.markdown("### 数据健康度综合评分", unsafe_allow_html=False)
        st.markdown(health_score(overall_health, size=140), unsafe_allow_html=True)
        
        # 评分说明
        if overall_health >= 80:
            st.success("数据质量优秀，可直接进行建模分析")
        elif overall_health >= 60:
            st.warning("数据质量良好，建议关注潜在问题后进行建模")
        else:
            st.error("数据质量问题较多，建议先进行数据清洗")
    
    # 健康度评分方法论说明
    with st.expander("评分方法论说明", expanded=False):
        st.markdown("""
        **评分构成（各占25%权重）：**
        - **完整性**：基于缺失值比例、异常值检测、数据一致性计算
        - **光谱质量**：基于方差比率的启发式质量评估、基线漂移、数值范围和方差保留评分
        - **分布健康度**：基于区域样本均衡度、含盐量分布偏度、样本量评分
        - **建模准备度**：基于样本量与特征维度的比例计算
        
        **说明：**
        - 以上评分为基于经验规则的启发式指标，用于快速筛查数据质量
        - 各指标权重为经验设定，实际情况可能需要调整
        - **非发表级标准方法**，精确评估请参考专业统计分析
        """)
    
    divider()
    
    # ========== 四大评估面板 ==========
    st.markdown("### 评估维度详情")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # 数据完整性面板
        st.markdown(card(""), unsafe_allow_html=True)
        st.markdown("**数据完整性评估**")
        
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("完整性评分", f"{completeness['overall']:.1f}")
        with c2:
            st.metric("缺失单元格", f"{completeness['missing_cells']}")
        with c3:
            st.metric("总单元格", f"{completeness['total_cells']}")
        
        # 完整性进度条
        st.progress(completeness['completeness_rate'], text=f"完整率: {completeness['completeness_rate']*100:.1f}%")
        
        # 问题提示
        if completeness['missing_cells'] > 0:
            st.warning(f"发现 {completeness['missing_cells']} 个缺失值，建议进行数据清洗")
        else:
            st.success("数据完整性良好，无缺失值")
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # 光谱质量面板
        st.markdown(card("", "margin-top: 16px;"), unsafe_allow_html=True)
        st.markdown("**光谱质量评估**")
        
        c1, c2 = st.columns(2)
        with c1:
            st.metric("光谱质量评分", f"{spec_quality['overall']:.1f}")
        with c2:
            st.metric("信噪比估算", f"{spec_quality['snr_estimate']:.1f}")
        
        # 标准差比率说明
        st.caption(f"标准差比率: {spec_quality['std_ratio']:.4f}")
        
        # 光谱质量等级
        if spec_quality['overall'] >= 80:
            st.success("光谱质量优秀")
        elif spec_quality['overall'] >= 60:
            st.warning("光谱质量一般，建议预处理")
        else:
            st.error("光谱质量问题较多")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        # 分布健康度面板
        st.markdown(card(""), unsafe_allow_html=True)
        st.markdown("**分布健康度评估**")
        
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("分布健康评分", f"{dist_health['overall']:.1f}")
        with c2:
            st.metric("偏度", f"{dist_health['skewness']:.3f}")
        with c3:
            st.metric("样本数", f"{len(df)}")
        
        st.caption(dist_health['notes'])
        
        # 含盐量分布直方图
        if 'soilEc_mScm' in df.columns:
            fig_hist = px.histogram(
                df, 
                x='soilEc_mScm',
                nbins=30,
                color_discrete_sequence=['#c87941']
            )
            fig_hist.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#2d2a26'),
                height=200,
                margin=dict(l=10, r=10, t=20, b=40),
                xaxis=dict(title="含盐量 (mS/cm)", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df'),
                yaxis=dict(title="样本数", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df'),
                showlegend=False
            )
            st.plotly_chart(fig_hist, use_container_width=True)
        else:
            st.info("当前数据未包含含盐量列，无法显示含盐量分布图")
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # 建模准备度面板
        st.markdown(card("", "margin-top: 16px;"), unsafe_allow_html=True)
        st.markdown("**建模准备度评估**")
        
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("准备度评分", f"{model_ready['overall']:.1f}")
        with c2:
            st.metric("样本/特征比", f"{model_ready['sample_to_feature_ratio']:.2f}")
        with c3:
            st.metric("样本数", f"{model_ready['n_samples']}")
        
        st.caption(f"特征维度: {model_ready['n_features']}")
        
        # 建模建议
        if model_ready['n_samples'] < 50:
            st.warning(f"样本量偏少({model_ready['n_samples']}个)，建议增加样本以提高模型泛化能力")
        elif model_ready['sample_to_feature_ratio'] < 5:
            st.warning(f"样本/特征比较低({model_ready['sample_to_feature_ratio']:.2f})，建议增加样本或进行特征选择")
        else:
            st.success("样本量充足，建模准备良好")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    divider()
    
    # ========== 自动洞察区 ==========
    st.markdown("### 自动数据洞察")
    
    insights = generate_data_insights(df, vectors)
    
    if insights:
        insight_cols = st.columns(min(len(insights), 2))
        
        for idx, insight in enumerate(insights):
            with insight_cols[idx % len(insight_cols)]:
                icon_map = {
                    'success': '✓',
                    'warning': '!',
                    'info': 'i'
                }
                icon = icon_map.get(insight['type'], '')
                
                variant_class = {
                    'success': 'border-left-color: var(--success);',
                    'warning': 'border-left-color: var(--warning);',
                    'info': 'border-left-color: var(--accent);'
                }.get(insight['type'], '')
                
                st.markdown(f'''
                <div class="insight-box" style="{variant_class}">
                    <div class="insight-title">{icon} {insight['title']}</div>
                    <div class="insight-content">{insight['content']}</div>
                </div>
                ''', unsafe_allow_html=True)
    
    divider()
    
    # ========== 详细数据表 ==========
    st.markdown("### 原始数据明细")
    
    display_cols = ['id', 'studyArea', 'admin']
    if 'soilEc_mScm' in df.columns:
        display_cols.append('soilEc_mScm')
    available_cols = [col for col in display_cols if col in df.columns]
    
    if available_cols:
        st.dataframe(
            df[available_cols].reset_index(drop=True),
            use_container_width=True,
            height=400
        )
    else:
        st.info("无可用于显示的列")
