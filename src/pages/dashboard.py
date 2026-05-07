# -*- coding: utf-8 -*-
"""
首页仪表盘 - 数据健康度总览 + 核心创新突出
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.components import card, badge, health_score, insight_box, stat_card, divider
from src.data_service import (
    completeness_score, spectral_quality, distribution_health,
    modeling_readiness, generate_data_insights
)
from src.spectral_fingerprint import create_spectral_fingerprint, create_fingerprint_layout


def render(df: pd.DataFrame, vectors: np.ndarray, sample_ids: np.ndarray, 
           faiss_index, client, wavelengths: np.ndarray = None) -> None:
    """渲染仪表盘页面"""
    
    # 如果未传入波长数组，从数据中推断
    if wavelengths is None:
        wavelengths = np.linspace(350, 1075, vectors.shape[1])
    
    st.title("光谱智析")
    st.markdown("土壤光谱数据分析平台")
    
    # ========== 光谱指纹 — 极坐标可视化 ==========
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, rgba(200,121,65,0.08), rgba(184,146,46,0.05));
        border: 2px solid rgba(200,121,65,0.3);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 24px;
    ">
        <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 6px;">
            <span style="font-size: 18px; font-weight: 700; color: #2d2a26;">光谱指纹 — 极坐标可视化</span>
        </div>
        <div style="color: #6b6560; font-size: 14px; margin-bottom: 4px;">
            将光谱数据映射为极坐标指纹图 — 波长为角、反射率为径，每个土壤样本拥有独特的视觉签名
        </div>
        <div style="color: #9a9490; font-size: 12px;">
            相似样本产生相似指纹 · 不同盐渍化等级呈现不同形态 · 便于直觉化比较样本差异
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # 指纹预览图 — 取低/中/高含盐量各一个（若无含盐量列则取前3个）
    ec_values = df['soilEc_mScm'].values if 'soilEc_mScm' in df.columns else np.arange(len(df))
    if 'soilEc_mScm' in df.columns:
        sorted_indices = np.argsort(ec_values)
        low_idx = sorted_indices[0]
        mid_idx = sorted_indices[len(sorted_indices)//2]
        high_idx = sorted_indices[-1]
        preview_ids = [low_idx, mid_idx, high_idx]
        preview_colors = ['#6b8f71', '#d4a855', '#c87941']
        preview_labels = ['低盐', '中盐', '高盐']
        preview_names = [f"{sample_ids[i]} · {preview_labels[j]} · EC={ec_values[i]:.1f}" for j, i in enumerate(preview_ids)]
    else:
        preview_ids = list(range(min(3, len(df))))
        preview_colors = ['#c87941', '#d4a855', '#6b8f71']
        preview_labels = ['样本1', '样本2', '样本3']
        preview_names = [f"{sample_ids[i]} · {preview_labels[j]}" for j, i in enumerate(preview_ids)]
    
    fig_fp = go.Figure()
    for i, idx in enumerate(preview_ids):
        trace = create_spectral_fingerprint(
            vectors[idx],
            wavelengths,
            name=preview_names[i],
            color=preview_colors[i],
            show_trace=True
        )
        fig_fp.add_trace(trace)
    
    layout = create_fingerprint_layout(height=380)
    fig_fp.update_layout(**layout)
    
    st.plotly_chart(fig_fp, use_container_width=True)
    
    if st.button("进入光谱指纹 →", use_container_width=True, key="goto_fingerprint"):
        st.session_state['page'] = '光谱指纹'
        st.rerun()
    
    divider()
    
    # ========== 数据健康度总览 ==========
    st.markdown("### 数据健康度")
    
    completeness = completeness_score(df)
    spec_quality = spectral_quality(vectors)
    dist_health = distribution_health(df)
    model_ready = modeling_readiness(df, vectors)
    
    overall_health = round(
        completeness['overall'] * 0.25 +
        spec_quality['overall'] * 0.25 +
        dist_health['overall'] * 0.25 +
        model_ready['overall'] * 0.25
    )
    
    col1, col2, col3, col4, col5 = st.columns([1, 1, 1, 1, 1])
    
    with col1:
        st.markdown(health_score(overall_health, size=100), unsafe_allow_html=True)
        st.caption("综合评分")
    
    with col2:
        st.markdown(stat_card(
            "完整性",
            f"{completeness['overall']:.0f}",
            subtitle="缺失值/异常值"
        ), unsafe_allow_html=True)
    
    with col3:
        st.markdown(stat_card(
            "光谱质量",
            f"{spec_quality['overall']:.0f}",
            subtitle=f"SNR≈{spec_quality['snr_estimate']:.0f}"
        ), unsafe_allow_html=True)
    
    with col4:
        st.markdown(stat_card(
            "分布健康",
            f"{dist_health['overall']:.0f}",
            subtitle=f"偏度={dist_health['skewness']:.2f}"
        ), unsafe_allow_html=True)
    
    with col5:
        st.markdown(stat_card(
            "建模准备",
            f"{model_ready['overall']:.0f}",
            subtitle=f"样本/特征={model_ready['sample_to_feature_ratio']:.1f}"
        ), unsafe_allow_html=True)
    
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
    
    # ========== 快速行动 ==========
    st.markdown("### 快速行动")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**智能查询**")
        st.markdown("基于关键词规则提取数据，AI辅助生成解释")
        if st.button("数据查询", use_container_width=True, key="quick_query"):
            st.session_state['page'] = '数据查询'
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**检查数据质量**")
        st.markdown("完整的数据健康度评估报告")
        if st.button("数据概览", use_container_width=True, key="quick_overview"):
            st.session_state['page'] = '数据概览'
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**预处理建议**")
        st.markdown("智能推荐与流水线构建")
        if st.button("光谱预处理", use_container_width=True, key="quick_preprocess"):
            st.session_state['page'] = '光谱预处理'
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**快速建模**")
        st.markdown("训练模型，获取RPD/RPIQ指标")
        if st.button("光谱预测", use_container_width=True, key="quick_predict"):
            st.session_state['page'] = '光谱预测'
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
    
    divider()
    
    # ========== 数据洞察 ==========
    st.markdown("### 数据洞察")
    
    insights = generate_data_insights(df, vectors)
    
    if insights:
        top_insights = insights[:3]
        
        cols = st.columns(3)
        for idx, insight in enumerate(top_insights):
            with cols[idx % 3]:
                icon_map = {
                    'success': '[OK]',
                    'warning': '[!]',
                    'info': '[i]'
                }
                icon = icon_map.get(insight['type'], '[i]')
                
                st.markdown(f"""
                <div class="insight-box">
                    <div class="insight-title">{icon} {insight['title']}</div>
                    <div class="insight-content">{insight['content']}</div>
                </div>
                """, unsafe_allow_html=True)
    
    divider()
    
    # ========== 数据分布概览 ==========
    st.markdown("### 数据分布概览")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if 'studyArea' in df.columns:
            area_counts = df['studyArea'].value_counts()
            
            fig_pie = go.Figure(data=[go.Pie(
                labels=area_counts.index,
                values=area_counts.values,
                hole=0.4,
                marker=dict(colors=['#c87941', '#6b8f71', '#d4a855', '#c45c4a', '#8b7355'])
            )])
            
            fig_pie.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#2d2a26'),
                height=280,
                margin=dict(l=20, r=20, t=30, b=20),
                showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=-0.2)
            )
            
            st.plotly_chart(fig_pie, use_container_width=True)
    
    with col2:
        if 'soilEc_mScm' in df.columns:
            fig_hist = px.histogram(
                df,
                x='soilEc_mScm',
                nbins=30,
                color_discrete_sequence=['#c87941']
            )
            
            fig_hist.add_vline(x=2, line_dash="dash", line_color="#6b8f71", annotation_text="轻度", annotation_position="top")
            fig_hist.add_vline(x=4, line_dash="dash", line_color="#d4a855", annotation_text="中度", annotation_position="top")
            fig_hist.add_vline(x=8, line_dash="dash", line_color="#c45c4a", annotation_text="重度", annotation_position="top")
            
            fig_hist.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#2d2a26'),
                height=280,
                margin=dict(l=20, r=20, t=30, b=40),
                xaxis=dict(title="含盐量 (mS/cm)", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df'),
                yaxis=dict(title="样本数", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df'),
                showlegend=False
            )
            
            st.plotly_chart(fig_hist, use_container_width=True)
        else:
            st.info("当前数据未包含含盐量列，无法显示含盐量分布图")
