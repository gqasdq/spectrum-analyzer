# -*- coding: utf-8 -*-
"""
光谱预处理页面 - 预处理实验室

核心变化：
- 预处理流水线构建器（串联多个步骤）
- 每步后显示质量指标
- Before/After叠加图 + 差异光谱
- 智能推荐
- 每个方法旁显示LaTeX公式
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.components import card, badge, divider, empty_state, pipeline_step, insight_box
from src.preprocessing import (
    PREPROCESSING_METHODS,
    apply_preprocessing,
    get_preprocessing_params
)


def render(df: pd.DataFrame, vectors: np.ndarray, sample_ids: np.ndarray, 
           faiss_index, client, wavelengths: np.ndarray = None) -> None:
    """渲染光谱预处理页面"""
    
    # 如果未传入波长数组，从数据中推断
    if wavelengths is None:
        wavelengths = np.linspace(350, 1075, vectors.shape[1])
    
    st.title("光谱预处理")
    st.markdown("预处理实验室 — 构建流水线、可视化效果、智能推荐")
    
    # ========== 预处理方法定义 ==========
    method_info = {
        "原始光谱": {
            "formula": r"x_{orig} = x",
            "description": "未经过任何处理的光谱数据",
            "适用场景": "基线对比、初步探索"
        },
        "SNV": {
            "formula": r"x_{SNV} = \frac{x - \mu}{\sigma}",
            "description": "标准正态变量变换，消除光谱间亮度差异和散射影响",
            "适用场景": "颗粒不均匀、装填密度差异大"
        },
        "MSC": {
            "formula": r"x_{MSC} = \frac{x - a}{b}",
            "description": "多元散射校正，基于平均光谱进行线性回归校正",
            "适用场景": "样品间散射差异大但化学成分相似"
        },
        "一阶导数": {
            "formula": r"\frac{dx}{d\lambda} = \lim_{\Delta\lambda \to 0} \frac{x(\lambda + \Delta\lambda) - x(\lambda)}{\Delta\lambda}",
            "description": "消除基线漂移，放大吸收峰，增强重叠峰分辨率",
            "适用场景": "峰位检测、重叠峰分离"
        },
        "二阶导数": {
            "formula": r"\frac{d^2x}{d\lambda^2}",
            "description": "更精确的峰位和宽度信息，对弱吸收更敏感",
            "适用场景": "矿物鉴定、精细结构分析"
        },
        "SG平滑": {
            "formula": r"x_{SG} = \sum_{m=-k}^{k} c_m x_{i+m}",
            "description": "Savitzky-Golay卷积平滑，去除高频噪声",
            "适用场景": "信噪比较低、去噪预处理"
        },
        "归一化": {
            "formula": r"x_{norm} = \frac{x - x_{min}}{x_{max} - x_{min}}",
            "description": "Min-Max归一化到[0,1]范围",
            "适用场景": "需要统一量纲、比较不同样本"
        },
        "去趋势": {
            "formula": r"x_{detrend} = x - (a\lambda + b)",
            "description": "去除线性或多项式基线漂移",
            "适用场景": "基线漂移明显、长期测量数据"
        }
    }
    
    # ========== 流水线构建器 ==========
    st.markdown("### 预处理流水线构建器")
    st.caption("串联多个预处理步骤，构建完整的预处理流程")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown(card(""), unsafe_allow_html=True)
        st.markdown("**步骤配置**")
        
        # 流水线步骤列表
        if 'pipeline_steps' not in st.session_state:
            st.session_state.pipeline_steps = ["原始光谱"]
        
        # 添加步骤
        new_step = st.selectbox(
            "添加预处理步骤",
            PREPROCESSING_METHODS[1:],  # 排除原始光谱
            key="new_step_select"
        )
        
        if st.button("+ 添加到流水线", use_container_width=True):
            if new_step not in st.session_state.pipeline_steps:
                st.session_state.pipeline_steps.append(new_step)
                st.rerun()
        
        # 流水线显示
        st.markdown("**当前流水线**")
        
        for i, step in enumerate(st.session_state.pipeline_steps):
            cols = st.columns([3, 1])
            with cols[0]:
                st.markdown(pipeline_step(i + 1, step), unsafe_allow_html=True)
            with cols[1]:
                if len(st.session_state.pipeline_steps) > 1:
                    if st.button("×", key=f"remove_{i}"):
                        st.session_state.pipeline_steps.pop(i)
                        st.rerun()
        
        # 清空流水线
        if st.button("清空流水线", use_container_width=True):
            st.session_state.pipeline_steps = ["原始光谱"]
            st.rerun()
        
        st.markdown("---")
        
        # 参数调整
        st.markdown("**参数调整**")
        
        window_length = st.slider(
            "窗口大小 (window_length)",
            min_value=5,
            max_value=31,
            value=11,
            step=2,
            help="Savitzky-Golay平滑/导数的窗口大小，必须为奇数"
        )
        
        polyorder = st.slider(
            "多项式阶数 (polyorder)",
            min_value=1,
            max_value=5,
            value=2,
            help="多项式拟合阶数，必须小于窗口大小"
        )
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        # 样本选择
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**样本选择**")
        
        selected_ids = st.multiselect(
            "选择样本（最多3个）",
            sample_ids.tolist(),
            default=[sample_ids[0]] if len(sample_ids) > 0 else [],
            max_selections=3
        )
        
        if not selected_ids:
            st.warning("请至少选择一个样本")
        
        # 应用流水线
        if selected_ids:
            indices = [np.where(sample_ids == sid)[0][0] for sid in selected_ids]
            sample_vectors = vectors[indices]
            # wavelengths 已在函数开头从参数获取
            
            # 逐步应用预处理
            processed_steps = {}
            current = sample_vectors.copy()
            
            for step in st.session_state.pipeline_steps:
                if step == "原始光谱":
                    processed_steps[step] = current
                else:
                    current = apply_preprocessing(
                        current,
                        step,
                        window_length=window_length,
                        polyorder=polyorder
                    )
                    processed_steps[step] = current
            
            # 绘制流水线效果
            colors = ['#c87941', '#6b8f71', '#d4a855']
            
            fig = go.Figure()
            
            # 原始光谱
            for j, (sid, orig) in enumerate(zip(selected_ids, processed_steps["原始光谱"])):
                fig.add_trace(go.Scatter(
                    x=wavelengths,
                    y=orig,
                    mode='lines',
                    name=f'{sid} (原始)',
                    line=dict(color=colors[j % len(colors)], width=1.5, dash='dash'),
                    opacity=0.6
                ))
            
            # 处理后光谱
            for step_name, processed in processed_steps.items():
                if step_name != "原始光谱":
                    for j, (sid, proc) in enumerate(zip(selected_ids, processed)):
                        fig.add_trace(go.Scatter(
                            x=wavelengths,
                            y=proc,
                            mode='lines',
                            name=f'{sid} ({step_name})',
                            line=dict(color=colors[j % len(colors)], width=2)
                        ))
            
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#2d2a26'),
                height=400,
                margin=dict(l=50, r=20, t=40, b=50),
                xaxis=dict(title="波长 (nm)", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df'),
                yaxis=dict(title="反射率/预处理值", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df'),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=10)),
                hovermode='x unified'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        # 质量指标
        if selected_ids and len(st.session_state.pipeline_steps) > 1:
            st.markdown(card("", "margin-top: 16px;"), unsafe_allow_html=True)
            st.markdown("**流水线质量指标**")
            
            # 计算各步骤的方差保留率和SNR变化
            quality_metrics = []
            
            orig_std = np.std(sample_vectors)
            orig_snr = np.mean(sample_vectors) / (np.std(np.diff(sample_vectors, axis=1)) + 1e-10)
            
            for step_name in st.session_state.pipeline_steps:
                processed = processed_steps[step_name]
                
                # 方差保留率
                var_retention = np.var(processed) / (np.var(sample_vectors) + 1e-10) * 100
                
                # SNR变化
                snr = np.mean(processed) / (np.std(np.diff(processed, axis=1)) + 1e-10)
                snr_change = (snr / orig_snr - 1) * 100
                
                quality_metrics.append({
                    '步骤': step_name,
                    '方差保留率(%)': round(var_retention, 1),
                    'SNR变化(%)': round(snr_change, 1),
                    '均值': round(np.mean(processed), 4),
                    '标准差': round(np.std(processed), 4)
                })
            
            st.dataframe(pd.DataFrame(quality_metrics), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
    
    divider()
    
    # ========== 智能推荐 ==========
    st.markdown("### 智能预处理推荐")
    
    # 分析数据特征
    diff_std = np.std(np.diff(vectors, axis=1))
    signal_mean = np.mean(vectors)
    snr_estimate = signal_mean / (diff_std + 1e-10)
    
    # 计算基线漂移
    start_mean = np.mean(vectors[:, :10], axis=1)
    end_mean = np.mean(vectors[:, -10:], axis=1)
    drift_ratio = np.mean(np.abs(end_mean - start_mean) / (signal_mean + 1e-10))
    
    recommendations = []
    
    # 散射效应检测
    spec_std = np.std(vectors.mean(axis=1))
    if spec_std > 0.1:
        recommendations.append({
            'method': 'SNV',
            'reason': f'光谱间变异较大(SD={spec_std:.3f})，可能存在散射效应',
            'priority': 'high'
        })
        recommendations.append({
            'method': 'MSC',
            'reason': '多元散射校正可有效消除样品间散射差异',
            'priority': 'medium'
        })
    
    # 噪声检测
    if snr_estimate < 100:
        recommendations.append({
            'method': 'SG平滑',
            'reason': f'信噪比较低(SNR≈{snr_estimate:.1f})，建议平滑去噪',
            'priority': 'high'
        })
    
    # 基线漂移检测
    if drift_ratio > 0.2:
        recommendations.append({
            'method': '去趋势',
            'reason': f'检测到基线漂移(drift ratio={drift_ratio:.2f})',
            'priority': 'high'
        })
        recommendations.append({
            'method': '一阶导数',
            'reason': '导数处理可消除基线漂移并放大吸收特征',
            'priority': 'medium'
        })
    
    # 峰重叠检测（通过方差变化）
    recommendations.append({
        'method': '一阶导数',
        'reason': '导数光谱可增强重叠峰分辨率，是光谱分析的常用预处理',
        'priority': 'low'
    })
    
    # 显示推荐
    if recommendations:
        cols = st.columns(3)
        
        for idx, rec in enumerate(recommendations[:3]):
            with cols[idx % 3]:
                priority_colors = {
                    'high': 'border-left-color: var(--danger);',
                    'medium': 'border-left-color: var(--warning);',
                    'low': 'border-left-color: var(--secondary);'
                }
                priority_labels = {
                    'high': '高优先级',
                    'medium': '中优先级',
                    'low': '低优先级'
                }
                
                st.markdown(f'''
                <div class="insight-box" style="{priority_colors.get(rec['priority'], '')}">
                    <div class="insight-title">{priority_labels.get(rec['priority'], '')} - {rec['method']}</div>
                    <div class="insight-content">{rec['reason']}</div>
                </div>
                ''', unsafe_allow_html=True)
                
                if st.button(f"添加 {rec['method']}", key=f"add_rec_{idx}"):
                    if rec['method'] not in st.session_state.pipeline_steps:
                        st.session_state.pipeline_steps.append(rec['method'])
                        st.rerun()
    
    divider()
    
    # ========== 单方法对比 ==========
    st.markdown("### 单方法效果对比")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        compare_methods = st.multiselect(
            "选择对比方法",
            PREPROCESSING_METHODS,
            default=["原始光谱", "SNV", "一阶导数"]
        )
    
    with col2:
        compare_ids = st.multiselect(
            "选择样本",
            sample_ids.tolist(),
            default=[sample_ids[0]] if len(sample_ids) > 0 else [],
            max_selections=2,
            key="compare_samples"
        )
    
    if compare_methods and compare_ids:
        indices = [np.where(sample_ids == sid)[0][0] for sid in compare_ids]
        comp_vectors = vectors[indices]
        
        fig = go.Figure()
        colors = ['#c87941', '#6b8f71', '#d4a855', '#c45c4a', '#8b7355']
        
        for m_idx, method in enumerate(compare_methods):
            if method == "原始光谱":
                processed = comp_vectors
            else:
                processed = apply_preprocessing(
                    comp_vectors.copy(),
                    method,
                    window_length=window_length,
                    polyorder=polyorder
                )
            
            for j, (sid, spec) in enumerate(zip(compare_ids, processed)):
                fig.add_trace(go.Scatter(
                    x=wavelengths,
                    y=spec,
                    mode='lines',
                    name=f'{sid} - {method}',
                    line=dict(color=colors[(m_idx * 2 + j) % len(colors)], width=2)
                ))
        
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#2d2a26'),
            height=400,
            xaxis=dict(title="波长 (nm)", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df'),
            yaxis=dict(title="值", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df'),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            hovermode='x unified'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # 方法公式展示
        st.markdown("**方法说明**")
        
        cols = st.columns(len(compare_methods))
        for m_idx, method in enumerate(compare_methods):
            with cols[m_idx % len(cols)]:
                info = method_info.get(method, {})
                st.markdown(f"**{method}**")
                if info.get('formula'):
                    st.latex(info['formula'])
                if info.get('description'):
                    st.caption(info['description'])
    
    # ========== Before/After 差异光谱 ==========
    if len(st.session_state.pipeline_steps) > 1 and selected_ids:
        divider()
        st.markdown("### 差异光谱分析")
        st.caption("原始光谱与处理后光谱的差异，可用于识别噪声和基线")
        
        # 获取最后一步的处理结果
        final_method = st.session_state.pipeline_steps[-1]
        if final_method != "原始光谱":
            before = processed_steps["原始光谱"]
            after = processed_steps[final_method]
            
            diff = after - np.mean(before, axis=1, keepdims=True) * np.ones_like(after)
            
            fig_diff = go.Figure()
            
            for j, (sid, d) in enumerate(zip(selected_ids, diff)):
                fig_diff.add_trace(go.Scatter(
                    x=wavelengths,
                    y=d,
                    mode='lines',
                    name=f'{sid}',
                    line=dict(color=colors[j % len(colors)], width=2)
                ))
            
            fig_diff.add_hline(y=0, line_dash="dash", line_color="#9a9490", opacity=0.5)
            
            fig_diff.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#2d2a26'),
                height=300,
                xaxis=dict(title="波长 (nm)", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df'),
                yaxis=dict(title="差异值", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df'),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            
            st.plotly_chart(fig_diff, use_container_width=True)
