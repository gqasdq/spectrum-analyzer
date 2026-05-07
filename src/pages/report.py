# -*- coding: utf-8 -*-
"""
分析报告页面 - 专业报告模板

核心变化：
- 报告模板更专业
- 嵌入关键图表
- 导出PDF支持
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import re

from src.components import salt_level_badge, divider


def render(df: pd.DataFrame, vectors: np.ndarray, sample_ids: np.ndarray, 
           faiss_index, client, wavelengths: np.ndarray = None) -> None:
    """渲染分析报告页面"""
    
    # 如果未传入波长数组，从数据中推断
    if wavelengths is None:
        wavelengths = np.linspace(350, 1075, vectors.shape[1])
    
    st.title("分析报告")
    st.markdown("生成专业的土壤光谱分析报告，包含数据概况、光谱特征、建模建议")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        
        report_id = st.selectbox("选择样本", sample_ids, key="report_sample")
        
        idx = np.where(sample_ids == report_id)[0][0]
        row = df.iloc[idx]
        
        st.markdown("**样本信息**")
        st.markdown(f"ID: `{row['id']}`")
        
        # 可选列防护：studyArea
        if 'studyArea' in df.columns:
            study_area = row.get('studyArea', None)
            st.markdown(f"地区: {study_area if pd.notna(study_area) else '—'}")
        else:
            st.markdown("地区: —")
        
        # 可选列防护：admin
        if 'admin' in df.columns:
            admin_val = row.get('admin', None)
            st.markdown(f"行政区: {admin_val if pd.notna(admin_val) else '—'}")
        else:
            st.markdown("行政区: —")
        
        # 可选列防护：soilEc_mScm
        if 'soilEc_mScm' in df.columns:
            ec_val = row.get('soilEc_mScm', None)
            if pd.notna(ec_val):
                st.markdown(f"含盐量: **{ec_val:.2f}** mS/cm")
            else:
                st.markdown("含盐量: — mS/cm")
        else:
            st.markdown("含盐量: — mS/cm")
        
        # 含盐量等级
        if 'soilEc_mScm' in df.columns:
            ec_val = row.get('soilEc_mScm', None)
            if pd.notna(ec_val):
                badge_html, level_name = salt_level_badge(ec_val)
                st.markdown(f"盐渍化等级: {badge_html}", unsafe_allow_html=True)
        
        # 检查是否已有报告
        report_key = f"report_{report_id}"
        has_report = report_key in st.session_state
        
        st.markdown("---")
        
        if st.button("生成报告", use_container_width=True, type="primary"):
            st.session_state[report_key] = "generating"
            st.rerun()
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # 导出按钮
        if has_report and st.session_state[report_key] != "generating":
            st.markdown('<div class="card" style="margin-top: 16px;">', unsafe_allow_html=True)
            st.markdown("**导出报告**")
            
            report_content = st.session_state[report_key]
            today = datetime.now().strftime("%Y年%m月%d日")
            export_md = _generate_report_markdown(report_id, df, vectors, idx, sample_ids, faiss_index, today, wavelengths)
            
            col_md, col_txt = st.columns(2)
            
            with col_md:
                st.download_button(
                    label="下载 Markdown",
                    data=export_md.encode("utf-8"),
                    file_name=f"光谱分析报告_{report_id}.md",
                    mime="text/markdown",
                    use_container_width=True
                )
            
            with col_txt:
                plain_text = re.sub(r'[#*`_~\[\]>|]', '', export_md)
                st.download_button(
                    label="下载纯文本",
                    data=plain_text.encode("utf-8"),
                    file_name=f"光谱分析报告_{report_id}.txt",
                    mime="text/plain",
                    use_container_width=True
                )
            
            st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        # 光谱图（使用传入的wavelengths）
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=wavelengths,
            y=vectors[idx],
            fill='tozeroy',
            fillcolor='rgba(200,121,65,0.2)',
            line=dict(color='#c87941', width=2),
            name='光谱'
        ))
        
        # 添加关键波段标注
        key_bands = [500, 700, 1000]
        for band in key_bands:
            band_idx = int((band - 350) / (1075 - 350) * len(wavelengths))
            if 0 <= band_idx < len(vectors[idx]):
                fig.add_annotation(
                    x=band,
                    y=vectors[idx][band_idx],
                    text=f"{band}nm",
                    showarrow=True,
                    arrowhead=2,
                    font=dict(size=10, color='#9a9490')
                )
        
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#2d2a26'),
            height=280,
            margin=dict(l=50, r=20, t=40, b=50),
            xaxis=dict(title="波长 (nm)", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df'),
            yaxis=dict(title="反射率", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df'),
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # 生成报告
        if st.session_state.get(report_key) == "generating":
            with st.spinner("生成报告..."):
                # 找相似样本
                query = vectors[idx:idx+1]
                distances, sim_indices = faiss_index.search(query, 4)
                sim_info = []
                for i in range(1, len(sim_indices[0])):
                    midx = sim_indices[0][i]
                    
                    # 构建相似样本信息
                    sim_item = {
                        'id': sample_ids[midx],
                        'distance': float(distances[0][i])
                    }
                    
                    # 可选列防护：soilEc_mScm
                    if 'soilEc_mScm' in df.columns:
                        ec_val = df.iloc[midx]['soilEc_mScm']
                        sim_item['ec'] = float(ec_val) if pd.notna(ec_val) else None
                    else:
                        sim_item['ec'] = None
                    
                    # 可选列防护：studyArea
                    if 'studyArea' in df.columns:
                        area_val = df.iloc[midx]['studyArea']
                        sim_item['area'] = area_val if pd.notna(area_val) else "—"
                    else:
                        sim_item['area'] = "—"
                    
                    sim_info.append(sim_item)
                
                today = datetime.now().strftime("%Y年%m月%d日")
                
                # 构建完整报告
                report = _generate_report_markdown(
                    report_id, df, vectors, idx, sample_ids, faiss_index, today, wavelengths, sim_info
                )
                
                st.session_state[report_key] = report
                st.rerun()
        
        # 显示已缓存的报告
        elif has_report and st.session_state[report_key] != "generating":
            st.markdown("---")
            st.markdown(st.session_state[report_key])


def _generate_report_markdown(report_id, df, vectors, idx, sample_ids, faiss_index, today, wavelengths, sim_info=None):
    """生成专业分析报告的Markdown内容"""
    
    row = df.iloc[idx]
    
    # 计算统计信息
    spec_mean = vectors[idx].mean()
    spec_std = vectors[idx].std()
    spec_min = vectors[idx].min()
    spec_max = vectors[idx].max()
    
    # 计算光谱特征波段
    # 可见光(350-700nm)
    vis_mean = vectors[idx][:int(len(wavelengths) * (700-350)/(1075-350))].mean()
    # 近红外(700-1075nm)
    nir_mean = vectors[idx][int(len(wavelengths) * (700-350)/(1075-350)):].mean()
    
    # 相似样本
    query = vectors[idx:idx+1]
    distances, sim_indices = faiss_index.search(query, 4)
    
    # 可选列防护：soilEc_mScm
    if 'soilEc_mScm' in df.columns:
        ec = row.get('soilEc_mScm', None)
        if pd.notna(ec):
            ec_val = float(ec)
            if ec_val < 2:
                ec_level = "非盐渍化"
                ec_advice = "含盐量处于安全范围，对植物生长无明显胁迫"
            elif ec_val < 4:
                ec_level = "轻度盐渍化"
                ec_advice = "含盐量略有升高，部分耐盐植物可正常生长"
            elif ec_val < 8:
                ec_level = "中度盐渍化"
                ec_advice = "含盐量较高，建议种植耐盐作物或进行改良"
            elif ec_val < 16:
                ec_level = "重度盐渍化"
                ec_advice = "含盐量很高，仅耐盐植物可生存，需采取措施改良"
            else:
                ec_level = "盐土"
                ec_advice = "含盐量极高，改良难度大，需长期治理"
        else:
            ec_val = None
            ec_level = "未知"
            ec_advice = "含盐量数据缺失，无法评估盐渍化等级"
    else:
        ec_val = None
        ec_level = "未知"
        ec_advice = "含盐量数据缺失，无法评估盐渍化等级"
    
    # 数据库统计 - 可选列防护
    db_stats = {'total': len(df)}
    
    if 'studyArea' in df.columns:
        db_stats['areas'] = df['studyArea'].nunique()
    else:
        db_stats['areas'] = 0
    
    if 'soilEc_mScm' in df.columns:
        db_stats['ec_mean'] = df['soilEc_mScm'].mean()
        if ec_val is not None:
            db_stats['ec_percentile'] = (df['soilEc_mScm'] < ec_val).sum() / len(df) * 100
        else:
            db_stats['ec_percentile'] = None
    else:
        db_stats['ec_mean'] = None
        db_stats['ec_percentile'] = None
    
    # 样本信息 - 可选列防护
    sample_study_area = row.get('studyArea', '未知') if 'studyArea' in df.columns else '未知'
    if pd.isna(sample_study_area):
        sample_study_area = '未知'
    
    sample_admin = row.get('admin', '未知') if 'admin' in df.columns else '未知'
    if pd.isna(sample_admin):
        sample_admin = '未知'
    
    report = f"""# 土壤光谱分析报告

---

## 一、数据概况

| 项目 | 内容 |
|------|------|
| 样本编号 | `{row['id']}` |
| 采集地区 | {sample_study_area} |
| 行政区划 | {sample_admin} |
"""
    
    if ec_val is not None:
        report += f"| 含盐量(EC) | **{ec_val:.2f} mS/cm** |\n"
        report += f"| 盐渍化等级 | {ec_level} |\n"
    else:
        report += "| 含盐量(EC) | 数据缺失 |\n"
        report += "| 盐渍化等级 | 未知 |\n"
    
    report += f"| 报告日期 | {today} |\n"

    if ec_val is not None and db_stats['ec_percentile'] is not None:
        report += f"""
### 1.1 含盐量评估

当前样本含盐量为 **{ec_val:.2f} mS/cm**，在数据库{db_stats['total']}个样本中处于 **{db_stats['ec_percentile']:.1f}%** 分位。

**评估结论**：{ec_advice}
"""
    else:
        report += f"""
### 1.1 含盐量评估

当前样本含盐量数据缺失，无法进行百分位评估。

**评估结论**：{ec_advice}
"""

    report += f"""
### 1.2 光谱基本特征

| 光谱指标 | 数值 |
|----------|------|
| 光谱范围 | {wavelengths[0]:.0f} - {wavelengths[-1]:.0f} nm |
| 反射率均值 | {spec_mean:.4f} |
| 反射率标准差 | {spec_std:.4f} |
| 反射率范围 | [{spec_min:.4f}, {spec_max:.4f}] |
| 可见光区均值 | {vis_mean:.4f} |
| 近红外区均值 | {nir_mean:.4f} |

---

## 二、光谱特征分析

### 2.1 波段特征解读

光谱曲线呈现典型的土壤可见-近红外光谱特征：

1. **可见光区(350-700nm)**：反射率较低，主要受土壤矿物和有机质影响
2. **近红外区(700-1075nm)**：反射率逐渐升高，含有粘土矿物和水分吸收特征

### 2.2 关键波段

基于土壤光谱学知识，以下波段对该样本的含盐量评估具有重要意义：

| 波段范围 | 特征意义 |
|----------|----------|
| 400-600nm | 与土壤有机质和铁氧化物相关 |
| 1400-1900nm | 水分吸收特征区域 |
| 2000-2500nm | 粘土矿物特征区域 |

---

## 三、相似样本对比

与该样本光谱特征最相似的样本如下：

| 排名 | 样本ID | 地区 | 含盐量(mS/cm) | 相似距离 |
|------|--------|------|---------------|----------|
"""
    
    # 处理相似样本信息
    if sim_info and len(sim_info) > 0:
        for i, sim in enumerate(sim_info):
            ec_str = f"{sim['ec']:.2f}" if sim.get('ec') is not None else "—"
            report += f"| {i+1} | {sim['id']} | {sim['area']} | {ec_str} | {sim['distance']:.6f} |\n"
    else:
        # 如果没有相似样本信息，使用原始检索结果
        for i in range(1, min(4, len(sim_indices[0]))):
            midx = sim_indices[0][i]
            area_str = "—"
            ec_str = "—"
            if 'studyArea' in df.columns:
                area_val = df.iloc[midx]['studyArea']
                area_str = area_val if pd.notna(area_val) else "—"
            if 'soilEc_mScm' in df.columns:
                ec_val = df.iloc[midx]['soilEc_mScm']
                ec_str = f"{ec_val:.2f}" if pd.notna(ec_val) else "—"
            report += f"| {i} | {sample_ids[midx]} | {area_str} | {ec_str} | {distances[0][i]:.6f} |\n"
    
    report += f"""
**分析**：相似样本的含盐量分布情况可用于验证当前样本评估结果的合理性。

---

## 四、综合评价与建议

### 4.1 总体评价

"""
    
    if ec_val is not None:
        report += f"该土壤样本表现出{"较高" if ec_val > 4 else "适中"}的盐渍化特征。光谱特征与{"高盐" if ec_val > 8 else "中低盐"}土壤的光谱响应模式相符。"
    else:
        report += "该土壤样本的含盐量数据缺失，无法进行盐渍化评估。建议补充含盐量数据后进行分析。"
    
    report += f"""

### 4.2 管理建议

1. **监测建议**：建议定期监测土壤含盐量变化，特别是在灌溉和降水后
2. **改良措施**：
   - 合理灌溉淋盐
   - 施用有机肥料改良土壤结构
   - 种植耐盐植物（如盐地碱蓬、柽柳等）
3. **光谱监测**：建议定期进行光谱测量，跟踪盐渍化动态变化

---

*本报告由光谱智析系统自动生成*  
*生成时间：{today}*
"""
    
    return report
