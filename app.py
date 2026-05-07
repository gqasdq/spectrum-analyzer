# -*- coding: utf-8 -*-
"""
光谱智析 - 入口文件

页面顺序：仪表盘 → 数据查询 → 数据概览 → 光谱可视化 → 光谱预处理 → 
         光谱指纹 → 相似检索 → 光谱预测 → 知识库 → 
         数据上传 → 分析报告

运行方式: py -3 -m streamlit run app.py
"""

import streamlit as st

# 页面配置
st.set_page_config(
    page_title="光谱智析 - 土壤光谱数据分析",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 导入样式
from src.styles import apply_styles
apply_styles(st)

# 导入数据服务
from src.data_service import load_data
from src.ai_service import get_ai_client
from src.components import badge, render_sidebar_stats

# 页面映射
from src.pages import (
    dashboard, query, overview, visualization, preprocessing_page, fingerprint,
    similarity, prediction, knowledge, upload, report
)

# 页面路由 - AI查询提前，光谱指纹突出
PAGES = {
    "仪表盘": dashboard,
    "数据查询": query,
    "数据概览": overview,
    "光谱可视化": visualization,
    "光谱预处理": preprocessing_page,
    "光谱指纹": fingerprint,
    "相似检索": similarity,
    "光谱预测": prediction,
    "知识库": knowledge,
    "数据上传": upload,
    "分析报告": report,
}


# ===== 主应用 =====
def main():
    """主应用入口"""
    
    # 加载数据（从session_state读取上传路径，无上传则用默认路径）
    with st.spinner("加载光谱数据..."):
        data_path = st.session_state.get('uploaded_data_path', None)
        data = load_data(data_path)
        df = data['df']
        vectors = data['vectors']
        sample_ids = data['sample_ids']
        faiss_index = data['faiss_index']
        wavelengths = data['wavelengths']
    
    # 获取AI客户端
    client = get_ai_client()
    
    # 侧边栏
    with st.sidebar:
        st.markdown("### 光谱智析")
        st.markdown(badge("土壤光谱数据分析平台", "copper"), unsafe_allow_html=True)
        st.markdown("---")
        
        # 页面导航 — 支持从快速入口跳转，光谱指纹标记为核心创新
        page_keys = list(PAGES.keys())
        page_labels = {}
        for k in page_keys:
            if k == "光谱指纹":
                page_labels[k] = "光谱指纹 ★"
            else:
                page_labels[k] = k
        
        default_index = 0
        
        # 如果有快速入口设置的页面，定位到该选项
        if 'page' in st.session_state and st.session_state['page'] in page_keys:
            default_index = page_keys.index(st.session_state['page'])
            del st.session_state['page']
        
        selected_label = st.radio(
            "功能导航", 
            list(page_labels.values()),
            index=default_index,
            label_visibility="collapsed"
        )
        
        # 从label反查实际page key
        page = selected_label.replace(" ★", "")
        
        st.markdown("---")
        st.markdown("**数据概览**")
        render_sidebar_stats(df, vectors.shape[1])
    
    # 渲染页面
    page_module = PAGES.get(page)
    if page_module and hasattr(page_module, 'render'):
        page_module.render(df, vectors, sample_ids, faiss_index, client, wavelengths)


if __name__ == "__main__":
    main()
