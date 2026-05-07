# -*- coding: utf-8 -*-
"""
数据上传页面 - CSV数据导入

适配大地色调深色主题
"""

import streamlit as st
import pandas as pd
import numpy as np

from src.components import card, badge, divider
from src.data_service import validate_uploaded_data


def render(df: pd.DataFrame, vectors: np.ndarray, sample_ids: np.ndarray, 
           faiss_index, client, wavelengths: np.ndarray = None) -> None:
    """渲染数据上传页面"""
    
    st.title("数据上传")
    st.markdown("上传CSV格式的土壤光谱数据")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        
        st.markdown("**数据格式要求**")
        st.markdown("""
        **必需列：**
        - `id`: 样本唯一标识
        - `values`: 光谱数据（分号分隔）
        
        **可选列：**
        - `sampleId`: 样本编号
        - `studyArea`: 研究区域
        - `admin`: 行政区划
        - `soilEc_mScm`: 含盐量(mS/cm)
        - `wavelengths`: 波长数据（分号分隔）
        """)
        
        st.markdown("**示例数据格式：**")
        st.code("""id,values,studyArea,soilEc_mScm
S001,0.123;0.145;0.167;...,黄河三角洲,3.5
S002,0.234;0.256;0.278;...,黄河三角洲,2.8""", language="csv")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        
        st.markdown("**上传文件**")
        uploaded_file = st.file_uploader(
            "选择CSV文件",
            type=['csv'],
            help="支持标准CSV格式"
        )
        
        if uploaded_file is not None:
            try:
                # 读取数据
                new_df = pd.read_csv(uploaded_file)
                
                st.markdown(f"**文件信息**")
                st.markdown(f"- 文件名: {uploaded_file.name}")
                st.markdown(f"- 行数: {len(new_df)}")
                st.markdown(f"- 列数: {len(new_df.columns)}")
                
                # 验证数据格式
                is_valid, message = validate_uploaded_data(new_df)
                
                if is_valid:
                    st.success(f"数据格式验证通过: {message}")
                    
                    # 显示预览
                    st.markdown("**数据预览（前5行）**")
                    st.dataframe(new_df.head(), use_container_width=True)
                    
                    # 确认上传
                    st.markdown("---")
                    if st.button("确认上传并替换当前数据", use_container_width=True, type="primary"):
                        # 确保data目录存在
                        import os
                        os.makedirs("data", exist_ok=True)
                        
                        # 将DataFrame写入临时文件
                        temp_path = "data/uploaded_data.csv"
                        new_df.to_csv(temp_path, index=False)
                        
                        # 保存到session_state
                        st.session_state.uploaded_df = new_df
                        st.session_state.uploaded_data_path = temp_path
                        
                        # 清除缓存以重新加载数据
                        st.cache_resource.clear()
                        
                        st.success("数据上传成功！页面将刷新以加载新数据。")
                        st.rerun()
                
                else:
                    st.error(f"数据格式验证失败: {message}")
                    
            except Exception as e:
                st.error(f"文件读取失败: {str(e)}")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # 恢复默认数据按钮
    if 'uploaded_data_path' in st.session_state and st.session_state['uploaded_data_path']:
        st.markdown('<div class="card" style="margin-top: 16px;">', unsafe_allow_html=True)
        st.markdown("**当前使用上传数据**")
        if st.button("恢复默认数据", use_container_width=True):
            del st.session_state['uploaded_data_path']
            if 'uploaded_df' in st.session_state:
                del st.session_state['uploaded_df']
            st.cache_resource.clear()
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
    
    # 批量导入说明
    st.markdown('<div class="card" style="margin-top: 24px;">', unsafe_allow_html=True)
    st.markdown("### 批量数据处理")
    
    st.markdown("""
    **数据预处理建议：**
    
    1. **缺失值处理**
       - 删除缺失率 > 20% 的样本
       - 缺失率 < 20% 可用均值/中位数填充
    
    2. **异常值检测**
       - 使用IQR方法检测
       - 结合专业知识判断
    
    3. **数据标准化**
       - 光谱数据建议进行SNV或MSC预处理
       - 含盐量根据建模需求决定是否变换
    """)
    
    st.markdown('</div>', unsafe_allow_html=True)
