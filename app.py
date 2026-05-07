"""
光谱智析 v2.0 - Streamlit Web界面
优化：流式输出 + 539维数据插值 + 分析报告 + 界面美化
运行方式: py -3 -m streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import faiss
import os
import re
import matplotlib.pyplot as plt
import matplotlib
from openai import OpenAI

# 中文字体支持
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# ===== 辅助函数 =====
def interpolate_vector(vec, target_len):
    """将向量插值到目标长度"""
    if len(vec) == target_len:
        return vec
    old_indices = np.linspace(0, 1, len(vec))
    new_indices = np.linspace(0, 1, target_len)
    return np.interp(new_indices, old_indices, vec).astype(np.float32)

def query_data_for_ai(question, df, vectors, sample_ids, faiss_index):
    """根据用户问题查询数据，返回文本上下文给AI"""
    if '相似' in question or '找' in question or '对比' in question:
        ids = re.findall(r'[A-Za-z]{1,3}_\d{1,3}', question.upper())
        if ids:
            matches = [s for s in sample_ids if s.upper() == ids[0].upper()]
            if matches:
                idx = np.where(sample_ids == matches[0])[0][0]
                query = vectors[idx:idx+1]
                distances, indices = faiss_index.search(query, 4)
                context = f"查询样本: {matches[0]}\n查询样本含盐量: {df.iloc[idx]['soilEc_mScm']} mS/cm\n查询样本地区: {df.iloc[idx]['studyArea']}\n相似样本:\n"
                for i in range(1, len(indices[0])):
                    midx = indices[0][i]
                    context += f"  - {sample_ids[midx]}: 距离={float(distances[0][i]):.6f}, 含盐量={df.iloc[midx]['soilEc_mScm']}mS/cm, 地区={df.iloc[midx]['studyArea']}\n"
                return context
    
    if '含盐量' in question or '盐' in question or 'ec' in question.lower() or '电导率' in question:
        if '大于' in question or '超过' in question or '>' in question:
            nums = re.findall(r'[\d.]+', question)
            if nums:
                threshold = float(nums[0])
                filtered = df[df['soilEc_mScm'] > threshold]
                return f"含盐量>{threshold}的样本: {len(filtered)}个（共{len(df)}条）\n{filtered[['id','studyArea','soilEc_mScm']].head(10).to_string()}"
        return f"含盐量统计: 平均={df['soilEc_mScm'].mean():.2f}, 最大={df['soilEc_mScm'].max():.2f}, 最小={df['soilEc_mScm'].min():.2f}"
    
    if '地区' in question or '区域' in question or '哪里' in question:
        return f"地区分布:\n{df['studyArea'].value_counts().to_string()}\n各地区含盐量均值:\n{df.groupby('studyArea')['soilEc_mScm'].mean().to_string()}"
    
    if '分析' in question or '报告' in question:
        ids = re.findall(r'[A-Za-z]{1,3}_\d{1,3}', question.upper())
        if ids:
            matches = [s for s in sample_ids if s.upper() == ids[0].upper()]
            if matches:
                idx = np.where(sample_ids == matches[0])[0][0]
                row = df.iloc[idx]
                return f"样本分析数据:\nID: {row['id']}\n地区: {row['studyArea']}\n行政区: {row['admin']}\n含盐量: {row['soilEc_mScm']} mS/cm\n光谱向量维度: {vectors.shape[1]}\n光谱均值: {vectors[idx].mean():.6f}\n光谱标准差: {vectors[idx].std():.6f}"
    
    return f"数据基础信息: 共{len(df)}条样本\n列: {df.columns.tolist()}\n统计:\n{df.describe().to_string()}"

# ===== 页面配置 =====
st.set_page_config(
    page_title="光谱智析 - AI光谱数据分析平台",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===== 自定义样式 =====
st.markdown("""
<style>
    .stApp { background: #f8f9fa; }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #1e3a5f 0%, #16213e 100%); }
    [data-testid="stSidebar"] * { color: #ffffff !important; }
    [data-testid="stSidebar"] .stRadio label { color: #f0f0f0 !important; font-size: 15px; }
    [data-testid="stSidebar"] .stMarkdown { color: #ffffff !important; }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color: #ffffff !important; }
    [data-testid="stSidebar"] caption { color: #d0d0d0 !important; }
    [data-testid="stSidebar"] strong { color: #ffffff !important; }
    .stMetric { background: white; border-radius: 10px; padding: 15px; box-shadow: 0 2px 6px rgba(0,0,0,0.08); }
    h1 { color: #1a1a2e; }
</style>
""", unsafe_allow_html=True)

# ===== 数据加载 =====
@st.cache_resource
def load_data():
    df = pd.read_csv("E:/桌面/2/soil_data.csv")
    def parse_values(val_str):
        return [float(x) for x in str(val_str).split(';')]
    
    all_vectors = df['values'].apply(parse_values)
    lengths = all_vectors.apply(len)
    common_len = int(lengths.mode().values[0])
    
    # 插值：把539维的数据统一到726维
    all_vectors_interp = all_vectors.apply(lambda v: interpolate_vector(np.array(v, dtype=np.float32), common_len))
    vectors = np.stack(all_vectors_interp.values)
    sample_ids = df['id'].values
    df_valid = df.reset_index(drop=True)
    
    # FAISS索引
    dimension = vectors.shape[1]
    faiss_index = faiss.IndexFlatL2(dimension)
    faiss_index.add(vectors)
    
    return df_valid, vectors, sample_ids, faiss_index

@st.cache_resource
def get_ai_client():
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        return None
    return OpenAI(api_key=api_key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")

with st.spinner("正在加载光谱数据..."):
    df, vectors, sample_ids, faiss_index = load_data()
    client = get_ai_client()

# ===== 侧边栏 =====
st.sidebar.markdown("# 🔬 光谱智析")
st.sidebar.caption("AI驱动的土壤光谱数据分析平台")
st.sidebar.markdown("---")

page = st.sidebar.radio("功能模块", ["💬 AI智能问答", "🔍 光谱相似检索", "📋 智能分析报告", "📊 数据总览", "📈 光谱可视化"])

st.sidebar.markdown("---")
st.sidebar.markdown("**数据概览**")
st.sidebar.markdown(f"- 样本总数: **{len(df)}**")
st.sidebar.markdown(f"- 向量维度: **{vectors.shape[1]}**")
st.sidebar.markdown(f"- 地区数量: **{df['studyArea'].nunique()}**")
st.sidebar.markdown(f"- 含盐量范围: **{df['soilEc_mScm'].min():.1f}~{df['soilEc_mScm'].max():.1f}**")

# ===== 页面1: AI智能问答（流式输出） =====
if page == "💬 AI智能问答":
    st.title("💬 AI智能问答")
    st.markdown("用自然语言提问，AI帮你查询和分析光谱数据")
    
    if client is None:
        st.error("⚠️ 未检测到API Key，请先设置环境变量 DASHSCOPE_API_KEY")
    else:
        if "messages" not in st.session_state:
            st.session_state.messages = []
        
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
        
        if prompt := st.chat_input("输入你的问题..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            with st.chat_message("assistant"):
                data_context = query_data_for_ai(prompt, df, vectors, sample_ids, faiss_index)
                
                system_prompt = """你是"光谱智析"系统的AI助手，专门帮助用户分析土壤可见-近红外光谱数据。
你的能力：数据查询、光谱相似性分析、含盐量分析、地区对比、分析报告生成
回答要求：
- 用中文回答，简洁专业，结构清晰
- 有数据支撑，不要编造数字
- 如果涉及光谱相似性，解释可能的原因（如成土背景、矿物组成）
- 适当给出分析建议"""
                
                try:
                    # 流式输出
                    stream = client.chat.completions.create(
                        model="qwen-plus",
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": f"用户问题: {prompt}\n\n数据查询结果:\n{data_context}"}
                        ],
                        temperature=0.7,
                        stream=True
                    )
                    
                    answer = st.write_stream(stream)
                    
                except Exception as e:
                    answer = f"AI调用失败: {e}\n\n原始数据: {data_context}"
                    st.markdown(answer)
                
                st.session_state.messages.append({"role": "assistant", "content": answer})

# ===== 页面2: 光谱相似检索 =====
elif page == "🔍 光谱相似检索":
    st.title("🔍 光谱相似检索")
    st.markdown("选择一个样本，查找光谱特征最相似的其他样本")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        selected_id = st.selectbox("选择查询样本", sample_ids)
        top_k = st.slider("返回相似样本数", 1, 10, 3)
        
        idx = np.where(sample_ids == selected_id)[0][0]
        sample_info = df.iloc[idx]
        st.markdown("**当前样本信息**")
        st.markdown(f"- ID: `{sample_info['id']}`")
        st.markdown(f"- 地区: {sample_info['studyArea']}")
        st.markdown(f"- 含盐量: **{sample_info['soilEc_mScm']}** mS/cm")
        
        if st.button("🔍 开始检索", use_container_width=True, type="primary"):
            query = vectors[idx:idx+1]
            distances, indices = faiss_index.search(query, top_k + 1)
            
            results = []
            for i in range(1, len(indices[0])):
                match_idx = indices[0][i]
                results.append({
                    "样本ID": sample_ids[match_idx],
                    "距离": round(float(distances[0][i]), 6),
                    "含盐量(mS/cm)": float(df.iloc[match_idx]['soilEc_mScm']),
                    "地区": df.iloc[match_idx]['studyArea']
                })
            
            st.session_state.sim_results = pd.DataFrame(results)
    
    with col2:
        if "sim_results" in st.session_state:
            st.markdown("**检索结果**")
            st.dataframe(st.session_state.sim_results, use_container_width=True)
            
            fig, ax = plt.subplots(figsize=(10, 5))
            idx = np.where(sample_ids == selected_id)[0][0]
            wavelengths = [float(x) for x in str(df.iloc[idx]['wavelengths']).split(';')]
            # 波长可能长度和向量不一致（插值过），用向量长度生成x轴
            if len(wavelengths) != vectors.shape[1]:
                wavelengths = np.linspace(wavelengths[0], wavelengths[-1], vectors.shape[1])
            
            ax.plot(wavelengths, vectors[idx], label=f"{selected_id}(查询)", linewidth=2.5, color='#e74c3c')
            
            colors = ['#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']
            for i, (_, row) in enumerate(st.session_state.sim_results.iterrows()):
                sim_id = row['样本ID']
                sim_idx = np.where(sample_ids == sim_id)[0][0]
                ax.plot(wavelengths, vectors[sim_idx], label=f"{sim_id}(相似度{i+1})", 
                       alpha=0.7, linestyle='--', color=colors[i % len(colors)])
            
            ax.set_xlabel("波长 (nm)", fontsize=12)
            ax.set_ylabel("反射率", fontsize=12)
            ax.set_title("光谱对比图", fontsize=14, fontweight='bold')
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
        else:
            st.info("👈 选择样本后点击检索")

# ===== 页面3: 智能分析报告 =====
elif page == "📋 智能分析报告":
    st.title("📋 智能分析报告")
    st.markdown("选择一个样本，AI自动生成专业分析报告")
    
    if client is None:
        st.error("⚠️ 未检测到API Key")
    else:
        col1, col2 = st.columns([1, 2])
        
        with col1:
            report_id = st.selectbox("选择样本", sample_ids, key="report_sample")
            
            idx = np.where(sample_ids == report_id)[0][0]
            row = df.iloc[idx]
            
            st.markdown("**样本信息**")
            st.markdown(f"- ID: `{row['id']}`")
            st.markdown(f"- 地区: {row['studyArea']}")
            st.markdown(f"- 行政区: {row['admin']}")
            st.markdown(f"- 含盐量: **{row['soilEc_mScm']}** mS/cm")
            
            # 含盐量等级判断
            ec = row['soilEc_mScm']
            if ec < 2:
                level, color = "非盐渍化", "green"
            elif ec < 4:
                level, color = "轻度盐渍化", "#f39c12"
            elif ec < 8:
                level, color = "中度盐渍化", "#e67e22"
            elif ec < 16:
                level, color = "重度盐渍化", "#e74c3c"
            else:
                level, color = "盐土", "#c0392b"
            
            st.markdown(f"- 盐渍化等级: **:{color}[{level}]**")
            
            # 检查是否已有该样本的报告
            report_key = f"report_{report_id}"
            has_report = report_key in st.session_state
            
            if st.button("📋 生成分析报告", use_container_width=True, type="primary"):
                st.session_state[report_key] = "generating"
            
            # 导出按钮（已有报告时显示）
            if has_report and st.session_state[report_key] != "generating":
                st.markdown("---")
                st.markdown("**📤 导出报告**")
                
                report_content = st.session_state[report_key]
                
                # 添加报告头
                from datetime import datetime
                today = datetime.now().strftime("%Y年%m月%d日")
                export_md = f"# 土壤光谱分析报告\n\n**样本ID:** {report_id} | **生成日期:** {today}\n\n---\n\n{report_content}"
                
                col_md, col_txt, col_pdf = st.columns(3)
                
                with col_md:
                    st.download_button(
                        label="📄 Markdown",
                        data=export_md.encode("utf-8"),
                        file_name=f"光谱分析报告_{report_id}.md",
                        mime="text/markdown",
                        use_container_width=True
                    )
                
                with col_txt:
                    # 纯文本版：去掉markdown格式符号
                    import re as _re
                    plain_text = _re.sub(r'[#*`_~\[\]>|]', '', export_md)
                    st.download_button(
                        label="📝 纯文本",
                        data=plain_text.encode("utf-8"),
                        file_name=f"光谱分析报告_{report_id}.txt",
                        mime="text/plain",
                        use_container_width=True
                    )
                
                with col_pdf:
                    # HTML格式（浏览器可直接打印为PDF）
                    html_content = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>光谱分析报告-{report_id}</title>
<style>
body {{ font-family: 'Microsoft YaHei', sans-serif; max-width: 800px; margin: 40px auto; padding: 20px; line-height: 1.8; color: #333; }}
h1 {{ color: #1a1a2e; border-bottom: 2px solid #1a1a2e; padding-bottom: 10px; }}
h2 {{ color: #2c3e50; margin-top: 30px; }}
h3 {{ color: #34495e; }}
strong {{ color: #1a1a2e; }}
code {{ background: #f4f4f4; padding: 2px 6px; border-radius: 3px; }}
hr {{ border: none; border-top: 1px solid #ddd; margin: 20px 0; }}
</style></head><body>
<p><strong>样本ID:</strong> {report_id} | <strong>生成日期:</strong> {today}</p><hr>
"""
                    # 简单Markdown转HTML
                    lines = export_md.split('\n')
                    for line in lines:
                        if line.startswith('### '):
                            html_content += f"<h3>{line[4:]}</h3>\n"
                        elif line.startswith('## '):
                            html_content += f"<h2>{line[3:]}</h2>\n"
                        elif line.startswith('# '):
                            html_content += f"<h1>{line[2:]}</h1>\n"
                        elif line.startswith('---'):
                            html_content += "<hr>\n"
                        elif line.startswith('- '):
                            html_content += f"<li>{line[2:]}</li>\n"
                        else:
                            # 处理加粗
                            line = _re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', line)
                            html_content += f"<p>{line}</p>\n"
                    html_content += "</body></html>"
                    
                    st.download_button(
                        label="🖨️ HTML(可打印PDF)",
                        data=html_content.encode("utf-8"),
                        file_name=f"光谱分析报告_{report_id}.html",
                        mime="text/html",
                        use_container_width=True
                    )
        
        with col2:
            # 光谱图
            fig, ax = plt.subplots(figsize=(10, 4))
            wavelengths_raw = [float(x) for x in str(row['wavelengths']).split(';')]
            if len(wavelengths_raw) != vectors.shape[1]:
                wavelengths_plot = np.linspace(wavelengths_raw[0], wavelengths_raw[-1], vectors.shape[1])
            else:
                wavelengths_plot = wavelengths_raw
            ax.plot(wavelengths_plot, vectors[idx], linewidth=1.5, color='#2c3e50')
            ax.fill_between(wavelengths_plot, vectors[idx], alpha=0.15, color='#3498db')
            ax.set_xlabel("波长 (nm)")
            ax.set_ylabel("反射率")
            ax.set_title(f"{report_id} 光谱曲线", fontweight='bold')
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
            
            # 生成报告
            if st.session_state.get(report_key) == "generating":
                with st.spinner("AI正在生成报告..."):
                    # 找3个相似样本
                    query = vectors[idx:idx+1]
                    distances, sim_indices = faiss_index.search(query, 4)
                    sim_info = ""
                    for i in range(1, len(sim_indices[0])):
                        midx = sim_indices[0][i]
                        sim_info += f"  - {sample_ids[midx]}: 距离={float(distances[0][i]):.6f}, 含盐量={df.iloc[midx]['soilEc_mScm']}mS/cm, 地区={df.iloc[midx]['studyArea']}\n"
                    
                    from datetime import datetime
                    today = datetime.now().strftime("%Y年%m月%d日")
                    
                    report_prompt = f"""请为以下土壤光谱样本生成一份专业分析报告，包含：
1. 样本基本信息概述
2. 含盐量评估及盐渍化等级判定
3. 光谱特征分析（基于可见-近红外波段反射率特征）
4. 相似样本对比分析
5. 综合评价与建议

重要：今天是{today}，请使用这个日期作为报告日期，不要编造其他日期。

样本数据:
- ID: {row['id']}
- 地区: {row['studyArea']}
- 行政区: {row['admin']}
- 含盐量(EC): {row['soilEc_mScm']} mS/cm
- 光谱范围: 350-1075nm, 726个波段
- 光谱均值: {vectors[idx].mean():.6f}
- 光谱标准差: {vectors[idx].std():.6f}
- 光谱最大值: {vectors[idx].max():.6f} (波段位置: {np.argmax(vectors[idx])})
- 光谱最小值: {vectors[idx].min():.6f} (波段位置: {np.argmin(vectors[idx])})

相似样本:
{sim_info}

数据库整体统计:
- 总样本数: {len(df)}
- 平均含盐量: {df['soilEc_mScm'].mean():.2f} mS/cm
- 该样本含盐量排名: 前{(df['soilEc_mScm'] > ec).sum() + 1}/{len(df)}"""
                    
                    try:
                        stream = client.chat.completions.create(
                            model="qwen-plus",
                            messages=[
                                {"role": "system", "content": f"你是土壤光谱分析专家，请生成专业、结构清晰的分析报告。今天是{today}。使用Markdown格式，适当使用加粗和列表。不要编造日期。"},
                                {"role": "user", "content": report_prompt}
                            ],
                            temperature=0.7,
                            stream=True
                        )
                        
                        report = st.write_stream(stream)
                        st.session_state[report_key] = report
                        
                    except Exception as e:
                        st.error(f"报告生成失败: {e}")
            
            # 显示已缓存的报告
            elif has_report and st.session_state[report_key] != "generating":
                st.markdown(st.session_state[report_key])

# ===== 页面4: 数据总览 =====
elif page == "📊 数据总览":
    st.title("📊 数据总览")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("样本总数", len(df))
    col2.metric("地区数", df['studyArea'].nunique())
    col3.metric("平均含盐量", f"{df['soilEc_mScm'].mean():.2f}")
    col4.metric("最高含盐量", f"{df['soilEc_mScm'].max():.2f}")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**地区样本分布**")
        area_counts = df['studyArea'].value_counts()
        fig, ax = plt.subplots()
        bars = ax.bar(area_counts.index, area_counts.values, color=['#4C72B0', '#DD8452'])
        ax.set_ylabel("样本数")
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(), 
                   f'{int(bar.get_height())}', ha='center', va='bottom', fontsize=11)
        st.pyplot(fig)
    
    with col2:
        st.markdown("**含盐量分布**")
        fig, ax = plt.subplots()
        ax.hist(df['soilEc_mScm'], bins=30, color='#55A868', edgecolor='white')
        ax.set_xlabel("含盐量 (mS/cm)")
        ax.set_ylabel("样本数")
        ax.axvline(df['soilEc_mScm'].mean(), color='red', linestyle='--', label=f'均值={df["soilEc_mScm"].mean():.1f}')
        ax.legend()
        st.pyplot(fig)
    
    st.markdown("---")
    st.markdown("**数据明细**")
    st.dataframe(df[['id', 'sampleId', 'studyArea', 'admin', 'soilEc_mScm']].reset_index(drop=True), use_container_width=True)

# ===== 页面5: 光谱可视化 =====
elif page == "📈 光谱可视化":
    st.title("📈 光谱可视化")
    
    selected_ids = st.multiselect("选择样本（最多5个）", sample_ids, default=[sample_ids[0]])
    
    if selected_ids:
        fig, ax = plt.subplots(figsize=(12, 5))
        
        colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']
        for i, sid in enumerate(selected_ids[:5]):
            idx = np.where(sample_ids == sid)[0][0]
            wavelengths_raw = [float(x) for x in str(df.iloc[idx]['wavelengths']).split(';')]
            if len(wavelengths_raw) != vectors.shape[1]:
                wavelengths_plot = np.linspace(wavelengths_raw[0], wavelengths_raw[-1], vectors.shape[1])
            else:
                wavelengths_plot = wavelengths_raw
            ax.plot(wavelengths_plot, vectors[idx], label=sid, linewidth=1.5, color=colors[i % len(colors)])
        
        ax.set_xlabel("波长 (nm)", fontsize=12)
        ax.set_ylabel("反射率", fontsize=12)
        ax.set_title("光谱曲线对比", fontsize=14, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
    else:
        st.info("请从下拉框选择样本")
