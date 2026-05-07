# -*- coding: utf-8 -*-
"""
光谱预测页面 - 模型开发环境

核心变化：
- 训练结果展示使用plotly（预测值vs真实值、交叉验证、残差分析）
- 模型分析选项卡增强（VIP scores、特征重要性、学习曲线、模型统计比较）
- 添加RPD和RPIQ等土壤科学专用指标
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.components import card, badge, salt_level_badge, divider, empty_state, insight_box
from src.model_service import SpectrumPredictor
from src.preprocessing import apply_preprocessing
from config import PREPROCESSING_METHODS


def render(df: pd.DataFrame, vectors: np.ndarray, sample_ids: np.ndarray, 
           faiss_index, client, wavelengths: np.ndarray = None) -> None:
    """渲染光谱预测页面"""
    
    # 如果未传入波长数组，从数据中推断
    if wavelengths is None:
        wavelengths = np.linspace(350, 1075, vectors.shape[1])
    
    # 缺列防护：含盐量是预测目标，必须存在
    if 'soilEc_mScm' not in df.columns:
        st.warning("当前数据未包含含盐量(soilEc_mScm)列，无法进行预测建模。请上传包含该属性的数据。")
        return
    
    st.title("光谱预测")
    st.markdown("模型开发环境 — 训练、验证、预测全流程支持")
    
    # 初始化预测器
    if 'predictor' not in st.session_state:
        st.session_state.predictor = None
        st.session_state.trained_models = []
        st.session_state.selected_preprocessing = "原始光谱"
    
    # 选项卡
    tab1, tab2, tab3, tab4 = st.tabs(["模型训练", "预测应用", "模型分析", "模型比较"])
    
    with tab1:
        _render_training_tab(df, vectors, sample_ids, wavelengths)
    
    with tab2:
        _render_prediction_tab(df, vectors, sample_ids, client, wavelengths)
    
    with tab3:
        _render_analysis_tab(df, vectors, sample_ids, wavelengths)
    
    with tab4:
        _render_comparison_tab(df, vectors, sample_ids, wavelengths)


def _render_training_tab(df, vectors, sample_ids, wavelengths):
    """训练选项卡"""
    st.markdown("### 模型训练")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown(card(""), unsafe_allow_html=True)
        
        # 预处理选择
        preprocessing = st.selectbox(
            "光谱预处理",
            PREPROCESSING_METHODS,
            index=0
        )
        st.session_state.selected_preprocessing = preprocessing
        
        # 模型选择
        st.markdown("**选择模型**")
        use_plsr = st.checkbox("PLSR（偏最小二乘回归）", value=True)
        use_rf = st.checkbox("随机森林回归", value=True)
        use_svr = st.checkbox("SVR（支持向量回归）", value=True)
        use_gbr = st.checkbox("GBR（梯度提升回归）", value=False)
        
        # PLSR参数
        pls_components = 10
        if use_plsr:
            pls_components = st.slider("PLSR 组件数", 2, 20, 10)
        
        st.markdown("---")
        
        if st.button("训练模型", use_container_width=True, type="primary"):
            model_names = []
            if use_plsr:
                model_names.append('PLSR')
            if use_rf:
                model_names.append('RF')
            if use_svr:
                model_names.append('SVR')
            if use_gbr:
                model_names.append('GBR')
            
            if not model_names:
                st.warning("请至少选择一个模型")
            else:
                with st.spinner("准备数据..."):
                    predictor = SpectrumPredictor('soilEc_mScm')
                    # wavelengths 已在 render() 中确保传入
                    predictor.prepare_data(df, vectors, wavelengths, preprocessing_method=preprocessing)
                    
                    if use_plsr:
                        predictor.model_configs['PLSR']['params']['n_components'] = pls_components
                
                with st.spinner(f"正在训练 {len(model_names)} 个模型..."):
                    predictor.train_all_models(model_names)
                    # 进行交叉验证
                    for name in model_names:
                        predictor.cross_validate(name)
                
                st.session_state.predictor = predictor
                st.session_state.trained_models = model_names
                st.success("模型训练完成")
                st.rerun()
        
        if st.button("加载缓存模型", use_container_width=True, key="load_model"):
            predictor = SpectrumPredictor('soilEc_mScm')
            if predictor.load_models():
                st.session_state.predictor = predictor
                st.session_state.trained_models = list(predictor.models.keys())
                st.success("已加载缓存模型")
                st.rerun()
            else:
                st.info("没有找到缓存模型")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        if st.session_state.predictor and st.session_state.predictor.is_trained:
            predictor = st.session_state.predictor
            
            # ========== 预测值 vs 真实值 ==========
            st.markdown(card(""), unsafe_allow_html=True)
            st.markdown("**预测值 vs 真实值**")
            
            y_true = predictor.y_test
            
            fig = go.Figure()
            
            # 1:1线
            min_val = min(y_true.min(), min(predictor.y_pred_test[m].min() for m in predictor.models))
            max_val = max(y_true.max(), max(predictor.y_pred_test[m].max() for m in predictor.models))
            
            fig.add_trace(go.Scatter(
                x=[min_val, max_val], y=[min_val, max_val],
                mode='lines',
                name='1:1 Line',
                line=dict(color='#9a9490', width=1, dash='dash')
            ))
            
            colors = {'PLSR': '#c87941', 'RF': '#6b8f71', 'SVR': '#d4a855', 'GBR': '#c45c4a'}
            
            for name in predictor.models:
                y_pred = predictor.y_pred_test[name]
                metrics = predictor.metrics[name]
                
                fig.add_trace(go.Scatter(
                    x=y_true, y=y_pred,
                    mode='markers',
                    name=f'{name} (R²={metrics["R2"]:.3f})',
                    marker=dict(
                        color=colors.get(name, '#9a9490'),
                        size=8,
                        opacity=0.7
                    ),
                    hovertemplate=f"<b>{name}</b><br>真实: %{{x:.2f}}<br>预测: %{{y:.2f}}<extra></extra>"
                ))
            
            # 添加置信区间带（简化版）
            for name in predictor.models:
                if predictor.metrics[name]['R2'] > 0.5:
                    y_pred = predictor.y_pred_test[name]
                    rmse = predictor.metrics[name]['RMSE']
                    
                    # 95%置信区间近似
                    fig.add_trace(go.Scatter(
                        x=list(y_true) + list(y_true)[::-1],
                        y=list(y_pred + 1.96*rmse) + list(y_pred - 1.96*rmse)[::-1],
                        fill='toself',
                        fillcolor='rgba(200,121,65,0.1)',
                        line=dict(color='rgba(0,0,0,0)'),
                        showlegend=False,
                        hoverinfo='skip'
                    ))
            
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#2d2a26'),
                height=400,
                margin=dict(l=50, r=20, t=40, b=50),
                xaxis=dict(title="真实值 (mS/cm)", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df'),
                yaxis=dict(title="预测值 (mS/cm)", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df'),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
                hovermode='closest'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
            # ========== 交叉验证结果 ==========
            st.markdown('<div class="card" style="margin-top: 16px;">', unsafe_allow_html=True)
            st.markdown("**交叉验证详细结果**")
            
            # 选择模型查看CV结果
            cv_model = st.selectbox("选择模型", list(predictor.cv_results.keys()) if predictor.cv_results else ['PLSR'])
            
            if cv_model in predictor.cv_results:
                cv_result = predictor.cv_results[cv_model]
                
                # CV指标
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    st.metric("平均 R²", f"{cv_result['mean_R2']:.4f}")
                with c2:
                    st.metric("R² 标准差", f"{cv_result['std_R2']:.4f}")
                with c3:
                    st.metric("平均 RMSE", f"{cv_result['mean_RMSE']:.4f}")
                with c4:
                    st.metric("RMSE 标准差", f"{cv_result['std_RMSE']:.4f}")
                
                # CV折结果箱线图
                fold_df = pd.DataFrame(cv_result['folds'])
                
                fig_cv = make_subplots(rows=1, cols=2, subplot_titles=['R² 分布', 'RMSE 分布'])
                
                fig_cv.add_trace(go.Box(
                    y=fold_df['R2'],
                    name='R²',
                    marker_color='#c87941',
                    boxmean=True
                ), row=1, col=1)
                
                fig_cv.add_trace(go.Box(
                    y=fold_df['RMSE'],
                    name='RMSE',
                    marker_color='#6b8f71',
                    boxmean=True
                ), row=1, col=2)
                
                fig_cv.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#2d2a26'),
                    height=250,
                    showlegend=False
                )
                fig_cv.update_xaxes(tickfont=dict(color='#9a9490'), gridcolor='#e8e4df')
                fig_cv.update_yaxes(tickfont=dict(color='#9a9490'), gridcolor='#e8e4df')
                
                st.plotly_chart(fig_cv, use_container_width=True)
                
                # 详细表格
                st.dataframe(fold_df, use_container_width=True)
            
            st.markdown('</div>', unsafe_allow_html=True)
            
            # ========== 残差分析 ==========
            st.markdown(card("", "margin-top: 16px;"), unsafe_allow_html=True)
            st.markdown("**残差分析**")
            
            res_model = st.selectbox("选择模型查看残差", list(predictor.models.keys()), key="res_model")
            
            residuals = predictor.get_residuals(res_model)
            y_pred = predictor.y_pred_test[res_model]
            
            fig_res = make_subplots(rows=1, cols=2, subplot_titles=['残差分布直方图', '残差 vs 预测值'])
            
            # 残差直方图
            fig_res.add_trace(go.Histogram(
                x=residuals,
                nbinsx=30,
                marker_color='#c87941',
                opacity=0.8
            ), row=1, col=1)
            
            # 残差vs预测值
            fig_res.add_trace(go.Scatter(
                x=y_pred, y=residuals,
                mode='markers',
                marker=dict(color='#6b8f71', size=8, opacity=0.7),
                hovertemplate="预测: %{x:.2f}<br>残差: %{y:.2f}<extra></extra>"
            ), row=1, col=2)
            
            # 添加零线
            fig_res.add_hline(y=0, line_dash="dash", line_color="#9a9490", row=1, col=2)
            
            fig_res.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#2d2a26'),
                height=300,
                showlegend=False
            )
            fig_res.update_xaxes(title_text="残差", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df')
            fig_res.update_xaxes(title_text="预测值 (mS/cm)", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df', row=1, col=2)
            fig_res.update_yaxes(tickfont=dict(color='#9a9490'), gridcolor='#e8e4df')
            
            st.plotly_chart(fig_res, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.markdown(card(""), unsafe_allow_html=True)
            empty_state("模型", "请先训练模型", "选择模型后点击训练按钮")
            st.markdown("""
            **模型说明：**
            - **PLSR**：光谱分析经典方法，适合高维数据，可计算VIP scores识别重要波段
            - **随机森林**：集成学习方法，能捕捉非线性关系，提供特征重要性
            - **SVR**：支持向量回归，适合小样本
            """)
            st.markdown('</div>', unsafe_allow_html=True)


def _render_prediction_tab(df, vectors, sample_ids, client, wavelengths):
    """预测应用选项卡"""
    st.markdown("### 光谱预测应用")
    
    if st.session_state.predictor is None or not st.session_state.predictor.is_trained:
        st.warning("请先在模型训练页面训练模型")
        return
    
    predictor = st.session_state.predictor
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown(card(""), unsafe_allow_html=True)
        
        selected_id = st.selectbox("选择预测样本", sample_ids.tolist(), key="predict_sample")
        
        idx = np.where(sample_ids == selected_id)[0][0]
        sample_info = df.iloc[idx]
        
        st.markdown("**样本信息**")
        st.markdown(f"样本ID: `{selected_id}`")
        if 'studyArea' in df.columns:
            st.markdown(f"地区: {sample_info['studyArea']}")
        
        true_ec = float(sample_info['soilEc_mScm'])
        st.markdown(f"**真实含盐量**: {true_ec} mS/cm")
        
        st.markdown("---")
        st.markdown("**选择模型**")
        available_models = list(predictor.models.keys())
        
        selected_model = st.radio("模型", available_models)
        
        confidence_level = st.slider("置信水平", 0.80, 0.99, 0.95, 0.01)
        
        if st.button("预测", use_container_width=True, type="primary"):
            with st.spinner("预测中..."):
                spectrum = vectors[idx]
                
                # 带置信区间的预测
                result = predictor.predict_with_interval(
                    spectrum, 
                    selected_model, 
                    confidence=confidence_level,
                    n_bootstrap=100
                )
                
                st.session_state.prediction_result = result
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        if 'prediction_result' in st.session_state:
            result = st.session_state.prediction_result
            
            st.markdown(card(""), unsafe_allow_html=True)
            st.markdown("**预测结果**")
            
            # 预测值显示
            pred_value = result['prediction']
            lower = result['lower']
            upper = result['upper']
            
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("预测值", f"{pred_value:.2f} mS/cm")
            with c2:
                st.metric("置信下界", f"{lower:.2f}")
            with c3:
                st.metric("置信上界", f"{upper:.2f}")
            
            # 误差分析
            error = abs(pred_value - true_ec)
            error_pct = error / true_ec * 100 if true_ec > 0 else 0
            
            st.success(f"预测误差: {error:.2f} mS/cm ({error_pct:.1f}%)")
            
            # 置信区间图
            fig_ci = go.Figure()
            
            fig_ci.add_trace(go.Scatter(
                x=[selected_id, selected_id],
                y=[lower, upper],
                mode='lines',
                line=dict(color='#c87941', width=10),
                name='置信区间'
            ))
            
            fig_ci.add_trace(go.Scatter(
                x=[selected_id],
                y=[pred_value],
                mode='markers',
                marker=dict(color='#c87941', size=15),
                name='预测值'
            ))
            
            fig_ci.add_trace(go.Scatter(
                x=[selected_id],
                y=[true_ec],
                mode='markers',
                marker=dict(color='#6b8f71', size=15, symbol='star'),
                name='真实值'
            ))
            
            fig_ci.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#2d2a26'),
                height=250,
                showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
                xaxis=dict(showticklabels=False),
                yaxis=dict(title="含盐量 (mS/cm)", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df')
            )
            
            st.plotly_chart(fig_ci, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.info("选择样本后点击预测按钮")
    
    # 批量预测
    divider()
    st.markdown(card(""), unsafe_allow_html=True)
    st.markdown("**批量预测**")
    
    batch_samples = st.multiselect(
        "选择多个样本进行批量预测",
        sample_ids.tolist(),
        default=sample_ids[:5].tolist() if len(sample_ids) > 5 else sample_ids.tolist()
    )
    
    if batch_samples and st.button("执行批量预测", use_container_width=True):
        predictor_batch = st.session_state.predictor
        
        results = []
        for sid in batch_samples:
            idx = np.where(sample_ids == sid)[0][0]
            spectrum = vectors[idx]
            true_val = float(df.iloc[idx]['soilEc_mScm'])
            
            pred = predictor_batch.predict(spectrum, list(predictor_batch.models.keys())[0])
            
            results.append({
                '样本ID': sid,
                '真实值': round(true_val, 2),
                '预测值': round(pred, 2),
                '误差': round(abs(pred - true_val), 2)
            })
        
        st.dataframe(pd.DataFrame(results), use_container_width=True)


def _render_analysis_tab(df, vectors, sample_ids, wavelengths):
    """模型分析选项卡"""
    st.markdown("### 模型分析")
    
    if st.session_state.predictor is None or not st.session_state.predictor.is_trained:
        st.warning("请先在模型训练页面训练模型")
        return
    
    predictor = st.session_state.predictor
    
    analysis_model = st.selectbox("选择分析模型", list(predictor.models.keys()))
    
    tabs = st.tabs(["特征重要性", "学习曲线", "模型统计"])
    
    with tabs[0]:
        st.markdown("**特征重要性分析**")
        
        if analysis_model == 'PLSR':
            # VIP Scores
            try:
                vip_scores = predictor.get_vip_scores()
                # 使用传入的 wavelengths，或以 index 作为 fallback
                vip_wl = wavelengths if wavelengths is not None else np.arange(len(vip_scores))
                
                fig_vip = go.Figure()
                
                # VIP柱状图
                fig_vip.add_trace(go.Bar(
                    x=vip_wl,
                    y=vip_scores,
                    marker_color=['#c87941' if v > 1 else '#6b8f71' for v in vip_scores],
                    name='VIP Score'
                ))
                
                # VIP=1参考线
                fig_vip.add_hline(y=1, line_dash="dash", line_color="#d4a855", 
                                  annotation_text="VIP=1 (重要阈值)")
                
                fig_vip.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#2d2a26'),
                    height=350,
                    xaxis=dict(title="波长 (nm)", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df'),
                    yaxis=dict(title="VIP Score", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df'),
                    showlegend=False
                )
                
                st.plotly_chart(fig_vip, use_container_width=True)
                st.caption("VIP > 1 的波段被认为是重要的波长变量")
                
            except Exception as e:
                st.error(f"VIP计算失败: {e}")
        
        elif analysis_model in ['RF', 'GBR']:
            # 特征重要性
            try:
                importance = predictor.get_feature_importance(analysis_model)
                # 使用传入的 wavelengths，或以 index 作为 fallback
                imp_wl = wavelengths if wavelengths is not None else np.arange(len(importance))
                
                # Top 20 波段
                top_indices = np.argsort(importance)[-20:][::-1]
                
                fig_imp = go.Figure()
                
                fig_imp.add_trace(go.Bar(
                    x=[imp_wl[i] for i in top_indices],
                    y=[importance[i] for i in top_indices],
                    marker_color='#c87941',
                    name='特征重要性'
                ))
                
                fig_imp.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#2d2a26'),
                    height=350,
                    xaxis=dict(title="波长 (nm)", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df'),
                    yaxis=dict(title="重要性", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df'),
                    showlegend=False
                )
                
                st.plotly_chart(fig_imp, use_container_width=True)
                
            except Exception as e:
                st.error(f"特征重要性计算失败: {e}")
        
        else:
            st.info("该模型不支持特征重要性分析")
    
    with tabs[1]:
        st.markdown("**学习曲线**")
        st.caption("训练集大小 vs 性能，用于判断过拟合/欠拟合")
        
        with st.spinner("计算学习曲线..."):
            lc_data = predictor.get_learning_curve(analysis_model)
        
        fig_lc = go.Figure()
        
        train_sizes = lc_data['train_sizes']
        
        fig_lc.add_trace(go.Scatter(
            x=train_sizes,
            y=lc_data['train_scores_mean'],
            mode='lines+markers',
            name='训练集得分',
            line=dict(color='#c87941'),
            error_y=dict(
                type='data',
                array=lc_data['train_scores_std'],
                visible=True,
                color='#c87941'
            )
        ))
        
        fig_lc.add_trace(go.Scatter(
            x=train_sizes,
            y=lc_data['val_scores_mean'],
            mode='lines+markers',
            name='验证集得分',
            line=dict(color='#6b8f71'),
            error_y=dict(
                type='data',
                array=lc_data['val_scores_std'],
                visible=True,
                color='#6b8f71'
            )
        ))
        
        fig_lc.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#2d2a26'),
            height=350,
            xaxis=dict(title="训练样本数", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df'),
            yaxis=dict(title="R² Score", tickfont=dict(color='#9a9490'), gridcolor='#e8e4df'),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)")
        )
        
        st.plotly_chart(fig_lc, use_container_width=True)
        
        # 诊断信息
        val_final = lc_data['val_scores_mean'][-1]
        train_final = lc_data['train_scores_mean'][-1]
        gap = train_final - val_final
        
        if gap > 0.1:
            st.warning(f"训练-验证差距较大 ({gap:.3f})，可能存在过拟合风险")
        elif val_final < 0.5:
            st.warning("验证集得分较低，模型可能欠拟合")
        else:
            st.success("学习曲线表现正常")
    
    with tabs[2]:
        st.markdown("**模型统计详情**")
        
        # 获取扩展指标
        ext_metrics = predictor.get_extended_metrics(analysis_model)
        
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("R²", f"{ext_metrics['R2']:.4f}")
            st.caption(f"95% CI: [{ext_metrics['CI_95_lower']}, {ext_metrics['CI_95_upper']}]")
        with c2:
            st.metric("RMSE", f"{ext_metrics['RMSE']:.4f}")
        with c3:
            st.metric("MAE", f"{ext_metrics['MAE']:.4f}")
        
        c4, c5 = st.columns(2)
        with c4:
            st.metric("RPD", f"{ext_metrics['RPD']:.2f}")
            # RPD评估
            rpd = ext_metrics['RPD']
            if rpd >= 3.0:
                rpd_status = "优秀"
            elif rpd >= 2.5:
                rpd_status = "良好"
            elif rpd >= 2.0:
                rpd_status = "可接受"
            elif rpd >= 1.5:
                rpd_status = "粗略估计"
            else:
                rpd_status = "不可用"
            st.caption(f"RPD评估: {rpd_status}")
        
        with c5:
            st.metric("RPIQ", f"{ext_metrics['RPIQ']:.2f}")
            rpiq = ext_metrics['RPIQ']
            if rpiq >= 3.0:
                rpiq_status = "优秀"
            elif rpiq >= 2.5:
                rpiq_status = "良好"
            elif rpiq >= 2.0:
                rpiq_status = "可接受"
            elif rpiq >= 1.5:
                rpiq_status = "粗略估计"
            else:
                rpiq_status = "不可用"
            st.caption(f"RPIQ评估: {rpiq_status}")
        
        st.markdown("""
        **RPD/RPIQ 评估标准（土壤科学专用）：**
        - ≥ 3.0: 优秀 - 模型具有优秀的预测能力
        - 2.5 ~ 3.0: 良好 - 模型预测能力良好
        - 2.0 ~ 2.5: 可接受 - 模型可用于实际应用
        - 1.5 ~ 2.0: 粗略估计 - 仅能做定性判断
        - < 1.5: 不可用 - 模型预测结果不可靠
        """)


def _render_comparison_tab(df, vectors, sample_ids, wavelengths):
    """模型比较选项卡"""
    st.markdown("### 模型性能比较")
    
    if st.session_state.predictor is None or not st.session_state.predictor.is_trained:
        st.warning("请先在模型训练页面训练模型")
        return
    
    predictor = st.session_state.predictor
    
    # 获取模型比较表
    comparison_df = predictor.get_model_comparison_table()
    
    if comparison_df is not None:
        st.markdown("**综合指标对比**")
        
        # 格式化显示
        display_df = comparison_df.copy()
        for col in ['R²', 'RMSE', 'MAE', 'RPD', 'RPIQ']:
            display_df[col] = display_df[col].apply(lambda x: f"{x:.4f}" if isinstance(x, float) else x)
        
        st.dataframe(display_df, use_container_width=True)
        
        # 雷达图对比
        st.markdown("**性能雷达图对比**")
        
        fig_radar = go.Figure()
        
        metrics_normalized = {}
        for _, row in comparison_df.iterrows():
            model_name = row['模型']
            r2_norm = row['R²'] * 100  # R²归一化到0-100
            rpd_norm = min(row['RPD'] / 3 * 100, 100) if row['RPD'] > 0 else 0  # RPD标准化
            rpiq_norm = min(row['RPIQ'] / 3 * 100, 100) if row['RPIQ'] > 0 else 0
            rmse_norm = max(0, 100 - row['RMSE'] * 20)  # RMSE反向（越小越好）
            
            metrics_normalized[model_name] = [r2_norm, rpd_norm, rpiq_norm, rmse_norm]
        
        categories = ['R² (×100)', 'RPD (÷3)', 'RPIQ (÷3)', 'RMSE (反向)']
        colors = {'PLSR': '#c87941', 'RF': '#6b8f71', 'SVR': '#d4a855', 'GBR': '#c45c4a'}
        
        for model_name, values in metrics_normalized.items():
            fig_radar.add_trace(go.Scatterpolar(
                r=values + [values[0]],
                theta=categories + [categories[0]],
                fill='toself',
                fillcolor=f'rgba({int(colors.get(model_name, "#9a9490")[1:3], 16)}, {int(colors.get(model_name, "#9a9490")[3:5], 16)}, {int(colors.get(model_name, "#9a9490")[5:7], 16)}, 0.2)',
                line=dict(color=colors.get(model_name, '#9a9490'), width=2),
                name=model_name
            ))
        
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 100], tickfont=dict(color='#9a9490')),
                angularaxis=dict(tickfont=dict(color='#9a9490'))
            ),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#2d2a26'),
            height=400,
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        
        st.plotly_chart(fig_radar, use_container_width=True)
        
        # 最佳模型推荐
        best_idx = comparison_df['R²'].idxmax()
        best_model = comparison_df.loc[best_idx, '模型']
        
        st.success(f"**推荐模型**: {best_model} (R²={comparison_df.loc[best_idx, 'R²']:.4f}, RPD={comparison_df.loc[best_idx, 'RPD']:.2f})")
