# -*- coding: utf-8 -*-
"""
模型服务 - 重写升级的ML pipeline

功能特性：
- K折交叉验证
- 特征重要性/VIP scores
- 学习曲线分析
- 预测置信区间（bootstrap方法）
- 正确的train/test split（Scaler仅在训练集fit）

支持模型：
- PLSR（偏最小二乘回归）
- RF（随机森林回归）
- SVR（支持向量回归）
"""

import numpy as np
import pandas as pd
import os
from sklearn.model_selection import (
    train_test_split, cross_val_predict, KFold, learning_curve
)
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import joblib

from config import CACHE_DIR, DEFAULT_TEST_SIZE, DEFAULT_CV_FOLDS, MODEL_CONFIGS
from src.preprocessing import apply_preprocessing


class SpectrumPredictor:
    """
    光谱预测器 - 集成多种机器学习模型
    
    支持功能：
    - 多种预处理方法
    - K折交叉验证
    - 特征重要性分析（RF permutation importance, PLSR VIP scores）
    - 学习曲线
    - Bootstrap置信区间预测
    """
    
    def __init__(
        self, 
        target_property: str = 'soilEc_mScm',
        test_size: float = DEFAULT_TEST_SIZE,
        cv_folds: int = DEFAULT_CV_FOLDS
    ):
        """
        初始化预测器
        
        Args:
            target_property: 预测目标属性名
            test_size: 测试集比例，默认0.2
            cv_folds: 交叉验证折数，默认5
        """
        self.target_property = target_property
        self.test_size = test_size
        self.cv_folds = cv_folds
        
        # 模型存储
        self.models = {}
        self.scalers = {}
        self.metrics = {}
        self.is_trained = False
        
        # 数据存储
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.y_pred_train = {}
        self.y_pred_test = {}
        self.preprocessed_spectra = None
        self.feature_dim = None
        self.wavelengths = None
        
        # 交叉验证结果
        self.cv_results = {}
        
        # 模型配置
        self.model_configs = {
            'PLSR': {
                'class': PLSRegression,
                'params': {'n_components': MODEL_CONFIGS['PLSR']['n_components']},
                'needs_scaling': True,
                'has_vip': True
            },
            'RF': {
                'class': RandomForestRegressor,
                'params': {
                    'n_estimators': MODEL_CONFIGS['RF']['n_estimators'],
                    'max_depth': MODEL_CONFIGS['RF']['max_depth'],
                    'random_state': 42,
                    'n_jobs': -1
                },
                'needs_scaling': False,
                'has_importance': True
            },
            'SVR': {
                'class': SVR,
                'params': {
                    'kernel': MODEL_CONFIGS['SVR']['kernel'],
                    'C': MODEL_CONFIGS['SVR']['C'],
                    'epsilon': 0.1
                },
                'needs_scaling': True,
                'has_importance': False
            },
            'GBR': {
                'class': GradientBoostingRegressor,
                'params': {
                    'n_estimators': 100,
                    'max_depth': 5,
                    'learning_rate': 0.1,
                    'random_state': 42
                },
                'needs_scaling': False,
                'has_importance': True
            }
        }
    
    def prepare_data(
        self, 
        df: pd.DataFrame, 
        vectors: np.ndarray,
        wavelengths: np.ndarray = None,
        preprocessing_method: str = "原始光谱"
    ):
        """
        准备训练数据，支持预处理
        
        Args:
            df: 样本DataFrame
            vectors: 光谱向量矩阵 (N, D)
            wavelengths: 波长数组（可选）
            preprocessing_method: 预处理方法
        """
        # 保存波长信息
        self.wavelengths = wavelengths
        self.feature_dim = vectors.shape[1]
        
        # 应用预处理
        self.preprocessed_spectra = apply_preprocessing(
            vectors, 
            preprocessing_method
        )
        
        # 准备特征和标签
        X = self.preprocessed_spectra
        y = df[self.target_property].values
        
        # 数据划分：正确的顺序
        # 1. 先划分train/test（确保测试集未见）
        # 2. 仅在训练集上fit scaler
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=42
        )
        
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        
        return X_train, X_test, y_train, y_test
    
    def train_model(self, model_name: str) -> dict:
        """
        训练单个模型
        
        Args:
            model_name: 模型名称 ('PLSR', 'RF', 'SVR', 'GBR')
        
        Returns:
            训练结果字典
        """
        if self.X_train is None:
            raise ValueError("请先调用prepare_data准备数据")
        
        config = self.model_configs[model_name]
        model_class = config['class']
        params = config['params'].copy()
        
        # 标准化（仅在训练集fit）
        if config['needs_scaling']:
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(self.X_train)
            self.scalers[model_name] = scaler
        else:
            X_train_scaled = self.X_train
        
        # 训练模型
        model = model_class(**params)
        model.fit(X_train_scaled, self.y_train)
        self.models[model_name] = model
        
        # 预测（在测试集上）
        if config['needs_scaling']:
            X_test_scaled = self.scalers[model_name].transform(self.X_test)
        else:
            X_test_scaled = self.X_test
        
        self.y_pred_test[model_name] = model.predict(X_test_scaled)
        
        # 计算指标
        self.metrics[model_name] = self._calculate_metrics(
            self.y_test, 
            self.y_pred_test[model_name]
        )
        
        self.is_trained = True
        
        return {
            'model': model_name,
            'metrics': self.metrics[model_name]
        }
    
    def train_all_models(self, model_names: list = None) -> dict:
        """
        训练所有选中模型
        
        Args:
            model_names: 模型名称列表，默认全部
        
        Returns:
            训练结果字典
        """
        if model_names is None:
            model_names = ['PLSR', 'RF', 'SVR']
        
        results = {}
        for name in model_names:
            if name not in self.model_configs:
                print(f"警告: 未知模型 {name}，跳过")
                continue
            results[name] = self.train_model(name)
        
        return results
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        """
        计算评估指标
        
        Args:
            y_true: 真实值
            y_pred: 预测值
        
        Returns:
            指标字典
        """
        return {
            'R2': round(r2_score(y_true, y_pred), 4),
            'RMSE': round(np.sqrt(mean_squared_error(y_true, y_pred)), 4),
            'MAE': round(mean_absolute_error(y_true, y_pred), 4)
        }
    
    def cross_validate(self, model_name: str) -> dict:
        """
        K折交叉验证
        
        Args:
            model_name: 模型名称
        
        Returns:
            各fold的R²和RMSE，以及平均指标
        """
        if model_name not in self.model_configs:
            raise ValueError(f"未知模型: {model_name}")
        
        config = self.model_configs[model_name]
        model_class = config['class']
        params = config['params'].copy()
        
        kf = KFold(n_splits=self.cv_folds, shuffle=True, random_state=42)
        
        fold_results = []
        r2_scores = []
        rmse_scores = []
        
        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(self.X_train)):
            X_fold_train = self.X_train[train_idx]
            y_fold_train = self.y_train[train_idx]
            X_fold_val = self.X_train[val_idx]
            y_fold_val = self.y_train[val_idx]
            
            # 标准化
            if config['needs_scaling']:
                scaler = StandardScaler()
                X_fold_train = scaler.fit_transform(X_fold_train)
                X_fold_val = scaler.transform(X_fold_val)
            
            # 训练
            model = model_class(**params)
            model.fit(X_fold_train, y_fold_train)
            
            # 预测
            y_pred = model.predict(X_fold_val)
            
            r2 = r2_score(y_fold_val, y_pred)
            rmse = np.sqrt(mean_squared_error(y_fold_val, y_pred))
            
            fold_results.append({
                'fold': fold_idx + 1,
                'R2': round(r2, 4),
                'RMSE': round(rmse, 4)
            })
            r2_scores.append(r2)
            rmse_scores.append(rmse)
        
        self.cv_results[model_name] = {
            'folds': fold_results,
            'mean_R2': round(np.mean(r2_scores), 4),
            'std_R2': round(np.std(r2_scores), 4),
            'mean_RMSE': round(np.mean(rmse_scores), 4),
            'std_RMSE': round(np.std(rmse_scores), 4)
        }
        
        return self.cv_results[model_name]
    
    def get_feature_importance(self, model_name: str) -> np.ndarray:
        """
        获取特征重要性
        
        Args:
            model_name: 模型名称
        
        Returns:
            特征重要性数组 (D,)
        """
        if model_name not in self.models:
            raise ValueError(f"模型 {model_name} 未训练")
        
        model = self.models[model_name]
        
        # RF和GBR使用内置特征重要性
        if model_name in ['RF', 'GBR']:
            return model.feature_importances_
        
        # PLSR使用VIP scores
        if model_name == 'PLSR':
            return self.get_vip_scores()
        
        return None
    
    def get_vip_scores(self) -> np.ndarray:
        """
        计算PLSR的VIP (Variable Importance in Projection) scores
        
        VIP衡量每个波长对模型预测的贡献程度。
        VIP > 1 的波长被认为是重要的。
        
        Returns:
            VIP scores数组 (D,)
        """
        if 'PLSR' not in self.models:
            raise ValueError("PLSR模型未训练")
        
        model = self.models['PLSR']
        n_samples, n_features = self.X_train.shape
        n_components = model.n_components
        
        # VIP公式
        # VIP = sqrt( sum(w^2 * q^2 * ss) / sum(q^2 * ss) * p )
        # 其中w是权重，q是Y-loading，ss是解释方差
        
        weights = model.x_weights_  # (n_features, n_components)
        loadings = model.x_loadings_  # (n_features, n_components)
        y_loadings = model.y_loadings_  # (n_targets, n_components)
        
        # 计算VIP
        vip = np.zeros(n_features)
        ss = np.sum(model.x_scores_**2, axis=0)  # 每个成分解释的方差
        
        for i in range(n_components):
            for j in range(n_features):
                vip[j] += (weights[j, i]**2) * (y_loadings[0, i]**2) * ss[i]
        
        total_ss = np.sum(y_loadings[0, :]**2 * ss)
        if total_ss > 0:
            vip = np.sqrt(vip * n_components / total_ss)
        
        return vip
    
    def get_learning_curve(self, model_name: str, train_sizes: np.ndarray = None) -> dict:
        """
        计算学习曲线数据
        
        学习曲线展示模型在不同训练集大小下的性能变化，
        用于诊断过拟合或欠拟合。
        
        Args:
            model_name: 模型名称
            train_sizes: 训练样本比例数组
        
        Returns:
            学习曲线数据字典
        """
        if train_sizes is None:
            train_sizes = np.linspace(0.1, 1.0, 10)
        
        if model_name not in self.model_configs:
            raise ValueError(f"未知模型: {model_name}")
        
        config = self.model_configs[model_name]
        model_class = config['class']
        params = config['params'].copy()
        
        # 定义 scorer
        def scorer(estimator, X, y):
            y_pred = estimator.predict(X)
            return r2_score(y, y_pred)
        
        train_sizes_abs, train_scores, val_scores = learning_curve(
            model_class(**params),
            self.X_train,
            self.y_train,
            train_sizes=train_sizes,
            cv=5,
            scoring=scorer,
            n_jobs=-1
        )
        
        return {
            'train_sizes': train_sizes_abs,
            'train_scores_mean': np.mean(train_scores, axis=1),
            'train_scores_std': np.std(train_scores, axis=1),
            'val_scores_mean': np.mean(val_scores, axis=1),
            'val_scores_std': np.std(val_scores, axis=1)
        }
    
    def predict_with_interval(
        self, 
        spectrum: np.ndarray, 
        model_name: str, 
        confidence: float = 0.95,
        n_bootstrap: int = 100
    ) -> dict:
        """
        带置信区间的预测（Bootstrap方法）
        
        通过多次有放回抽样估计预测的不确定性。
        
        Args:
            spectrum: 单条光谱向量 (D,) 或 (1, D)
            model_name: 模型名称
            confidence: 置信水平，默认0.95
            n_bootstrap: Bootstrap迭代次数，默认100
        
        Returns:
            预测结果字典:
            - prediction: 点预测值
            - lower: 置信下界
            - upper: 置信上界
            - std: Bootstrap标准差
        """
        if not self.is_trained or model_name not in self.models:
            raise ValueError(f"模型 {model_name} 未训练")
        
        # 确保2D输入
        if spectrum.ndim == 1:
            spectrum = spectrum.reshape(1, -1)
        
        model = self.models[model_name]
        config = self.model_configs[model_name]
        
        # 标准化
        if config['needs_scaling']:
            X = self.scalers[model_name].transform(spectrum)
        else:
            X = spectrum
        
        # Bootstrap
        n_train = self.X_train.shape[0]
        bootstrap_preds = []
        
        for _ in range(n_bootstrap):
            # 有放回抽样
            indices = np.random.choice(n_train, size=n_train, replace=True)
            X_boot = self.X_train[indices]
            y_boot = self.y_train[indices]
            
            # 训练临时模型
            if config['needs_scaling']:
                scaler = StandardScaler()
                X_boot_scaled = scaler.fit_transform(X_boot)
                X_scaled = scaler.transform(spectrum)
            else:
                X_boot_scaled = X_boot
                X_scaled = spectrum
            
            temp_model = config['class'](**config['params'])
            temp_model.fit(X_boot_scaled, y_boot)
            bootstrap_preds.append(float(temp_model.predict(X_scaled)[0]))
        
        bootstrap_preds = np.array(bootstrap_preds)
        
        # 计算置信区间
        alpha = 1 - confidence
        lower = np.percentile(bootstrap_preds, 100 * alpha / 2)
        upper = np.percentile(bootstrap_preds, 100 * (1 - alpha / 2))
        
        return {
            'prediction': float(model.predict(X)[0]),
            'lower': float(lower),
            'upper': float(upper),
            'std': float(np.std(bootstrap_preds))
        }
    
    def predict(self, spectrum: np.ndarray, model_name: str = 'PLSR') -> float:
        """
        使用指定模型进行预测
        
        Args:
            spectrum: 光谱向量 (D,) 或 (1, D)
            model_name: 模型名称
        
        Returns:
            预测值
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        if model_name not in self.models:
            raise ValueError(f"未知模型: {model_name}")
        
        # 确保2D输入
        if spectrum.ndim == 1:
            spectrum = spectrum.reshape(1, -1)
        
        config = self.model_configs[model_name]
        
        if config['needs_scaling']:
            X = self.scalers[model_name].transform(spectrum)
        else:
            X = spectrum
        
        return float(self.models[model_name].predict(X)[0])
    
    def predict_with_all_models(self, spectrum: np.ndarray) -> dict:
        """
        使用所有模型进行预测
        
        Args:
            spectrum: 光谱向量
        
        Returns:
            预测结果字典
        """
        results = {}
        for name in self.models:
            results[name] = self.predict(spectrum, name)
        return results
    
    def get_model_metrics(self) -> pd.DataFrame:
        """
        获取所有模型的评估指标
        
        Returns:
            指标DataFrame
        """
        if not self.is_trained:
            return None
        
        records = []
        for name, metrics in self.metrics.items():
            record = {'模型': name}
            record.update(metrics)
            records.append(record)
        
        return pd.DataFrame(records)
    
    def compare_models_statistical(self) -> dict:
        """
        模型统计比较
        
        比较各模型在测试集上的性能差异。
        
        Returns:
            统计比较结果字典
        """
        if not self.is_trained:
            return {}
        
        results = {}
        model_names = list(self.models.keys())
        
        for name in model_names:
            results[name] = {
                'R2': self.metrics[name]['R2'],
                'RMSE': self.metrics[name]['RMSE'],
                'MAE': self.metrics[name]['MAE']
            }
        
        # 找出最佳模型
        best_r2_model = max(model_names, key=lambda x: self.metrics[x]['R2'])
        best_rmse_model = min(model_names, key=lambda x: self.metrics[x]['RMSE'])
        
        results['_summary'] = {
            'best_r2_model': best_r2_model,
            'best_rmse_model': best_rmse_model,
            'n_models': len(model_names)
        }
        
        return results
    
    def save_models(self, prefix: str = 'spectrum') -> None:
        """
        保存所有模型到缓存文件
        
        Args:
            prefix: 文件名前缀
        """
        os.makedirs(CACHE_DIR, exist_ok=True)
        
        for name, model in self.models.items():
            path = os.path.join(CACHE_DIR, f"{prefix}_{name}_{self.target_property}.pkl")
            joblib.dump(model, path)
        
        for name, scaler in self.scalers.items():
            path = os.path.join(CACHE_DIR, f"{prefix}_{name}_{self.target_property}_scaler.pkl")
            joblib.dump(scaler, path)
        
        # 保存元数据
        meta = {
            'target_property': self.target_property,
            'metrics': self.metrics,
            'feature_dim': self.feature_dim,
            'cv_folds': self.cv_folds,
            'test_size': self.test_size
        }
        path = os.path.join(CACHE_DIR, f"{prefix}_{self.target_property}_meta.pkl")
        joblib.dump(meta, path)
    
    def load_models(self, prefix: str = 'spectrum') -> bool:
        """
        从缓存加载模型
        
        Args:
            prefix: 文件名前缀
        
        Returns:
            是否加载成功
        """
        meta_path = os.path.join(CACHE_DIR, f"{prefix}_{self.target_property}_meta.pkl")
        
        if not os.path.exists(meta_path):
            return False
        
        try:
            meta = joblib.load(meta_path)
            self.target_property = meta['target_property']
            self.metrics = meta['metrics']
            self.feature_dim = meta['feature_dim']
            self.cv_folds = meta.get('cv_folds', DEFAULT_CV_FOLDS)
            self.test_size = meta.get('test_size', DEFAULT_TEST_SIZE)
            
            # 加载模型
            for name in ['PLSR', 'RF', 'SVR', 'GBR']:
                model_path = os.path.join(CACHE_DIR, f"{prefix}_{name}_{self.target_property}.pkl")
                if os.path.exists(model_path):
                    self.models[name] = joblib.load(model_path)
                    
                    scaler_path = os.path.join(CACHE_DIR, f"{prefix}_{name}_{self.target_property}_scaler.pkl")
                    if os.path.exists(scaler_path):
                        self.scalers[name] = joblib.load(scaler_path)
            
            self.is_trained = len(self.models) > 0
            return True
            
        except Exception as e:
            print(f"加载模型失败: {e}")
            return False

    def calculate_rpd(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        计算 RPD (Ratio of Prediction to Deviation)
        
        RPD = SD / RMSE
        土壤科学专用指标，用于评估模型预测能力：
        - RPD < 1.5: 模型不可用
        - 1.5 <= RPD < 2.0: 模型可用于粗略估计
        - 2.0 <= RPD < 2.5: 模型可接受
        - 2.5 <= RPD < 3.0: 模型良好
        - RPD >= 3.0: 模型优秀
        
        Args:
            y_true: 真实值
            y_pred: 预测值
        
        Returns:
            RPD值
        """
        sd = np.std(y_true)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        
        if rmse == 0:
            return float('inf') if sd > 0 else 0
        
        return round(sd / rmse, 3)
    
    def calculate_rpiq(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        计算 RPIQ (Ratio of Prediction to InterQuartile)
        
        RPIQ = IQR / RMSE
        使用四分位距代替标准差，对异常值更鲁棒：
        - RPIQ < 1.5: 模型不可用
        - 1.5 <= RPIQ < 2.0: 模型可用于粗略估计
        - 2.0 <= RPIQ < 2.5: 模型可接受
        - 2.5 <= RPIQ < 3.0: 模型良好
        - RPIQ >= 3.0: 模型优秀
        
        Args:
            y_true: 真实值
            y_pred: 预测值
        
        Returns:
            RPIQ值
        """
        q75 = np.percentile(y_true, 75)
        q25 = np.percentile(y_true, 25)
        iqr = q75 - q25
        
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        
        if rmse == 0:
            return float('inf') if iqr > 0 else 0
        
        return round(iqr / rmse, 3)
    
    def get_extended_metrics(self, model_name: str) -> dict:
        """
        获取扩展评估指标（包含RPD和RPIQ）
        
        Args:
            model_name: 模型名称
        
        Returns:
            包含所有指标的字典
        """
        if model_name not in self.models:
            raise ValueError(f"模型 {model_name} 未训练")
        
        y_true = self.y_test
        y_pred = self.y_pred_test[model_name]
        
        # 基础指标
        base_metrics = self.metrics[model_name].copy()
        
        # 添加RPD和RPIQ
        rpd = self.calculate_rpd(y_true, y_pred)
        rpiq = self.calculate_rpiq(y_true, y_pred)
        
        # Bootstrap置信区间
        bootstrap_results = self._bootstrap_confidence_interval(model_name)
        
        return {
            **base_metrics,
            'RPD': rpd,
            'RPIQ': rpiq,
            'CI_95_lower': bootstrap_results['ci_lower'],
            'CI_95_upper': bootstrap_results['ci_upper']
        }
    
    def _bootstrap_confidence_interval(self, model_name: str, n_bootstrap: int = 100) -> dict:
        """
        计算Bootstrap置信区间
        
        Args:
            model_name: 模型名称
            n_bootstrap: Bootstrap迭代次数
        
        Returns:
            置信区间结果
        """
        y_true = self.y_test
        model = self.models[model_name]
        config = self.model_configs[model_name]
        
        # 获取标准化后的测试数据
        if config['needs_scaling']:
            X_test = self.scalers[model_name].transform(self.X_test)
        else:
            X_test = self.X_test
        
        # Bootstrap
        n_samples = len(y_true)
        bootstrap_r2s = []
        
        for _ in range(n_bootstrap):
            indices = np.random.choice(n_samples, size=n_samples, replace=True)
            y_boot_true = y_true[indices]
            y_boot_pred = model.predict(X_test[indices])
            
            if np.std(y_boot_pred) > 0:
                r2 = r2_score(y_boot_true, y_boot_pred)
                bootstrap_r2s.append(r2)
        
        bootstrap_r2s = np.array(bootstrap_r2s)
        
        return {
            'ci_lower': round(np.percentile(bootstrap_r2s, 2.5), 4),
            'ci_upper': round(np.percentile(bootstrap_r2s, 97.5), 4),
            'std': round(np.std(bootstrap_r2s), 4)
        }
    
    def get_model_comparison_table(self) -> pd.DataFrame:
        """
        获取所有模型的对比表格（包含RPD和RPIQ）
        
        Returns:
            模型对比DataFrame
        """
        if not self.is_trained:
            return None
        
        records = []
        for name in self.models:
            metrics = self.get_extended_metrics(name)
            records.append({
                '模型': name,
                'R²': metrics['R2'],
                'RMSE': metrics['RMSE'],
                'MAE': metrics['MAE'],
                'RPD': metrics['RPD'],
                'RPIQ': metrics['RPIQ'],
                'R² 95%CI': f"[{metrics['CI_95_lower']}, {metrics['CI_95_upper']}]"
            })
        
        return pd.DataFrame(records)
    
    def get_residuals(self, model_name: str) -> np.ndarray:
        """
        获取残差数组
        
        Args:
            model_name: 模型名称
        
        Returns:
            残差数组
        """
        if model_name not in self.y_pred_test:
            raise ValueError(f"模型 {model_name} 未训练")
        
        return self.y_test - self.y_pred_test[model_name]
    
    def get_band_correlations(self, wavelengths: np.ndarray = None) -> dict:
        """
        计算每个波段与目标变量的相关系数
        
        Args:
            wavelengths: 波长数组（可选）
        
        Returns:
            相关系数数据字典
        """
        if self.preprocessed_spectra is None:
            raise ValueError("请先调用 prepare_data")
        
        correlations = []
        for i in range(self.preprocessed_spectra.shape[1]):
            corr = np.corrcoef(self.preprocessed_spectra[:, i], self.y_train)[0, 1]
            correlations.append(corr)
        
        correlations = np.array(correlations)
        
        if wavelengths is None:
            wavelengths = np.arange(len(correlations))
        
        return {
            'wavelengths': wavelengths,
            'correlations': correlations,
            'abs_correlations': np.abs(correlations)
        }
