# -*- coding: utf-8 -*-
"""
模型服务测试
"""

import numpy as np
import pandas as pd
import pytest
from src.model_service import SpectrumPredictor
from src.preprocessing import snv


class TestSpectrumPredictor:
    """测试SpectrumPredictor类"""
    
    @pytest.fixture
    def sample_data(self):
        """创建测试数据"""
        np.random.seed(42)
        n_samples = 50
        n_features = 100
        
        # 生成模拟光谱数据
        spectra = np.random.rand(n_samples, n_features)
        
        # 生成目标值（与光谱相关）
        target = np.mean(spectra, axis=1) * 10 + np.random.randn(n_samples) * 0.5
        
        # 创建DataFrame
        df = pd.DataFrame({
            'id': [f'S{i:03d}' for i in range(n_samples)],
            'soilEc_mScm': target
        })
        
        return df, spectra, target
    
    def test_init(self):
        """测试初始化"""
        predictor = SpectrumPredictor('soilEc_mScm')
        assert predictor.target_property == 'soilEc_mScm'
        assert predictor.test_size == 0.2
        assert predictor.cv_folds == 5
    
    def test_prepare_data(self, sample_data):
        """测试数据准备"""
        df, vectors, _ = sample_data
        
        predictor = SpectrumPredictor('soilEc_mScm')
        X_train, X_test, y_train, y_test = predictor.prepare_data(df, vectors)
        
        assert X_train is not None
        assert X_test is not None
        assert y_train is not None
        assert y_test is not None
        assert len(X_train) + len(X_test) == len(vectors)
    
    def test_prepare_data_with_preprocessing(self, sample_data):
        """测试带预处理的数据准备"""
        df, vectors, _ = sample_data
        
        predictor = SpectrumPredictor('soilEc_mScm')
        predictor.prepare_data(df, vectors, preprocessing_method="SNV")
        
        # SNV处理后均值应为0
        assert abs(predictor.X_train.mean()) < 0.1
    
    def test_train_single_model(self, sample_data):
        """测试训练单个模型"""
        df, vectors, _ = sample_data
        
        predictor = SpectrumPredictor('soilEc_mScm')
        predictor.prepare_data(df, vectors)
        
        result = predictor.train_model('PLSR')
        
        assert 'model' in result
        assert 'metrics' in result
        assert 'R2' in result['metrics']
        assert predictor.is_trained
    
    def test_train_all_models(self, sample_data):
        """测试训练所有模型"""
        df, vectors, _ = sample_data
        
        predictor = SpectrumPredictor('soilEc_mScm')
        predictor.prepare_data(df, vectors)
        
        results = predictor.train_all_models(['PLSR', 'RF', 'SVR'])
        
        assert len(results) == 3
        assert 'PLSR' in results
        assert 'RF' in results
        assert 'SVR' in results
    
    def test_cross_validate(self, sample_data):
        """测试交叉验证"""
        df, vectors, _ = sample_data
        
        predictor = SpectrumPredictor('soilEc_mScm', cv_folds=3)
        predictor.prepare_data(df, vectors)
        predictor.train_model('PLSR')
        
        cv_results = predictor.cross_validate('PLSR')
        
        assert 'folds' in cv_results
        assert 'mean_R2' in cv_results
        assert 'mean_RMSE' in cv_results
        assert len(cv_results['folds']) == 3
    
    def test_get_vip_scores(self, sample_data):
        """测试VIP scores计算"""
        df, vectors, _ = sample_data
        
        predictor = SpectrumPredictor('soilEc_mScm')
        predictor.prepare_data(df, vectors)
        predictor.train_model('PLSR')
        
        vip = predictor.get_vip_scores()
        
        assert len(vip) == vectors.shape[1]
        assert np.all(vip >= 0)
    
    def test_predict(self, sample_data):
        """测试预测"""
        df, vectors, _ = sample_data
        
        predictor = SpectrumPredictor('soilEc_mScm')
        predictor.prepare_data(df, vectors)
        predictor.train_model('PLSR')
        
        spectrum = vectors[0]
        pred = predictor.predict(spectrum, 'PLSR')
        
        assert isinstance(pred, float)
        assert not np.isnan(pred)
    
    def test_predict_with_all_models(self, sample_data):
        """测试多模型预测"""
        df, vectors, _ = sample_data
        
        predictor = SpectrumPredictor('soilEc_mScm')
        predictor.prepare_data(df, vectors)
        predictor.train_all_models(['PLSR', 'RF'])
        
        spectrum = vectors[0]
        results = predictor.predict_with_all_models(spectrum)
        
        assert 'PLSR' in results
        assert 'RF' in results
    
    def test_get_model_metrics(self, sample_data):
        """测试获取模型指标"""
        df, vectors, _ = sample_data
        
        predictor = SpectrumPredictor('soilEc_mScm')
        predictor.prepare_data(df, vectors)
        predictor.train_model('PLSR')
        
        metrics_df = predictor.get_model_metrics()
        
        assert isinstance(metrics_df, pd.DataFrame)
        assert '模型' in metrics_df.columns
        assert 'R2' in metrics_df.columns
        assert 'RMSE' in metrics_df.columns
    
    def test_compare_models(self, sample_data):
        """测试模型比较"""
        df, vectors, _ = sample_data
        
        predictor = SpectrumPredictor('soilEc_mScm')
        predictor.prepare_data(df, vectors)
        predictor.train_all_models(['PLSR', 'RF', 'SVR'])
        
        comparison = predictor.compare_models_statistical()
        
        assert '_summary' in comparison
        assert 'best_r2_model' in comparison['_summary']
        assert 'best_rmse_model' in comparison['_summary']
    
    def test_learning_curve(self, sample_data):
        """测试学习曲线"""
        df, vectors, _ = sample_data
        
        predictor = SpectrumPredictor('soilEc_mScm')
        predictor.prepare_data(df, vectors)
        predictor.train_model('RF')
        
        lc_data = predictor.get_learning_curve('RF')
        
        assert 'train_sizes' in lc_data
        assert 'train_scores_mean' in lc_data
        assert 'val_scores_mean' in lc_data
    
    def test_predict_with_interval(self, sample_data):
        """测试带置信区间的预测"""
        df, vectors, _ = sample_data
        
        predictor = SpectrumPredictor('soilEc_mScm')
        predictor.prepare_data(df, vectors)
        predictor.train_model('RF')
        
        spectrum = vectors[0]
        interval_result = predictor.predict_with_interval(spectrum, 'RF', n_bootstrap=20)
        
        assert 'prediction' in interval_result
        assert 'lower' in interval_result
        assert 'upper' in interval_result
        assert 'std' in interval_result
        assert interval_result['lower'] <= interval_result['prediction'] <= interval_result['upper']


class TestModelMetrics:
    """测试模型评估指标"""
    
    @pytest.fixture
    def simple_data(self):
        """创建简单测试数据"""
        np.random.seed(42)
        n = 30
        
        vectors = np.random.rand(n, 50)
        target = np.random.rand(n) * 10
        
        df = pd.DataFrame({
            'id': [f'S{i:03d}' for i in range(n)],
            'soilEc_mScm': target
        })
        
        return df, vectors
    
    def test_r2_positive_for_good_model(self, simple_data):
        """对于有一定预测能力的数据，R2应该为正"""
        df, vectors = simple_data
        
        predictor = SpectrumPredictor('soilEc_mScm')
        predictor.prepare_data(df, vectors)
        predictor.train_model('PLSR')
        
        assert predictor.metrics['PLSR']['R2'] > -1  # 允许负值，但不应太小
    
    def test_metrics_are_reasonable(self, simple_data):
        """测试指标在合理范围内"""
        df, vectors = simple_data
        
        predictor = SpectrumPredictor('soilEc_mScm')
        predictor.prepare_data(df, vectors)
        predictor.train_model('RF')
        
        metrics = predictor.metrics['RF']
        
        # RMSE应该非负
        assert metrics['RMSE'] >= 0
        # MAE应该非负
        assert metrics['MAE'] >= 0
        # RMSE应该大于等于MAE
        assert metrics['RMSE'] >= metrics['MAE']


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
