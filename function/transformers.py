import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class MaternalFeatureEngineering(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.epsilon = 1e-5

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        data = X.copy()
        # Ratios
        data['AgeBSRatio'] = data['Age'] / (data['BS'] + self.epsilon)
        data['AgeSystolicRatio'] = data['Age'] / (data['SystolicBP'] + self.epsilon)
        data['AgeDiastolicRatio'] = data['Age'] / (data['DiastolicBP'] + self.epsilon)
        data['AgeHeartRateRatio'] = data['Age'] / (data['HeartRate'] + self.epsilon)
        data['AgeTempRatio'] = data['Age'] / (data['BodyTemp'] + self.epsilon)
        data['BSSystolicRatio'] = data['BS'] / (data['SystolicBP'] + self.epsilon)
        data['BSDiastolicRatio'] = data['BS'] / (data['DiastolicBP'] + self.epsilon)
        data['BSHeartRateRatio'] = data['BS'] / (data['HeartRate'] + self.epsilon)
        data['BSTempRatio'] = data['BS'] / (data['BodyTemp'] + self.epsilon)
        data['SystolicDiastolicRatio'] = data['SystolicBP'] / (data['DiastolicBP'] + self.epsilon)
        data['SystolicHeartRateRatio'] = data['SystolicBP'] / (data['HeartRate'] + self.epsilon)
        data['SystolicTempRatio'] = data['SystolicBP'] / (data['BodyTemp'] + self.epsilon)
        data['DiastolicHeartRateRatio'] = data['DiastolicBP'] / (data['HeartRate'] + self.epsilon)
        data['DiastolicTempRatio'] = data['DiastolicBP'] / (data['BodyTemp'] + self.epsilon)
        data['HeartRateTempRatio'] = data['HeartRate'] / (data['BodyTemp'] + self.epsilon)
        # Products
        data['Age_BP_Product'] = data['Age'] * (data['SystolicBP'] + data['DiastolicBP'])
        data['Age_BS_Product'] = data['Age'] * data['BS']
        # Anomalies
        data['Age_Fever'] = (data['BodyTemp'] > 98.6).astype(int) * data['Age']
        data['Age_Hypertension'] = (data['SystolicBP'] > 140).astype(int) * data['Age']
        data['Age_Tachycardia'] = (data['HeartRate'] > 100).astype(int) * data['Age']
        data['BP_Product'] = data['SystolicBP'] * data['DiastolicBP']
        data['BS_HeartRate_Product'] = data['BS'] * data['HeartRate']
        data['Temp_Anomaly'] = data['BodyTemp'] - 98.6
        return data


class WoEEncoding(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.feature_bins = {
            'Age': [-np.inf, 20, 30, 40, np.inf],
            'SystolicBP': [-np.inf, 110, 130, 150, np.inf],
            'BS': [-np.inf, 7, 10, 15, np.inf],
            'BodyTemp': [-np.inf, 98, 99, 100, np.inf],
        }
        self.woe_mappings = {}

    def fit(self, X, y):
        y = pd.Series(y, name='target')
        for feature, bins in self.feature_bins.items():
            X[f'{feature}_cat'] = pd.cut(X[feature], bins=bins)
            woe_df = self._calculate_woe(X, f'{feature}_cat', y)
            self.woe_mappings[feature] = woe_df.set_index(f'{feature}_cat')['WOE'].to_dict()
        return self

    def transform(self, X):
        data = X.copy()
        for feature in self.feature_bins.keys():
            data[f'{feature}_cat'] = pd.cut(data[feature], bins=self.feature_bins[feature])
            data[f'{feature}_woe'] = data[f'{feature}_cat'].map(self.woe_mappings[feature])
            data.drop(columns=[f'{feature}_cat'], inplace=True)
        return data

    def _calculate_woe(self, data, feature_name, y):
        data['target'] = y
        grouped = data.groupby(feature_name, observed=False)['target'].value_counts().unstack(fill_value=0)
        grouped.columns = ['non_events', 'events']
        grouped['event_rate'] = grouped['events'] / grouped['events'].sum()
        grouped['non_event_rate'] = grouped['non_events'] / grouped['non_events'].sum()
        grouped['WOE'] = np.log(grouped['event_rate'] / grouped['non_event_rate'])
        return grouped.reset_index()
    

class ColumnSelector(BaseEstimator, TransformerMixin):
    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[self.columns]