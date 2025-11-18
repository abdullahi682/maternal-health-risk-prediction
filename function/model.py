from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from function.transformers import MaternalFeatureEngineering, WoEEncoding, ColumnSelector

selected_columns = [
    'Age', 'SystolicBP', 'DiastolicBP', 'BS', 'BodyTemp', 'HeartRate',
    'AgeBSRatio', 'AgeSystolicRatio', 'AgeDiastolicRatio', 'AgeHeartRateRatio', 'AgeTempRatio',
    'BSSystolicRatio', 'BSDiastolicRatio', 'BSHeartRateRatio', 'BSTempRatio',
    'SystolicDiastolicRatio', 'SystolicHeartRateRatio', 'SystolicTempRatio',
    'DiastolicHeartRateRatio', 'DiastolicTempRatio', 'HeartRateTempRatio',
    'Age_BP_Product', 'Age_BS_Product', 'Age_Fever', 'Age_Hypertension', 'Age_Tachycardia',
    'BP_Product', 'BS_HeartRate_Product', 'Temp_Anomaly'
]

# Pipeline setup using GradientBoostingClassifier with a valid criterion.
Model = Pipeline([
    ('feature_engineering', MaternalFeatureEngineering()),
    ('column_selector', ColumnSelector(selected_columns)),
    ('model', XGBClassifier(
         max_depth=8,
         n_estimators=500,
         learning_rate=0.1,
         subsample=0.8,
         colsample_bytree=0.8,
         random_state=42,
         objective='multi:softmax',
         num_class=3))
])
