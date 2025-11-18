import joblib
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from function.model import Model  # Assuming this Model is defined elsewhere

# Load the data
data = pd.read_csv(r'C:\Users\X1 CARBON TOUCH\Desktop\maternal-health-risk-prediction\maternal-health-risk-prediction\datasets\Maternal Health Risk Data Set.csv')
X = data[['Age', 'SystolicBP', 'DiastolicBP', 'BS', 'BodyTemp', 'HeartRate']]
y = data['RiskLevel']

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Split the data into training and testing sets with stratification
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.09,
                                                     random_state=42, stratify=y_encoded)
# Create a StratifiedKFold object for cross-validation (5 folds)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Train the model using the training split
Model.fit(X_train, y_train)

# Evaluate the model on the test split
y_pred = Model.predict(X_test)
print("Accuracy Score: ", round(accuracy_score(y_test, y_pred) * 100, 2))

# Save the trained model
joblib.dump(Model, r'C:\Users\X1 CARBON TOUCH\Desktop\maternal-health-risk-prediction\maternal-health-risk-prediction\notebooks\maternal_health_risk_xgb_pipeline.joblib')

# (Optional) Pipeline configuration using GradientBoostingClassifier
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
