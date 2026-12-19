import pandas as pd
import sklearn
import xgboost
import shap
import streamlit

df = pd.read_csv("data/ai4i2020.csv")
print("Setup OK!")
print(f"Dataset shape: {df.shape}")
print(f"Failure count: {df['Machine failure'].sum()} ({df['Machine failure'].mean()*100:.2f}%)")
print(f"sklearn: {sklearn.__version__} | xgboost: {xgboost.__version__} | shap: {shap.__version__}")
