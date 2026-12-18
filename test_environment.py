import torch
import torchvision
import numpy
import sklearn
import xgboost
import streamlit

print("=" * 45)
print("SILENT FAILURE DETECTOR")
print("ENVIRONMENT VERIFICATION")
print("=" * 45)

print("Python environment: SUCCESS")
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("NumPy:", numpy.__version__)
print("Scikit-learn:", sklearn.__version__)
print("XGBoost:", xgboost.__version__)
print("Streamlit:", streamlit.__version__)

print("CUDA Available:", torch.cuda.is_available())

print("\nAll libraries imported successfully!")
print("=" * 45)