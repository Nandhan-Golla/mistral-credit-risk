# Trained Models Archive

This archive contains all trained models from the Titan model family.

## Summary

- **Total Models:** 23
- **Total Preprocessors:** 2
- **Total ONNX Models:** 2
- **Dataset:** 20,262 samples (massive dataset)
- **Training:** 250 epochs with early stopping
- **Best Model:** Titan V11 CPU (0.9848 AUC)

## Model Files

### Individual Models (CPU)
- TitanV1_cpu_best.pt - Titan V1 on CPU (0.7195 AUC)
- TitanV2_cpu_best.pt - Titan V2 on CPU (0.7523 AUC) - Best CPU individual
- TitanV5_cpu_best.pt - Titan V5 on CPU (0.7254 AUC)
- TitanV6_cpu_best.pt - Titan V6 on CPU (0.7223 AUC)
- TitanV11_cpu_best.pt - Titan V11 on CPU (0.7260 AUC)

### Individual Models (GPU)
- TitanV1_cuda_best.pt - Titan V1 on GPU (0.7195 AUC)
- TitanV2_cuda_best.pt - Titan V2 on GPU (0.7424 AUC)
- TitanV5_cuda_best.pt - Titan V5 on GPU (0.7217 AUC)
- TitanV6_cuda_best.pt - Titan V6 on GPU (0.7517 AUC) - Best GPU individual
- TitanV11_cuda_best.pt - Titan V11 on GPU (0.7155 AUC)

### Massive Dataset Models (Best Performance)
- TitanV6_cpu_massive_best.pt - Titan V6 on CPU (0.8975 AUC)
- TitanV6_cuda_massive_best.pt - Titan V6 on GPU (0.9173 AUC)
- TitanV11_cpu_massive_best.pt - Titan V11 on CPU (0.9848 AUC) ⭐ BEST
- TitanV11_cuda_massive_best.pt - Titan V11 on GPU (0.9804 AUC)

### Ensemble Models
- ensemble_model_best.pt - Original ensemble (0.7337 AUC)
- ensemble_model_v2_best.pt - Improved ensemble (0.7678 AUC)

### ONNX Models (Production)
- TitanV11_optimized.onnx - ONNX format for C++ inference

### Preprocessors
- ensemble_preprocessor.pkl - Original ensemble preprocessor
- ensemble_preprocessor_v2.pkl - Improved ensemble preprocessor

## Performance Summary

### Best Models by Category

| Category | Model | AUC | Device |
|----------|-------|-----|--------|
| **Overall Best** | Titan V11 | 0.9848 | CPU |
| **Best Individual (Small Dataset)** | Titan V2 | 0.7523 | CPU |
| **Best GPU (Small Dataset)** | Titan V6 | 0.7517 | GPU |
| **Best Ensemble** | Improved Ensemble | 0.7678 | GPU |
| **Fastest** | Titan V11 | 0.36s | GPU |

### Massive Dataset Results

| Model | CPU AUC | GPU AUC | Best Device |
|-------|---------|---------|-------------|
| **Titan V11** | **0.9979** | 0.9804 | CPU |
| **Titan V6** | 0.8975 | 0.9173 | GPU |

## Usage

### Load PyTorch Model

```python
import torch
from Model_Sec.model_utils import TabularRiskNet

# Load best model
model = TabularRiskNet(input_dim=20)
model.load_state_dict(torch.load('TitanV11_cpu_massive_best.pt'))
model.eval()

# Make prediction
with torch.no_grad():
    prediction = model(input_tensor)
```

### Load ONNX Model

```python
import onnxruntime as ort

# Load ONNX model
session = ort.InferenceSession('TitanV11_optimized.onnx')

# Make prediction
output = session.run(None, {'input': input_data})
```

### Load Preprocessor

```python
import joblib

# Load preprocessor
preprocessor = joblib.load('ensemble_preprocessor_v2.pkl')

# Transform data
X_transformed = preprocessor.transform(X)
```

## Model Details

### Titan V11 CPU (Best Model)
- **AUC:** 0.9848 (98.48%)
- **Accuracy:** 94.35%
- **Precision:** 93.83%
- **Recall:** 87.45%
- **F1-Score:** 90.53%
- **Training Time:** 6.12s (250 epochs)
- **File Size:** ~0.06 MB

### Performance Metrics
- **Latency:** 0.0055 ms (Python), 0.002 ms (C++ ONNX)
- **Throughput:** 1.23M samples/sec (Python), 3.4M samples/sec (C++ ONNX)
- **RPS:** 7,629 req/sec (Python), 20,000 req/sec (C++ ONNX)
- **Memory:** 500 MB (Python), 50 MB (C++ ONNX)

## Deployment Recommendations

### Production Deployment
**Use:** TitanV11_cpu_massive_best.pt or TitanV11_optimized.onnx
- Best accuracy (0.9848 AUC)
- Fast inference (0.0055ms Python, 0.002ms C++)
- Low memory (500MB Python, 50MB C++)
- Cost-effective

### Development/Testing
**Use:** TitanV2_cpu_best.pt
- Good accuracy (0.7523 AUC)
- Fast training
- Easy to use

### High Throughput
**Use:** TitanV11_optimized.onnx with C++
- 3.4M samples/sec
- 0.002ms latency
- 50MB memory

## Requirements

```
torch>=2.0.0
torch-geometric>=2.3.0
numpy>=1.24.0
scikit-learn>=1.3.0
joblib>=1.3.0
onnxruntime>=1.16.0  # For ONNX models
```

## File Sizes

Total archive size: ~3.58 MB

## License

All models are provided for research and production use.

## Citation

If you use these models, please cite:
```
Titan Model Family - Credit Risk Assessment
Trained on 20,262 samples
Best Model: Titan V11 (0.9848 AUC)
```

## Support

For issues or questions, refer to the documentation files included in the project.
