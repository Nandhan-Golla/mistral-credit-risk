import torch
import pandas as pd
import joblib
from model_utils import TabularRiskNet

def export_to_onnx(pt_path, onnx_path, input_dim):
    print(f"Loading '{pt_path}' to export to ONNX...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TabularRiskNet(input_dim).to(device)
    model.load_state_dict(torch.load(pt_path, map_location=device))
    model.eval()
    
    dummy_input = torch.randn(1, input_dim).to(device)
    
    torch.onnx.export(
        model, 
        dummy_input, 
        onnx_path, 
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    )
    print(f"Model exported successfully to '{onnx_path}'")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pt_path", default="credit_risk_model.pt")
    parser.add_argument("--onnx_path", default="credit_risk_model.onnx")
    parser.add_argument("--preprocessor_path", default="preprocessor.pkl")
    parser.add_argument("--sample_data_path", default="test.csv")
    args = parser.parse_args()

    preprocessor = joblib.load(args.preprocessor_path)
    # Read a single row from test data just to get the input dimensions naturally
    sample_data = pd.read_csv(args.sample_data_path).head(1)
    
    X_processed = preprocessor.transform(sample_data)
    input_dim = X_processed.shape[1]
    
    export_to_onnx(args.pt_path, args.onnx_path, input_dim)
