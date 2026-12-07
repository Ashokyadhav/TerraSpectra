import os
import json
import time
import torch
import torch.nn as nn
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException, status
from fastapi.responses import JSONResponse

# Define the exact model architecture from Day 11
class Hyperspectral3DAutoencoderV2(nn.Module):
    def __init__(self):
        super(Hyperspectral3DAutoencoderV2, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1)),
            nn.BatchNorm3d(8),
            nn.ReLU(),
            nn.Conv3d(8, 16, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1)),
            nn.BatchNorm3d(16),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(16, 8, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1), output_padding=(1, 1, 1)),
            nn.BatchNorm3d(8),
            nn.ReLU(),
            nn.ConvTranspose3d(8, 1, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1), output_padding=(1, 1, 1))
        )
    def forward(self, x):
        return self.decoder(self.encoder(x))

app = FastAPI(
    title="TerraSpectra FastAPI Backend",
    description="Day 16 - Hyperspectral Crop Disease Forecasting Integration API",
    version="1.0.0"
)

# Global variable placeholders to establish our singleton pattern
MODEL = None
MIN_VAL = None
MAX_VAL = None
RANGE_VAL = None
DEVICE = None

@app.on_event("startup")
def load_artifacts_on_startup():
    global MODEL, MIN_VAL, MAX_VAL, RANGE_VAL, DEVICE

    # Load Configuration file
    config_path = os.path.join(os.path.dirname(__file__), "api_config.json")
    with open(config_path, "r") as f:
        config = json.load(f)

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load normalizers
    MIN_VAL = np.load(config["normalization_min_path"])
    MAX_VAL = np.load(config["normalization_max_path"])
    RANGE_VAL = MAX_VAL - MIN_VAL
    RANGE_VAL[RANGE_VAL == 0] = 1e-8

    # Load and compile model weights
    model_instance = Hyperspectral3DAutoencoderV2()
    model_instance.load_state_dict(torch.load(config["model_weights_path"], map_location=DEVICE))
    model_instance.to(DEVICE)
    model_instance.eval()

    MODEL = model_instance
    print(f"Startup Verification complete: Model successfully cached as singleton on device: {DEVICE}")

@app.get("/")
def read_root():
    return {
        "project": "TerraSpectra",
        "subsystem": "FastAPI Prediction Engine Integration",
        "day": 16,
        "status": "ACTIVE"
    }

@app.get("/health")
def check_health():
    if MODEL is None or MIN_VAL is None or MAX_VAL is None:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "UNHEALTHY", "reason": "Model or normalizers not successfully initialized in RAM/VRAM."}
        )
    return {
        "status": "HEALTHY",
        "execution_device": str(DEVICE),
        "memory_singleton_state": "READY"
    }

@app.get("/model-info")
def get_model_info():
    config_path = os.path.join(os.path.dirname(__file__), "api_config.json")
    with open(config_path, "r") as f:
        config = json.load(f)
    return {
        "model_name": "Hyperspectral3DAutoencoderV2",
        "expected_shape": config["expected_patch_shape"],
        "disclaimer": config["scientific_disclaimer"],
        "min_scaling_value": float(MIN_VAL.min()),
        "max_scaling_value": float(MAX_VAL.max())
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # 1. Validation guard: Extension check
    if not file.filename.endswith(".npy"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file format. Only serialized NumPy file buffers (.npy) are allowed."
        )

    try:
        # Read numpy file bytes cleanly
        file_bytes = await file.read()
        raw_array = np.frombuffer(file_bytes, dtype=np.float32)

        # Correctly recover original raw shape
        # File size validation: expect exactly 16 * 16 * 216 = 55,296 float32 points
        if raw_array.size == 55296:
            raw_array = raw_array.reshape(16, 16, 216)
        else:
            # Try reloading directly with numpy buffer parser
            import io
            raw_array = np.load(io.BytesIO(file_bytes))

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Corrupt file or failed binary deserialization. Details: {e}"
        )

    # 2. Validation guard: Shape check
    expected_shape = (16, 16, 216)
    if raw_array.shape != expected_shape:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Shape mismatch. Expected patch dimensions {expected_shape}, but received {raw_array.shape}."
        )

    # 3. Validation guard: NaN / Infinite values check
    if np.isnan(raw_array).any() or np.isinf(raw_array).any():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Data structure contains anomalous numerical values (NaN or Infinite values)."
        )

    # --- Inference Pass ---
    start_time = time.time()

    # Scale using normalization parameters safely extracted on startup
    normalized_array = (raw_array - MIN_VAL.squeeze()) / RANGE_VAL.squeeze()

    # Convert to Conv3D input format: (1, 1, 216, 16, 16)
    pt_input = torch.from_numpy(normalized_array).float().permute(2, 0, 1).unsqueeze(0).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pt_output = MODEL(pt_input)

    # Convert output back to numpy array
    reconstructed_normalized = pt_output.squeeze(0).squeeze(0).permute(1, 2, 0).cpu().numpy()

    # Calculate metrics in Normalized [0, 1] Space
    mse = float(np.mean((normalized_array - reconstructed_normalized) ** 2))
    mae = float(np.mean(np.abs(normalized_array - reconstructed_normalized)))

    processing_duration_ms = (time.time() - start_time) * 1000.0

    # Inverse-transform to physical scale metrics for reporting
    min_rescaled = MIN_VAL.squeeze()
    range_rescaled = RANGE_VAL.squeeze()
    physical_input = (normalized_array * range_rescaled) + min_rescaled
    physical_output = (reconstructed_normalized * range_rescaled) + min_rescaled

    physical_mse = float(np.mean((physical_input - physical_output) ** 2))
    physical_mae = float(np.mean(np.abs(physical_input - physical_output)))

    return {
        "normalized_metrics": {
            "reconstruction_mse": mse,
            "reconstruction_mae": mae
        },
        "physical_metrics": {
            "reconstruction_mse": physical_mse,
            "reconstruction_mae": physical_mae
        },
        "inference_metadata": {
            "execution_device": str(DEVICE),
            "processing_duration_ms": processing_duration_ms
        }
    }
