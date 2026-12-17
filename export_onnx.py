import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from torchvision import models

BASE_DIR = Path(__file__).resolve().parent
PT_PATH = BASE_DIR / "models" / "efficientnet_b0_oral.pt"
META_PATH = BASE_DIR / "models" / "model_meta.json"
ONNX_PATH = BASE_DIR / "models" / "efficientnet_b0_oral.onnx"

with open(META_PATH, "r", encoding="utf-8") as f:
    meta = json.load(f)

img_size = int(meta.get("img_size", 224))
num_classes = len(meta["idx_to_label"])

# Rebuild the exact architecture used during training
model = models.efficientnet_b0(weights=None)
in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, num_classes)

state_dict = torch.load(PT_PATH, map_location="cpu")
model.load_state_dict(state_dict)
model.eval()

# Fixed batch size = 1 matches single-image web inference cleanly
dummy_input = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)

torch.onnx.export(
    model,
    (dummy_input,),
    str(ONNX_PATH),
    export_params=True,
    opset_version=14,
    input_names=["input"],
    output_names=["logits"],
)

# Verify numerical agreement between PyTorch and ONNX Runtime
with torch.no_grad():
    pt_logits = model(dummy_input).numpy()

session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
ort_logits = session.run(["logits"], {"input": dummy_input.numpy()})[0]

max_diff = float(np.max(np.abs(pt_logits - ort_logits)))
print(f"Exported ONNX model to: {ONNX_PATH}")
print(f"Max logit difference vs PyTorch: {max_diff:.6f}")