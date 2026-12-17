import torch
from models import build_model

print("Building LipFD model...")
model = build_model("CLIP:ViT-L/14")

print("Loading checkpoint...")
checkpoint = torch.load(
    "checkpoints/ckpt.pth",
    map_location="cpu"
)

model.load_state_dict(checkpoint["model"], strict=True)
model = model.cuda().eval()

print("GPU:", torch.cuda.get_device_name(0))
print("VRAM allocated (GB):", torch.cuda.memory_allocated() / 1024**3)
print("LIPFD MODEL LOADING PASSED")
