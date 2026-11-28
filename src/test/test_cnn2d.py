import torch
from model.encoder.cnn2d import CNN2DEncoder


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = CNN2DEncoder().to(device)

x = torch.randn(
    1, 12, 2, 129, 104,
    device=device
)

model.eval()

with torch.no_grad():
    y = model(x)

params = sum(
    p.numel() for p in model.parameters()
)

print("Device:", device)
print("Input:", x.shape)
print("Output:", y.shape)
print("Parameters:", f"{params:,}")
print("Model size FP32:", params * 4 / 1e6, "MB")

assert y.shape == (1, 12, 104, 512)
assert torch.isfinite(y).all()

print("Test passed!")