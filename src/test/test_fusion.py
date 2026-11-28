import time
import torch
import torch.nn.functional as F

from model.encoder.fusion import (
    CrossAttentionBlock,
    CrossAttentionFusion
)


torch.manual_seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"


def synchronize():
    if device == "cuda":
        torch.cuda.synchronize()


def test_cross_attention():
    print("\n===== CrossAttentionBlock =====")

    model = CrossAttentionBlock(
        dim=512,
        attn_dim=256,
        num_heads=8
    ).to(device)

    x = torch.randn(2, 104, 512, device=device)
    context = torch.randn(2, 104, 512, device=device)

    with torch.no_grad():
        out = model(x, context)

    print("Query input:", x.shape)
    print("Context input:", context.shape)
    print("Output:", out.shape)

    assert out.shape == x.shape
    assert torch.isfinite(out).all()

    print("Test passed!")


def test_fusion():
    print("\n===== CrossAttentionFusion =====")

    model = CrossAttentionFusion(
        dim=512,
        attn_dim=256,
        num_heads=8
    ).to(device)

    z_time = torch.randn(
        1, 12, 104, 512,
        device=device,
        requires_grad=True
    )

    z_freq = torch.randn(
        1, 12, 104, 512,
        device=device,
        requires_grad=True
    )

    target = torch.randn_like(z_time)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Forward
    synchronize()
    start = time.perf_counter()

    out = model(z_time, z_freq)

    synchronize()
    forward_time = time.perf_counter() - start

    # Dummy reconstruction loss
    loss = F.mse_loss(out, target)

    # Backward
    synchronize()
    start = time.perf_counter()

    loss.backward()

    synchronize()
    backward_time = time.perf_counter() - start

    # Model statistics
    params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Device:", device)
    print("CNN1D input:", z_time.shape)
    print("CNN2D input:", z_freq.shape)
    print("Fusion output:", out.shape)

    print(f"Parameters: {params:,}")
    print(f"Trainable: {trainable_params:,}")
    print(f"Model size FP32: {params * 4 / 1e6:.6f} MB")

    print(f"Loss: {loss.item():.6f}")
    print(f"Forward time: {forward_time * 1000:.3f} ms")
    print(f"Backward time: {backward_time * 1000:.3f} ms")

    if device == "cuda":
        memory = torch.cuda.max_memory_allocated()
        print(f"Peak VRAM: {memory / 1024**2:.2f} MiB")

    # Check output
    assert out.shape == z_time.shape
    assert torch.isfinite(out).all()
    assert torch.isfinite(loss)

    # Check parameter gradients
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, name
            assert torch.isfinite(param.grad).all(), name

    # Check gradient propagation to both encoders
    assert z_time.grad is not None
    assert z_freq.grad is not None

    assert torch.isfinite(z_time.grad).all()
    assert torch.isfinite(z_freq.grad).all()

    print("Forward: PASSED")
    print("Backward: PASSED")
    print("Gradient: PASSED")
    print("Test passed!")


if __name__ == "__main__":
    test_cross_attention()
    test_fusion()