import time
import torch
import torch.nn.functional as F

from model.encoder.transformer import (
    MultiHeadSelfAttention,
    CrossLeadAttention,
    TemporalAttention,
    FeedForward,
    SpatioTemporalBlock,
    CrossLeadTransformer
)

from model.encoder.embedding import ECGEmbedding


torch.manual_seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"


def synchronize():
    if device == "cuda":
        torch.cuda.synchronize()


def test_blocks():
    print("\n===== Transformer Blocks =====")

    x = torch.randn(
        1, 12, 104, 512,
        device=device
    )

    blocks = {
        "CrossLeadAttention": CrossLeadAttention(),
        "TemporalAttention": TemporalAttention(),
        "FeedForward": FeedForward(),
        "SpatioTemporalBlock": SpatioTemporalBlock()
    }

    with torch.no_grad():
        for name, block in blocks.items():

            block = block.to(device)
            out = block(x)

            print(f"{name}: {out.shape}")

            assert out.shape == x.shape
            assert torch.isfinite(out).all()

    print("Test passed!")


def test_transformer():
    print("\n===== CrossLeadTransformer =====")

    model = CrossLeadTransformer(
        dim=512,
        attn_dim=256,
        num_heads=8,
        hidden_dim=1024,
        depth=4,
        dropout=0.1
    ).to(device)

    x = torch.randn(
        1, 12, 104, 512,
        device=device,
        requires_grad=True
    )

    target = torch.randn_like(x)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Forward
    synchronize()
    start = time.perf_counter()

    out = model(x)

    synchronize()
    forward_time = time.perf_counter() - start

    # Backward
    loss = F.mse_loss(out, target)

    synchronize()
    start = time.perf_counter()

    loss.backward()

    synchronize()
    backward_time = time.perf_counter() - start

    params = sum(
        p.numel() for p in model.parameters()
    )

    print("Device:", device)
    print("Input:", x.shape)
    print("Output:", out.shape)

    print(f"Parameters: {params:,}")
    print(f"Model size FP32: {params * 4 / 1e6:.6f} MB")

    print(f"Loss: {loss.item():.6f}")
    print(f"Forward time: {forward_time * 1000:.3f} ms")
    print(f"Backward time: {backward_time * 1000:.3f} ms")

    if device == "cuda":
        memory = torch.cuda.max_memory_allocated()
        print(f"Peak VRAM: {memory / 1024**2:.2f} MiB")

    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    assert torch.isfinite(loss)

    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    print("Forward: PASSED")
    print("Backward: PASSED")
    print("Gradient: PASSED")
    print("Test passed!")


def test_cross_lead_information():
    print("\n===== Cross-Lead Information Flow =====")

    embedding = ECGEmbedding().to(device)
    transformer = CrossLeadTransformer().to(device)

    embedding.eval()
    transformer.eval()

    x = torch.randn(
        1, 12, 104, 512,
        device=device
    )

    mask = torch.ones(
        1, 12,
        dtype=torch.bool,
        device=device
    )

    # Observed leads: I, II, V1
    mask[:, [0, 1, 6]] = False

    x_modified = x.clone()

    # Modify observed lead I
    x_modified[:, 0] += torch.randn_like(
        x_modified[:, 0]
    )

    with torch.no_grad():

        z1 = embedding(x, mask)
        z2 = embedding(x_modified, mask)

        out1 = transformer(z1)
        out2 = transformer(z2)

    # Missing tokens are identical before Transformer
    assert torch.allclose(
        z1[mask],
        z2[mask],
        atol=1e-6
    )

    # Missing features must change after Transformer
    difference = (
        out1[mask] - out2[mask]
    ).abs().mean().item()

    print("Observed leads:", (~mask).sum().item())
    print("Missing leads:", mask.sum().item())

    print(
        f"Missing feature difference: {difference:.8f}"
    )

    assert difference > 1e-6

    print("Cross-Lead Information Flow: PASSED")
    print("Test passed!")


def test_missing_lead_gradient():
    print("\n===== Missing Lead Gradient Flow =====")

    embedding = ECGEmbedding().to(device)
    transformer = CrossLeadTransformer().to(device)

    x = torch.randn(
        1, 12, 104, 512,
        device=device,
        requires_grad=True
    )

    mask = torch.ones(
        1, 12,
        dtype=torch.bool,
        device=device
    )

    mask[:, [0, 1, 6]] = False

    z = embedding(x, mask)
    out = transformer(z)

    # Loss only on missing leads
    target = torch.randn_like(out[mask])

    loss = F.mse_loss(
        out[mask],
        target
    )

    loss.backward()

    observed_grad = (
        x.grad[~mask].abs().sum().item()
    )

    missing_grad = (
        x.grad[mask].abs().sum().item()
    )

    print(f"Observed input gradient: {observed_grad:.8f}")
    print(f"Missing input gradient: {missing_grad:.8f}")

    assert observed_grad > 0
    assert missing_grad == 0

    print("Missing Lead Gradient Flow: PASSED")
    print("Test passed!")


if __name__ == "__main__":
    test_blocks()
    test_transformer()
    test_cross_lead_information()
    test_missing_lead_gradient()