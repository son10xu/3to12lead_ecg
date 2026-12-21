import torch
import torch.nn.functional as F

from model.encoder.embedding import (
    LeadEmbedding,
    MaskEmbedding,
    TemporalPositionalEmbedding,
    ECGEmbedding
)


torch.manual_seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"


def test_blocks():
    print("\n===== Embedding Blocks =====")

    x = torch.randn(
        1, 12, 104, 512,
        device=device
    )

    mask = torch.zeros(
        1, 12,
        dtype=torch.bool,
        device=device
    )

    mask[:, 3:] = True

    lead = LeadEmbedding().to(device)
    masked = MaskEmbedding().to(device)
    temporal = TemporalPositionalEmbedding().to(device)

    with torch.no_grad():
        z_lead = lead(x)
        z_mask = masked(x, mask)
        z_temporal = temporal(x)

    print("Input:", x.shape)
    print("Lead Embedding:", z_lead.shape)
    print("Mask Embedding:", z_mask.shape)
    print("Temporal Embedding:", z_temporal.shape)

    assert z_lead.shape == x.shape
    assert z_mask.shape == x.shape
    assert z_temporal.shape == x.shape

    print("Test passed!")


def test_embedding():
    print("\n===== ECGEmbedding =====")

    model = ECGEmbedding(
        num_leads=12,
        max_tokens=104,
        dim=512
    ).to(device)

    x = torch.randn(
        1, 12, 104, 512,
        device=device,
        requires_grad=True
    )

    mask = torch.zeros(
        1, 12,
        dtype=torch.bool,
        device=device
    )

    mask[:, 3:] = True

    # Student forward
    out = model(x, mask)

    # Teacher forward
    with torch.no_grad():
        teacher_out = model(x)

    # Backward
    target = torch.randn_like(out)

    loss = F.mse_loss(out, target)
    loss.backward()

    params = sum(
        p.numel() for p in model.parameters()
    )

    print("Device:", device)
    print("Input:", x.shape)
    print("Mask:", mask.int().tolist())

    print("Observed leads:", (~mask).sum().item())
    print("Missing leads:", mask.sum().item())

    print("Student output:", out.shape)
    print("Teacher output:", teacher_out.shape)

    print(f"Parameters: {params:,}")
    print(f"Model size FP32: {params * 4 / 1e6:.6f} MB")
    print(f"Loss: {loss.item():.6f}")

    assert out.shape == x.shape
    assert teacher_out.shape == x.shape

    assert torch.isfinite(out).all()
    assert torch.isfinite(teacher_out).all()

    # Parameter gradients
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name

    # Missing features must not receive gradients
    assert torch.all(x.grad[mask] == 0)

    # Observed features must receive gradients
    assert x.grad[~mask].abs().sum() > 0

    print("Forward: PASSED")
    print("Backward: PASSED")
    print("Gradient: PASSED")
    print("Mask Token Replacement: PASSED")
    print("Test passed!")


def test_arbitrary_mask():
    print("\n===== Arbitrary Missing Leads =====")

    model = ECGEmbedding().to(device)

    x = torch.randn(
        1, 12, 104, 512,
        device=device
    )

    with torch.no_grad():

        for n_missing in range(12):

            mask = torch.zeros(
                1, 12,
                dtype=torch.bool,
                device=device
            )

            indices = torch.randperm(
                12, device=device
            )[:n_missing]

            mask[0, indices] = True

            out = model(x, mask)

            assert out.shape == x.shape
            assert torch.isfinite(out).all()

            print(
                f"Missing: {n_missing:2d} | "
                f"Observed: {12-n_missing:2d} | "
                "PASSED"
            )

    print("Test passed!")


def test_no_information_leakage():
    print("\n===== Information Leakage =====")

    model = ECGEmbedding().to(device)
    model.eval()

    x = torch.randn(
        1, 12, 104, 512,
        device=device
    )

    mask = torch.zeros(
        1, 12,
        dtype=torch.bool,
        device=device
    )

    mask[:, 3:] = True

    # Modify missing lead features
    x_modified = x.clone()

    x_modified[mask] = (
        torch.randn_like(x_modified[mask]) * 100
    )

    with torch.no_grad():
        out1 = model(x, mask)
        out2 = model(x_modified, mask)

    assert torch.allclose(
        out1,
        out2,
        atol=1e-6
    )

    print("Missing features correctly replaced")
    print("Test passed!")


if __name__ == "__main__":
    test_blocks()
    test_embedding()
    test_arbitrary_mask()
    test_no_information_leakage()