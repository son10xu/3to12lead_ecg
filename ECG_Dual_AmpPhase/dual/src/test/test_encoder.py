import time
import torch
import torch.nn.functional as F

from model.encoder.torch_stft import ECGSTFT
from model.encoder.encoder import ECGEncoder


torch.manual_seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"


def synchronize():
    if device == "cuda":
        torch.cuda.synchronize()


def clear_memory():
    if device == "cuda":
        torch.cuda.empty_cache()


def test_stft():
    print("\n===== GPU STFT =====")

    model = ECGSTFT().to(device)

    x = torch.randn(
        1, 12, 4096,
        device=device
    )

    with torch.no_grad():
        z = model(x)

    print("Device:", device)
    print("Input:", x.shape)
    print("Output:", z.shape)

    assert z.shape == (1, 12, 2, 129, 104)
    assert torch.isfinite(z).all()

    print("Test passed!")


def test_full_encoder():
    print("\n===== Full ECG Encoder =====")

    model = ECGEncoder().to(device)
    model.eval()

    x = torch.randn(
        1, 12, 4096,
        device=device
    )

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    synchronize()
    start = time.perf_counter()

    with torch.no_grad():
        z = model(x)

    synchronize()
    elapsed = time.perf_counter() - start

    params = sum(
        p.numel() for p in model.parameters()
    )

    print("Device:", device)
    print("Input:", x.shape)
    print("Output:", z.shape)
    print(f"Parameters: {params:,}")
    print(f"Model size FP32: {params * 4 / 1e6:.6f} MB")
    print(f"Forward time: {elapsed * 1000:.3f} ms")

    if device == "cuda":
        memory = torch.cuda.max_memory_allocated()
        print(f"Peak VRAM: {memory / 1024**2:.2f} MiB")

    assert z.shape == (1, 12, 104, 512)
    assert torch.isfinite(z).all()

    print("Test passed!")


def test_visible_encoder():
    print("\n===== Visible Lead Encoder =====")

    model = ECGEncoder().to(device)
    model.train()

    x = torch.randn(
        1, 12, 4096,
        device=device,
        requires_grad=True
    )

    mask = torch.ones(
        1, 12,
        dtype=torch.bool,
        device=device
    )

    # Observed leads: I, II, V1
    mask[:, [0, 1, 6]] = False

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Forward
    synchronize()
    start = time.perf_counter()

    z = model(x, mask)

    synchronize()
    forward_time = time.perf_counter() - start

    # Loss only on missing lead features
    target = torch.randn_like(z[mask])

    loss = F.mse_loss(
        z[mask],
        target
    )

    # Backward
    synchronize()
    start = time.perf_counter()

    loss.backward()

    synchronize()
    backward_time = time.perf_counter() - start

    print("Input:", x.shape)
    print("Mask:", mask.int().tolist())

    print("Observed leads:", (~mask).sum().item())
    print("Missing leads:", mask.sum().item())

    print("Output:", z.shape)
    print(f"Loss: {loss.item():.6f}")

    print(f"Forward time: {forward_time * 1000:.3f} ms")
    print(f"Backward time: {backward_time * 1000:.3f} ms")

    if device == "cuda":
        memory = torch.cuda.max_memory_allocated()
        print(f"Peak VRAM: {memory / 1024**2:.2f} MiB")

    # Output checks
    assert z.shape == (1, 12, 104, 512)
    assert torch.isfinite(z).all()
    assert torch.isfinite(loss)

    # Parameter gradient checks
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, name
            assert torch.isfinite(param.grad).all(), name

    # Input gradient checks
    assert x.grad is not None

    observed_grad = (
        x.grad[~mask].abs().sum().item()
    )

    missing_grad = (
        x.grad[mask].abs().sum().item()
    )

    print(f"Observed gradient: {observed_grad:.8f}")
    print(f"Missing gradient: {missing_grad:.8f}")

    assert observed_grad > 0
    assert missing_grad == 0

    print("Forward: PASSED")
    print("Backward: PASSED")
    print("Gradient: PASSED")
    print("Test passed!")


def test_variable_mask():
    print("\n===== Variable Missing Leads =====")

    model = ECGEncoder().to(device)
    model.eval()

    x = torch.randn(
        2, 12, 4096,
        device=device
    )

    mask = torch.ones(
        2, 12,
        dtype=torch.bool,
        device=device
    )

    # ECG 1: 3 observed leads
    mask[0, [0, 1, 6]] = False

    # ECG 2: 5 observed leads
    mask[1, [0, 2, 4, 6, 8]] = False

    with torch.no_grad():
        z = model(x, mask)

    print("Input:", x.shape)
    print("Observed per ECG:", (~mask).sum(1).tolist())
    print("Missing per ECG:", mask.sum(1).tolist())
    print("Total visible leads:", (~mask).sum().item())
    print("Output:", z.shape)

    assert z.shape == (2, 12, 104, 512)
    assert torch.isfinite(z).all()

    print("Test passed!")


def test_information_leakage():
    print("\n===== Information Leakage =====")

    model = ECGEncoder().to(device)
    model.eval()

    x = torch.randn(
        1, 12, 4096,
        device=device
    )

    mask = torch.ones(
        1, 12,
        dtype=torch.bool,
        device=device
    )

    mask[:, [0, 1, 6]] = False

    # Modify all missing ECG signals
    x_modified = x.clone()

    x_modified[mask] = (
        torch.randn_like(x_modified[mask]) * 100
    )

    with torch.no_grad():
        z1 = model(x, mask)
        z2 = model(x_modified, mask)

    difference = (
        z1 - z2
    ).abs().max().item()

    print(f"Maximum output difference: {difference:.8f}")

    assert torch.allclose(
        z1, z2,
        atol=1e-6
    )

    print("No missing-lead information leakage")
    print("Test passed!")


def test_arbitrary_missing():
    print("\n===== Arbitrary Missing Leads =====")

    model = ECGEncoder().to(device)
    model.eval()

    x = torch.randn(
        1, 12, 4096,
        device=device
    )

    with torch.no_grad():

        for n_missing in range(1, 12):

            mask = torch.zeros(
                1, 12,
                dtype=torch.bool,
                device=device
            )

            indices = torch.randperm(
                12,
                device=device
            )[:n_missing]

            mask[0, indices] = True

            z = model(x, mask)

            assert z.shape == (1, 12, 104, 512)
            assert torch.isfinite(z).all()

            print(
                f"Missing: {n_missing:2d} | "
                f"Observed: {12-n_missing:2d} | "
                "PASSED"
            )

    print("Test passed!")


if __name__ == "__main__":

    tests = [
        test_stft,
        test_full_encoder,
        test_visible_encoder,
        test_variable_mask,
        test_information_leakage,
        test_arbitrary_missing
    ]

    for test in tests:
        test()
        clear_memory()

    print("\n===== ALL ENCODER TESTS PASSED =====")