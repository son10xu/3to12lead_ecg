import time
import torch

from model.loss.time_loss import TimeLoss
from model.loss.frequency_loss import FrequencyLoss
from model.loss.latent_loss import LatentLoss
from model.loss.derivative_loss import DerivativeLoss
from model.loss.total_loss import ECGTotalLoss

from model.ssl.pretrain_model import ECGPretrainModel


torch.manual_seed(42)

device = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


def synchronize():

    if device == "cuda":
        torch.cuda.synchronize()


def check_gradient(x):

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0


# ==================================================
# 1. TIME LOSS
# ==================================================

def test_time_loss():

    print("\n===== Time Loss =====")

    criterion = TimeLoss().to(device)

    pred = torch.randn(
        9, 4096,
        device=device,
        requires_grad=True
    )

    target = torch.randn_like(pred)
    target.requires_grad_(True)

    loss = criterion(pred, target)

    loss.backward()

    check_gradient(pred)

    assert target.grad is None
    assert torch.isfinite(loss)
    assert loss.ndim == 0
    assert loss.item() > 0

    zero_loss = criterion(pred, pred)

    assert zero_loss.item() == 0

    print("Prediction:", pred.shape)
    print("Target:", target.shape)
    print(f"Time loss: {loss.item():.8f}")
    print(f"Identical loss: {zero_loss.item():.8f}")

    print("Forward: PASSED")
    print("Gradient: PASSED")
    print("Target Stop Gradient: PASSED")
    print("Test passed!")


# ==================================================
# 2. COMPLEX FREQUENCY LOSS
# ==================================================

def test_frequency_loss():

    print("\n===== Complex Frequency Loss =====")

    criterion = FrequencyLoss().to(device)

    pred = torch.randn(
        9, 4096,
        device=device,
        requires_grad=True
    )

    target = torch.randn_like(pred)
    target.requires_grad_(True)

    loss = criterion(pred, target)

    loss.backward()

    check_gradient(pred)

    assert target.grad is None
    assert torch.isfinite(loss)
    assert loss.ndim == 0
    assert loss.item() > 0

    zero_loss = criterion(pred, pred)

    assert zero_loss.item() < 1e-7

    print("Prediction:", pred.shape)
    print("Target:", target.shape)

    print(f"Frequency loss: {loss.item():.8f}")
    print(f"Identical loss: {zero_loss.item():.8f}")

    print("STFT Gradient: PASSED")
    print("Target Stop Gradient: PASSED")
    print("Test passed!")


# ==================================================
# 3. PHASE SENSITIVITY
# ==================================================

def test_phase_sensitivity():

    print("\n===== Phase Sensitivity =====")

    criterion = FrequencyLoss().to(device)

    t = torch.arange(
        4096,
        device=device
    ).float() / 400.0

    target = torch.sin(
        2 * torch.pi * 10 * t
    ).unsqueeze(0)

    # Same magnitude, opposite phase
    pred = -target

    with torch.no_grad():

        s_pred = criterion.stft(
            pred.unsqueeze(1)
        )

        s_target = criterion.stft(
            target.unsqueeze(1)
        )

        mag_pred = (
            s_pred.square()
            .sum(dim=2)
            .sqrt()
        )

        mag_target = (
            s_target.square()
            .sum(dim=2)
            .sqrt()
        )

        magnitude_loss = (
            mag_pred - mag_target
        ).abs().mean()

        complex_loss = criterion(
            pred,
            target
        )

    print(
        f"Magnitude loss: "
        f"{magnitude_loss.item():.8f}"
    )

    print(
        f"Complex loss: "
        f"{complex_loss.item():.8f}"
    )

    assert magnitude_loss.item() < 1e-6
    assert complex_loss.item() > 0

    print("Phase Sensitivity: PASSED")
    print("Test passed!")


# ==================================================
# 4. LATENT DISTILLATION LOSS
# ==================================================

def test_latent_loss():

    print("\n===== Latent Distillation Loss =====")

    criterion = LatentLoss().to(device)

    pred = torch.randn(
        9, 104, 512,
        device=device,
        requires_grad=True
    )

    target = torch.randn_like(pred)
    target.requires_grad_(True)

    loss = criterion(pred, target)

    loss.backward()

    check_gradient(pred)

    assert target.grad is None
    assert torch.isfinite(loss)
    assert loss.ndim == 0
    assert loss.item() > 0

    zero_loss = criterion(pred, pred)

    assert zero_loss.item() == 0

    print("Prediction:", pred.shape)
    print("Target:", target.shape)

    print(f"Latent loss: {loss.item():.8f}")
    print(f"Identical loss: {zero_loss.item():.8f}")

    print("Forward: PASSED")
    print("Gradient: PASSED")
    print("Target Stop Gradient: PASSED")
    print("Test passed!")


# ==================================================
# 5. DERIVATIVE LOSS
# ==================================================

def test_derivative_loss():

    print("\n===== Derivative Loss =====")

    criterion = DerivativeLoss().to(device)

    pred = torch.randn(
        9, 4096,
        device=device,
        requires_grad=True
    )

    target = torch.randn_like(pred)
    target.requires_grad_(True)

    loss = criterion(pred, target)

    loss.backward()

    check_gradient(pred)

    assert target.grad is None
    assert torch.isfinite(loss)
    assert loss.ndim == 0
    assert loss.item() > 0

    zero_loss = criterion(pred, pred)

    assert zero_loss.item() == 0

    diff_pred = torch.diff(
        pred.detach(),
        dim=-1
    )

    diff_target = torch.diff(
        target.detach(),
        dim=-1
    )

    assert diff_pred.shape == (9, 4095)
    assert diff_target.shape == (9, 4095)

    expected = (
        diff_pred - diff_target
    ).abs().mean()

    assert torch.allclose(loss, expected)

    print("Prediction:", pred.shape)
    print("Target:", target.shape)
    print("Derivative shape:", diff_pred.shape)

    print(f"Derivative loss: {loss.item():.8f}")
    print(f"Identical loss: {zero_loss.item():.8f}")

    print("Forward: PASSED")
    print("Gradient: PASSED")
    print("Target Stop Gradient: PASSED")
    print("Derivative Formula: PASSED")
    print("Test passed!")


# ==================================================
# 6. DERIVATIVE SENSITIVITY
# ==================================================

def test_derivative_sensitivity():

    print("\n===== Derivative Sensitivity =====")

    criterion = DerivativeLoss().to(device)
    time_criterion = TimeLoss().to(device)

    target = torch.zeros(
        1, 4096,
        device=device
    )

    # Simulated sharp peak
    target[:, 2048] = 1.0

    # Prediction A: completely misses peak
    pred_flat = torch.zeros_like(target)

    # Prediction B: constant offset
    pred_offset = target + 0.1

    flat_time = time_criterion(
        pred_flat,
        target
    )

    flat_diff = criterion(
        pred_flat,
        target
    )

    offset_time = time_criterion(
        pred_offset,
        target
    )

    offset_diff = criterion(
        pred_offset,
        target
    )

    assert flat_diff.item() > 0
    assert offset_diff.item() < 1e-7
    assert offset_time.item() > 0

    print("Missing sharp peak:")
    print(f"  Time loss: {flat_time.item():.8f}")
    print(f"  Diff loss: {flat_diff.item():.8f}")

    print("Constant offset:")
    print(f"  Time loss: {offset_time.item():.8f}")
    print(f"  Diff loss: {offset_diff.item():.8f}")

    print("Sharp Peak Sensitivity: PASSED")
    print("Constant Offset Invariance: PASSED")
    print("Test passed!")


# ==================================================
# 7. TOTAL LOSS
# ==================================================

def test_total_loss():

    print("\n===== Total Loss =====")

    criterion = ECGTotalLoss(
        lambda_time=1.0,
        lambda_freq=5.0,
        lambda_latent=0.1,
        lambda_diff=5.0
    ).to(device)

    output = {
        "waveform_pred": torch.randn(
            9, 4096,
            device=device,
            requires_grad=True
        ),

        "waveform_target": torch.randn(
            9, 4096,
            device=device,
            requires_grad=True
        ),

        "latent_pred": torch.randn(
            9, 104, 512,
            device=device,
            requires_grad=True
        ),

        "latent_target": torch.randn(
            9, 104, 512,
            device=device,
            requires_grad=True
        )
    }

    losses = criterion(output)

    expected = (
        losses["time"]
        + 5.0 * losses["freq"]
        + 0.1 * losses["latent"]
        + 5.0 * losses["diff"]
    )

    assert torch.allclose(
        losses["total"],
        expected
    )

    for name, loss in losses.items():

        assert torch.isfinite(loss)
        assert loss.ndim == 0

        print(f"{name}: {loss.item():.8f}")

    losses["total"].backward()

    check_gradient(
        output["waveform_pred"]
    )

    check_gradient(
        output["latent_pred"]
    )

    assert output["waveform_target"].grad is None
    assert output["latent_target"].grad is None

    print("Weighted Loss: PASSED")
    print("Waveform Gradient: PASSED")
    print("Latent Gradient: PASSED")
    print("Target Stop Gradient: PASSED")
    print("Test passed!")


# ==================================================
# 8. END-TO-END TOTAL LOSS
# ==================================================

def test_end_to_end():

    print("\n===== End-to-End Total Loss =====")

    model = ECGPretrainModel().to(device)

    criterion = ECGTotalLoss(
        lambda_time=1.0,
        lambda_freq=5.0,
        lambda_latent=0.1,
        lambda_diff=5.0
    ).to(device)

    model.train()

    x = torch.randn(
        1, 12, 4096,
        device=device,
        requires_grad=True
    )

    mask = torch.ones(
        1, 12,
        device=device,
        dtype=torch.bool
    )

    # Observed leads: I, II, V1
    mask[:, [0, 1, 6]] = False

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    synchronize()
    start = time.perf_counter()

    output = model(x, mask)
    losses = criterion(output)

    synchronize()

    forward_time = (
        time.perf_counter() - start
    )

    synchronize()
    start = time.perf_counter()

    losses["total"].backward()

    synchronize()

    backward_time = (
        time.perf_counter() - start
    )

    # Student gradient
    for name, p in model.student.named_parameters():

        assert p.grad is not None, name

        assert torch.isfinite(
            p.grad
        ).all(), name

    # Teacher stop gradient
    for p in model.teacher.parameters():

        assert p.grad is None
        assert not p.requires_grad

    assert x.grad is not None

    observed_grad = (
        x.grad[~mask]
        .abs()
        .sum()
        .item()
    )

    missing_grad = (
        x.grad[mask]
        .abs()
        .sum()
        .item()
    )

    assert observed_grad > 0
    assert missing_grad == 0

    print("Input:", x.shape)
    print("Observed leads:", (~mask).sum().item())
    print("Missing leads:", mask.sum().item())

    for name, loss in losses.items():

        assert torch.isfinite(loss)

        print(f"{name}: {loss.item():.8f}")

    print(
        f"Observed gradient: "
        f"{observed_grad:.8f}"
    )

    print(
        f"Missing gradient: "
        f"{missing_grad:.8f}"
    )

    print(
        f"Forward time: "
        f"{forward_time * 1000:.3f} ms"
    )

    print(
        f"Backward time: "
        f"{backward_time * 1000:.3f} ms"
    )

    if device == "cuda":

        memory = (
            torch.cuda.max_memory_allocated()
            / 1024**2
        )

        print(f"Peak VRAM: {memory:.2f} MiB")

    print("Student Gradient: PASSED")
    print("Teacher Stop Gradient: PASSED")
    print("Missing Lead Gradient: PASSED")
    print("End-to-End Total Loss: PASSED")
    print("Test passed!")


# ==================================================
# 9. INDIVIDUAL LOSS GRADIENT FLOW
# ==================================================

def test_individual_gradient_flow():

    print("\n===== Individual Loss Gradient Flow =====")

    model = ECGPretrainModel().to(device)

    criterion = ECGTotalLoss(
        lambda_time=1.0,
        lambda_freq=5.0,
        lambda_latent=0.1,
        lambda_diff=5.0
    ).to(device)

    model.train()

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

    output = model(x, mask)
    losses = criterion(output)

    def gradient_sum(module):

        total = 0.0

        for p in module.parameters():

            if p.grad is not None:

                assert torch.isfinite(p.grad).all()

                total += (
                    p.grad.detach()
                    .abs()
                    .sum()
                    .item()
                )

        return total

    names = [
        "time",
        "freq",
        "latent",
        "diff"
    ]

    weights = {
        "time": criterion.lambda_time,
        "freq": criterion.lambda_freq,
        "latent": criterion.lambda_latent,
        "diff": criterion.lambda_diff
    }

    for i, name in enumerate(names):

        model.zero_grad(set_to_none=True)

        losses[name].backward(
            retain_graph=(i < len(names) - 1)
        )

        encoder_grad = gradient_sum(
            model.student.encoder
        )

        decoder_grad = gradient_sum(
            model.student.decoder
        )

        predictor_grad = gradient_sum(
            model.student.predictor
        )

        teacher_grad = gradient_sum(
            model.teacher
        )

        print(f"\n{name.upper()} LOSS")

        print(
            f"Raw loss: "
            f"{losses[name].item():.8f}"
        )

        print(f"Weight: {weights[name]}")

        print(
            f"Encoder gradient: "
            f"{encoder_grad:.8f}"
        )

        print(
            f"Weighted encoder gradient: "
            f"{encoder_grad * weights[name]:.8f}"
        )

        print(
            f"Decoder gradient: "
            f"{decoder_grad:.8f}"
        )

        print(
            f"Predictor gradient: "
            f"{predictor_grad:.8f}"
        )

        print(
            f"Teacher gradient: "
            f"{teacher_grad:.8f}"
        )

        assert encoder_grad > 0
        assert teacher_grad == 0

        if name == "latent":

            assert predictor_grad > 0
            assert decoder_grad == 0

        else:

            assert decoder_grad > 0
            assert predictor_grad == 0

        print("Gradient Flow: PASSED")

    print("Test passed!")


# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":

    print("Device:", device)

    tests = [
        test_time_loss,
        test_frequency_loss,
        test_phase_sensitivity,
        test_latent_loss,
        test_derivative_loss,
        test_derivative_sensitivity,
        test_total_loss,
        test_end_to_end,
        test_individual_gradient_flow
    ]

    for test in tests:

        test()

        if device == "cuda":
            torch.cuda.empty_cache()

    print("\n===== ALL LOSS TESTS PASSED =====")