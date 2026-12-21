import time
import torch
import torch.nn.functional as F

from model.ssl.predictor import LatentPredictor
from model.ssl.teacher import EMATeacher
from model.ssl.pretrain_model import ECGPretrainModel

from model.encoder.encoder import ECGEncoder


torch.manual_seed(42)

device = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


def synchronize():
    if device == "cuda":
        torch.cuda.synchronize()


def test_predictor():

    print("\n===== Latent Predictor =====")

    model = LatentPredictor().to(device)

    z = torch.randn(
        9, 104, 512,
        device=device,
        requires_grad=True
    )

    y = model(z)

    loss = F.mse_loss(
        y,
        torch.randn_like(y)
    )

    loss.backward()

    params = sum(
        p.numel()
        for p in model.parameters()
    )

    print("Input:", z.shape)
    print("Output:", y.shape)
    print(f"Parameters: {params:,}")

    assert y.shape == (9, 104, 512)

    assert z.grad is not None
    assert torch.isfinite(z.grad).all()
    assert z.grad.abs().sum() > 0

    for p in model.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()

    print("Forward: PASSED")
    print("Backward: PASSED")
    print("Test passed!")


def test_teacher_initialization():

    print("\n===== Teacher Initialization =====")

    student = ECGEncoder().to(device)

    teacher = EMATeacher(
        student
    ).to(device)

    for s, t in zip(
        student.parameters(),
        teacher.parameters()
    ):

        assert torch.equal(s, t)

        # Independent parameter storage
        assert s.data_ptr() != t.data_ptr()

        # Teacher frozen
        assert not t.requires_grad

    teacher.train()

    assert not teacher.training
    assert not teacher.encoder.training

    print("Weight Copy: PASSED")
    print("Independent Parameters: PASSED")
    print("Frozen Parameters: PASSED")
    print("Teacher Eval Mode: PASSED")
    print("Test passed!")


def test_ema_update():

    print("\n===== EMA Update =====")

    student = ECGEncoder().to(device)

    teacher = EMATeacher(
        student,
        momentum=0.996
    ).to(device)

    s = next(student.parameters())
    t = next(teacher.parameters())

    old_teacher = t.detach().clone()

    with torch.no_grad():

        # Simulate a student update
        s.add_(1.0)

        expected = (
            0.996 * old_teacher
            + 0.004 * s
        )

    teacher.update(student)

    error = (
        t - expected
    ).abs().max().item()

    print(f"EMA maximum error: {error:.10f}")

    assert torch.allclose(
        t,
        expected,
        atol=1e-6,
        rtol=1e-5
    )

    assert not torch.equal(
        old_teacher,
        t
    )

    # Check buffer synchronization
    s_buffers = dict(
        student.named_buffers()
    )

    for name, t_buffer in (
        teacher.encoder.named_buffers()
    ):

        assert torch.equal(
            t_buffer,
            s_buffers[name]
        )

    print("EMA Update: PASSED")
    print("Buffer Synchronization: PASSED")
    print("Test passed!")


def test_teacher_forward():

    print("\n===== Teacher Forward =====")

    student = ECGEncoder().to(device)

    teacher = EMATeacher(
        student
    ).to(device)

    x = torch.randn(
        1, 12, 4096,
        device=device
    )

    z1 = teacher(x)
    z2 = teacher(x)

    print("Input:", x.shape)
    print("Output:", z1.shape)
    print("Requires grad:", z1.requires_grad)

    assert z1.shape == (1, 12, 104, 512)

    assert not z1.requires_grad

    assert torch.isfinite(z1).all()

    assert torch.allclose(
        z1, z2,
        atol=1e-6
    )

    print("Stop Gradient: PASSED")
    print("Deterministic Forward: PASSED")
    print("Test passed!")


def test_pretrain_model():

    print("\n===== ECG Pretrain Model =====")

    model = ECGPretrainModel().to(device)

    model.train()

    assert model.student.training
    assert not model.teacher.training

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

    synchronize()
    start = time.perf_counter()

    output = model(x, mask)

    synchronize()
    forward_time = time.perf_counter() - start

    # Temporary losses for testing
    loss_waveform = F.l1_loss(
        output["waveform_pred"],
        output["waveform_target"]
    )

    loss_latent = F.mse_loss(
        output["latent_pred"],
        output["latent_target"]
    )

    loss = loss_waveform + loss_latent

    synchronize()
    start = time.perf_counter()

    loss.backward()

    synchronize()
    backward_time = time.perf_counter() - start

    print("Input:", x.shape)
    print("Mask:", mask.int().tolist())

    for name, value in output.items():
        print(name, ":", value.shape)

    print(f"Waveform loss: {loss_waveform.item():.6f}")
    print(f"Latent loss: {loss_latent.item():.6f}")
    print(f"Total loss: {loss.item():.6f}")

    assert output["latent_pred"].shape == (
        9, 104, 512
    )

    assert output["latent_target"].shape == (
        9, 104, 512
    )

    assert output["waveform_pred"].shape == (
        9, 4096
    )

    assert output["waveform_target"].shape == (
        9, 4096
    )

    assert torch.isfinite(loss)

    # Check student gradients
    for name, p in (
        model.student.named_parameters()
    ):

        assert p.grad is not None, name

        assert torch.isfinite(
            p.grad
        ).all(), name

    # Check teacher gradients
    for p in model.teacher.parameters():

        assert p.grad is None
        assert not p.requires_grad

    # Check detached targets
    assert not output[
        "latent_target"
    ].requires_grad

    assert not output[
        "waveform_target"
    ].requires_grad

    observed_grad = (
        x.grad[~mask].abs().sum().item()
    )

    missing_grad = (
        x.grad[mask].abs().sum().item()
    )

    assert observed_grad > 0
    assert missing_grad == 0

    print(f"Observed gradient: {observed_grad:.8f}")
    print(f"Missing gradient: {missing_grad:.8f}")

    student_params = sum(
        p.numel()
        for p in model.student.parameters()
    )

    teacher_params = sum(
        p.numel()
        for p in model.teacher.parameters()
    )

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(f"Student parameters: {student_params:,}")
    print(f"Teacher parameters: {teacher_params:,}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    print(f"Forward time: {forward_time * 1000:.3f} ms")
    print(f"Backward time: {backward_time * 1000:.3f} ms")

    if device == "cuda":

        memory = (
            torch.cuda.max_memory_allocated()
            / 1024**2
        )

        print(f"Peak VRAM: {memory:.2f} MiB")

    print("Student Gradient: PASSED")
    print("Teacher Stop Gradient: PASSED")
    print("Missing Lead Gradient: PASSED")
    print("Test passed!")


def test_information_leakage():

    print("\n===== Student Information Leakage =====")

    model = ECGPretrainModel().to(device)
    model.eval()

    x1 = torch.randn(
        1, 12, 4096,
        device=device
    )

    mask = torch.ones(
        1, 12,
        dtype=torch.bool,
        device=device
    )

    mask[:, [0, 1, 6]] = False

    x2 = x1.clone()
    x2[mask] = torch.randn_like(
        x2[mask]
    ) * 100

    with torch.no_grad():

        out1 = model(x1, mask)
        out2 = model(x2, mask)

    latent_diff = (
        out1["latent_pred"]
        - out2["latent_pred"]
    ).abs().max().item()

    waveform_diff = (
        out1["waveform_pred"]
        - out2["waveform_pred"]
    ).abs().max().item()

    teacher_diff = (
        out1["latent_target"]
        - out2["latent_target"]
    ).abs().mean().item()

    print(f"Student latent difference: {latent_diff:.8f}")
    print(f"Student waveform difference: {waveform_diff:.8f}")
    print(f"Teacher target difference: {teacher_diff:.8f}")

    assert torch.allclose(
        out1["latent_pred"],
        out2["latent_pred"],
        atol=1e-6
    )

    assert torch.allclose(
        out1["waveform_pred"],
        out2["waveform_pred"],
        atol=1e-6
    )

    assert teacher_diff > 0

    print("No Student Information Leakage")
    print("Test passed!")


def test_optimizer_step():

    print("\n===== Optimizer + EMA Step =====")

    model = ECGPretrainModel().to(device)

    model.train()

    optimizer = torch.optim.AdamW(
        model.student.parameters(),
        lr=1e-4
    )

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

    s = next(
        model.student.encoder.parameters()
    )

    t = next(
        model.teacher.encoder.parameters()
    )

    old_student = s.detach().clone()
    old_teacher = t.detach().clone()

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    optimizer.zero_grad(set_to_none=True)

    output = model(x, mask)

    loss = (
        F.l1_loss(
            output["waveform_pred"],
            output["waveform_target"]
        )
        + F.mse_loss(
            output["latent_pred"],
            output["latent_target"]
        )
    )

    loss.backward()

    optimizer.step()

    # Teacher unchanged before EMA
    assert torch.equal(t, old_teacher)

    # Student must change
    assert not torch.equal(s, old_student)

    model.update_teacher()

    expected = (
        0.996 * old_teacher
        + 0.004 * s.detach()
    )

    assert torch.allclose(
        t,
        expected,
        atol=1e-6,
        rtol=1e-5
    )

    student_change = (
        s - old_student
    ).abs().mean().item()

    teacher_change = (
        t - old_teacher
    ).abs().mean().item()

    print(f"Student change: {student_change:.10f}")
    print(f"Teacher change: {teacher_change:.10f}")

    assert student_change > 0
    assert teacher_change > 0

    if device == "cuda":

        memory = (
            torch.cuda.max_memory_allocated()
            / 1024**2
        )

        print(f"Peak VRAM: {memory:.2f} MiB")

    print("Optimizer Step: PASSED")
    print("EMA After Optimizer: PASSED")
    print("Test passed!")


if __name__ == "__main__":

    tests = [
        test_predictor,
        test_teacher_initialization,
        test_ema_update,
        test_teacher_forward,
        test_pretrain_model,
        test_information_leakage,
        test_optimizer_step
    ]

    for test in tests:

        test()

        if device == "cuda":
            torch.cuda.empty_cache()

    print(
        "\n===== ALL TEACHER STUDENT "
        "TESTS PASSED ====="
    )