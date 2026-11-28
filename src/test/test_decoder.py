import time
import torch
import torch.nn.functional as F

from model.decoder.decoder import (
    DecoderBlock,
    ECGDecoder
)

from model.encoder.encoder import ECGEncoder
from model.encoder.torch_stft import ECGSTFT


torch.manual_seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"


def synchronize():
    if device == "cuda":
        torch.cuda.synchronize()


def test_decoder_block():

    print("\n===== DecoderBlock =====")

    model = DecoderBlock(
        in_ch=512,
        out_ch=384,
        target_length=207
    ).to(device)

    x = torch.randn(
        2, 512, 104,
        device=device
    )

    with torch.no_grad():
        y = model(x)

    print("Input:", x.shape)
    print("Output:", y.shape)

    assert y.shape == (2, 384, 207)
    assert torch.isfinite(y).all()

    print("Test passed!")


def test_decoder():

    print("\n===== ECGDecoder =====")

    model = ECGDecoder().to(device)

    z = torch.randn(
        9, 512, 104,
        device=device,
        requires_grad=True
    )

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    synchronize()
    start = time.perf_counter()

    x = model(z)

    synchronize()
    forward_time = time.perf_counter() - start

    target = torch.randn_like(x)

    loss = F.mse_loss(x, target)

    synchronize()
    start = time.perf_counter()

    loss.backward()

    synchronize()
    backward_time = time.perf_counter() - start

    params = sum(
        p.numel()
        for p in model.parameters()
    )

    print("Device:", device)
    print("Input:", z.shape)
    print("Output:", x.shape)
    print(f"Parameters: {params:,}")
    print(f"Model size FP32: {params * 4 / 1e6:.6f} MB")
    print(f"Loss: {loss.item():.6f}")
    print(f"Forward time: {forward_time * 1000:.3f} ms")
    print(f"Backward time: {backward_time * 1000:.3f} ms")

    if device == "cuda":
        memory = torch.cuda.max_memory_allocated()
        print(f"Peak VRAM: {memory / 1024**2:.2f} MiB")

    assert x.shape == (9, 4096)
    assert torch.isfinite(x).all()

    assert z.grad is not None
    assert torch.isfinite(z.grad).all()
    assert z.grad.abs().sum() > 0

    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name

    print("Forward: PASSED")
    print("Backward: PASSED")
    print("Gradient: PASSED")
    print("Test passed!")


def test_missing_lead_decoding():

    print("\n===== Missing Lead Decoding =====")

    model = ECGDecoder().to(device)
    model.eval()

    z = torch.randn(
        2, 12, 104, 512,
        device=device
    )

    x = torch.randn(
        2, 12, 4096,
        device=device
    )

    mask = torch.ones(
        2, 12,
        dtype=torch.bool,
        device=device
    )

    mask[0, [0, 1, 6]] = False
    mask[1, [0, 2, 4, 6, 8]] = False

    with torch.no_grad():

        x_missing = model.decode_missing(
            z, mask
        )

        x_out = model.reconstruct(
            z, x, mask
        )

    print("Latent:", z.shape)
    print("Observed:", (~mask).sum(1).tolist())
    print("Missing:", mask.sum(1).tolist())
    print("Missing output:", x_missing.shape)
    print("Final output:", x_out.shape)

    assert x_missing.shape == (16, 4096)
    assert x_out.shape == (2, 12, 4096)

    # Preserve observed leads exactly
    assert torch.equal(
        x_out[~mask],
        x[~mask]
    )

    assert torch.allclose(
        x_out[mask],
        x_missing
    )

    print("Observed Lead Preservation: PASSED")
    print("Test passed!")


def test_arbitrary_missing():

    print("\n===== Arbitrary Missing Leads =====")

    model = ECGDecoder().to(device)
    model.eval()

    z = torch.randn(
        1, 12, 104, 512,
        device=device
    )

    x = torch.randn(
        1, 12, 4096,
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
                12,
                device=device
            )[:n_missing]

            mask[0, indices] = True

            x_out = model.reconstruct(
                z, x, mask
            )

            assert x_out.shape == (1, 12, 4096)
            assert torch.isfinite(x_out).all()

            assert torch.equal(
                x_out[~mask],
                x[~mask]
            )

            print(
                f"Missing: {n_missing:2d} | "
                f"Observed: {12-n_missing:2d} | "
                "PASSED"
            )

    print("Test passed!")


def test_end_to_end():

    print("\n===== Encoder + Decoder =====")

    encoder = ECGEncoder().to(device)
    decoder = ECGDecoder().to(device)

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

    mask[:, [0, 1, 6]] = False

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Encoder
    z = encoder(x, mask)

    # Decoder
    x_missing = decoder.decode_missing(
        z, mask
    )

    target = x[mask].detach()

    # Waveform reconstruction loss
    loss = F.l1_loss(
        x_missing,
        target
    )

    loss.backward()

    encoder_grad = sum(
        p.grad.abs().sum().item()
        for p in encoder.parameters()
        if p.grad is not None
    )

    decoder_grad = sum(
        p.grad.abs().sum().item()
        for p in decoder.parameters()
        if p.grad is not None
    )

    observed_grad = (
        x.grad[~mask].abs().sum().item()
    )

    missing_grad = (
        x.grad[mask].abs().sum().item()
    )

    print("Input:", x.shape)
    print("Latent:", z.shape)
    print("Reconstruction:", x_missing.shape)
    print(f"Loss: {loss.item():.6f}")
    print(f"Encoder gradient: {encoder_grad:.8f}")
    print(f"Decoder gradient: {decoder_grad:.8f}")
    print(f"Observed gradient: {observed_grad:.8f}")
    print(f"Missing gradient: {missing_grad:.8f}")

    if device == "cuda":
        memory = torch.cuda.max_memory_allocated()
        print(f"Peak VRAM: {memory / 1024**2:.2f} MiB")

    assert x_missing.shape == (9, 4096)
    assert torch.isfinite(loss)

    assert encoder_grad > 0
    assert decoder_grad > 0

    assert observed_grad > 0
    assert missing_grad == 0

    print("End-to-End Gradient: PASSED")
    print("Test passed!")


def test_frequency_gradient():

    print("\n===== Frequency Loss Gradient =====")

    decoder = ECGDecoder().to(device)
    stft = ECGSTFT().to(device)

    z = torch.randn(
        3, 512, 104,
        device=device,
        requires_grad=True
    )

    x_pred = decoder(z)
    x_true = torch.randn_like(x_pred)

    # Add lead dimension
    s_pred = stft(x_pred.unsqueeze(1))
    s_true = stft(x_true.unsqueeze(1))

    # Complex STFT loss
    loss = F.l1_loss(s_pred, s_true)

    loss.backward()

    print("Waveform:", x_pred.shape)
    print("Complex STFT:", s_pred.shape)
    print(f"Frequency loss: {loss.item():.8f}")

    assert s_pred.shape == (3, 1, 2, 129, 104)

    assert z.grad is not None
    assert torch.isfinite(z.grad).all()
    assert z.grad.abs().sum() > 0

    print("STFT Gradient Flow: PASSED")
    print("Test passed!")


if __name__ == "__main__":

    tests = [
        test_decoder_block,
        test_decoder,
        test_missing_lead_decoding,
        test_arbitrary_missing,
        test_end_to_end,
        test_frequency_gradient
    ]

    for test in tests:

        test()

        if device == "cuda":
            torch.cuda.empty_cache()

    print("\n===== ALL DECODER TESTS PASSED =====")