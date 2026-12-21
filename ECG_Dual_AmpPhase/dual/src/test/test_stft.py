import numpy as np

from ecg_stft import (
    filter_ecg,
    compute_stft,
    compute_istft,
    to_real_imag,
    to_complex
)

# ECG 12 chuyen dao gia lap
ecg = np.random.randn(12, 4096).astype(np.float32)

# Loc nhieu
x_time = filter_ecg(ecg)

# STFT
f, t, Zxx = compute_stft(x_time)

# Dau vao CNN 2D
x_freq = to_real_imag(Zxx)

# Khoi phuc ma tran phuc
Zxx_rec = to_complex(x_freq)

# ISTFT
ecg_rec = compute_istft(
    Zxx_rec,
    length=x_time.shape[-1]
)

# Sai so tai tao
rmse = np.sqrt(np.mean((x_time - ecg_rec)**2))

print("CNN 1D:", x_time.shape)
print("STFT:", Zxx.shape)
print("CNN 2D:", x_freq.shape)
print("Reconstruction:", ecg_rec.shape)
print("RMSE:", rmse)

np.testing.assert_allclose(
    x_time, ecg_rec, atol=1e-6
)

print("Test passed!")