import numpy as np
from scipy.signal import butter, sosfiltfilt, stft, istft


def filter_ecg(ecg, fs=400, lowcut=0.5,
               highcut=40, order=4):
    """Loc nhieu ECG."""
    sos = butter(
        order, [lowcut, highcut],
        fs=fs, btype="bandpass", output="sos"
    )
    return sosfiltfilt(
        sos, ecg, axis=-1
    ).astype(np.float32)


def compute_stft(ecg, fs=400, nperseg=160,
                 noverlap=120, nfft=256):
    """Bien doi STFT."""
    return stft(
        np.asarray(ecg, dtype=np.float32),
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        axis=-1,
        boundary="zeros",
        padded=True
    )


def compute_istft(Zxx, fs=400, nperseg=160,
                  noverlap=120, nfft=256,
                  length=None):
    """Tai tao tin hieu ECG."""
    _, ecg = istft(
        Zxx,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        freq_axis=-2,
        time_axis=-1
    )
    return ecg[..., :length].astype(np.float32)


def magnitude(Zxx):
    return np.abs(Zxx)


def phase(Zxx):
    return np.angle(Zxx)


def power_db(Zxx):
    return 10 * np.log10(np.abs(Zxx)**2 + 1e-12)


def to_real_imag(Zxx):
    return np.stack(
        [Zxx.real, Zxx.imag], axis=-3
    ).astype(np.float32)


def to_complex(features):
    return (
        features[..., 0, :, :]
        + 1j * features[..., 1, :, :]
    )