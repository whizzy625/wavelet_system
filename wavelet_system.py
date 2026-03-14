from pathlib import Path
import numpy as np
import pywt


def universal_threshold(detail_coeffs):
    sigma = np.median(np.abs(detail_coeffs)) / 0.6745
    uthresh = sigma * np.sqrt(2 * np.log(len(detail_coeffs)))
    return uthresh


def wavelet_decompose(signal, wavelet="db4", level=None):
    coeffs = pywt.wavedec(signal, wavelet=wavelet, level=level)
    return coeffs


def wavelet_denoise(signal, wavelet="db4", level=None, mode="soft"):
    coeffs = wavelet_decompose(signal, wavelet, level)

    new_coeffs = [coeffs[0]]  # approximation untouched

    for cD in coeffs[1:]:
        thresh = universal_threshold(cD)
        cD_thresh = pywt.threshold(cD, thresh, mode=mode)
        new_coeffs.append(cD_thresh)

    reconstructed = pywt.waverec(new_coeffs, wavelet)
    return reconstructed[:len(signal)]


def wavelet_trend(signal, wavelet="db4", level=None):
    coeffs = wavelet_decompose(signal, wavelet, level)

    # keep only approximation, zero all detail
    trend_coeffs = [coeffs[0]]
    for cD in coeffs[1:]:
        trend_coeffs.append(np.zeros_like(cD))

    trend = pywt.waverec(trend_coeffs, wavelet)
    return trend[:len(signal)]


def high_frequency_energy(signal, wavelet="db4", level=None):
    coeffs = wavelet_decompose(signal, wavelet, level)
    energy = 0.0
    for cD in coeffs[1:]:
        energy += np.sum(cD**2)
    return energy
