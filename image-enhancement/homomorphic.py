import numpy as np
from frequency import dft, idft, fft_shift, fft_unshift, apply_mask, get_distance_map


def homomorphic_filter(image, d0=30, gamma_l=0.5, gamma_h=1.5, c=1.0):
    img = np.log1p(np.float32(image))

    spec = fft_shift(dft(img))

    d = get_distance_map(img.shape)
    mask = (gamma_h - gamma_l) * (1 - np.exp(-c * d ** 2 / d0 ** 2)) + gamma_l
    spec = apply_mask(spec, mask)

    result = idft(fft_unshift(spec))

    result = np.expm1(result)

    low, high = np.percentile(result, (1, 99))
    result = np.clip(result, low, high)
    result = (result - low) / (high - low) * 255
    return result.astype(np.uint8)
