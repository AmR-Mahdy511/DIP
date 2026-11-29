import numpy as np
from frequency import dft, idft, fft_shift, fft_unshift, apply_mask, get_distance_map


def homomorphic_filter(image, d0=30, gamma_l=0.5, gamma_h=1.5, c=1.0):
    # 1) log
    img = np.log1p(np.float32(image))

    # 2) نروح للـ frequency ونشيفت
    spec = fft_shift(dft(img))

    # 3) الماسك: يقلل المنخفضة ويرفع العالية
    d = get_distance_map(img.shape)
    mask = (gamma_h - gamma_l) * (1 - np.exp(-c * d ** 2 / d0 ** 2)) + gamma_l
    spec = apply_mask(spec, mask)

    # 4) نرجع للصورة
    result = idft(fft_unshift(spec))

    # 5) exp عكس الـ log
    result = np.expm1(result)

    # 6) نظبط القيم من 0 لـ 255 (نتجاهل القيم الشاذة)
    low, high = np.percentile(result, (1, 99))
    result = np.clip(result, low, high)
    result = (result - low) / (high - low) * 255
    return result.astype(np.uint8)