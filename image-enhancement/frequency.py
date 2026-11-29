import cv2
import numpy as np


def dft(image):
    image = np.float32(image)
    return cv2.dft(image, flags=cv2.DFT_COMPLEX_OUTPUT)


def idft(spectrum):
    return cv2.idft(spectrum, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)


def fft_shift(spec):
    return np.fft.fftshift(spec, axes=(0, 1))


def fft_unshift(spec):
    return np.fft.ifftshift(spec, axes=(0, 1))


def apply_mask(spec, mask):
    return spec * np.float32(mask)[:, :, np.newaxis]


def get_distance_map(shape):
    h, w = shape
    u = np.arange(h) - h // 2
    v = np.arange(w) - w // 2
    V, U = np.meshgrid(v, u)
    return np.sqrt(U ** 2 + V ** 2).astype(np.float32)


def get_spectrum(spec):
    mag = cv2.magnitude(spec[:, :, 0], spec[:, :, 1])
    mag = np.log1p(mag)
    return cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
