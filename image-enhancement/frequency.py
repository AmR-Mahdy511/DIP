import cv2
import numpy as np


def to_frequency(image):
    freq = cv2.dft(np.float32(image), flags=cv2.DFT_COMPLEX_OUTPUT)
    return np.fft.fftshift(freq, axes=(0, 1))


def to_spatial(freq):
    freq = np.fft.ifftshift(freq, axes=(0, 1))
    return cv2.idft(freq, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)


def apply_mask(freq, mask):
    return freq * np.float32(mask)[:, :, np.newaxis]


def distance_from_center(shape):
    h, w = shape
    u = np.arange(h) - h // 2
    v = np.arange(w) - w // 2
    V, U = np.meshgrid(v, u)
    return np.sqrt(U ** 2 + V ** 2).astype(np.float32)
