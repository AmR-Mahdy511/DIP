import cv2
import matplotlib.pyplot as plt
from frequency import dft, idft, fft_shift, get_spectrum
from homomorphic import homomorphic_filter

# قراءة الصورة grayscale
img = cv2.imread("test.jpg", 0)

# الفلتر
out = homomorphic_filter(img)

# الـ spectrum للعرض
spec = get_spectrum(fft_shift(dft(img)))

plt.subplot(1, 3, 1)
plt.imshow(img, cmap="gray")
plt.title("Original")

plt.subplot(1, 3, 2)
plt.imshow(spec, cmap="gray")
plt.title("Spectrum")

plt.subplot(1, 3, 3)
plt.imshow(out, cmap="gray")
plt.title("Homomorphic")

plt.show()