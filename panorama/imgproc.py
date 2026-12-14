"""Low-level image operations in NumPy: Gaussian filtering, gradients, resampling.

Only image I/O and colour conversion come from OpenCV (see io_utils.py); every filter used by the
pipeline is written here.
"""
import numpy as np


def gaussian_kernel1d(sigma, radius=None):
    """Normalised 1-D Gaussian with radius ceil(3 sigma)."""
    if radius is None:
        radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return (k / k.sum()).astype(np.float32)


def convolve1d(img, k, axis):
    """Correlate a 2-D float image with a 1-D kernel along `axis`, reflecting at the border."""
    r = len(k) // 2
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r, r)
    p = np.pad(img, pad, mode="reflect")
    out = np.zeros_like(img, dtype=np.float32)
    n = img.shape[axis]
    for i, w in enumerate(k):
        if axis == 0:
            out += w * p[i:i + n, :]
        else:
            out += w * p[:, i:i + n]
    return out


def gaussian_blur(img, sigma):
    if sigma <= 0.01:
        return img.astype(np.float32, copy=True)
    k = gaussian_kernel1d(sigma)
    return convolve1d(convolve1d(img.astype(np.float32), k, 0), k, 1)


def gradients(img):
    """Central differences (zero at the border)."""
    gx = np.zeros_like(img, dtype=np.float32)
    gy = np.zeros_like(img, dtype=np.float32)
    gx[:, 1:-1] = 0.5 * (img[:, 2:] - img[:, :-2])
    gy[1:-1, :] = 0.5 * (img[2:, :] - img[:-2, :])
    return gx, gy


def downsample2(img):
    """Take every second pixel (used after the image is already blurred to 2x the base sigma)."""
    return img[::2, ::2].copy()


def upsample2(img):
    """Double the image size with bilinear interpolation (pixel centres at integer coordinates)."""
    h, w = img.shape
    ys = (np.arange(2 * h) + 0.5) / 2.0 - 0.5
    xs = (np.arange(2 * w) + 0.5) / 2.0 - 0.5
    X, Y = np.meshgrid(xs, ys)
    return bilinear(img, X, Y, fill=None)


def bilinear(img, x, y, fill=0.0):
    """Sample `img` (H, W) or (H, W, C) at float coordinates (x, y) with bilinear interpolation.

    If fill is None, coordinates are clamped to the image; otherwise samples outside the image
    get `fill`. Returns an array shaped like x (plus the channel axis).
    """
    h, w = img.shape[:2]
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    if fill is None:
        xc = np.clip(x, 0, w - 1)
        yc = np.clip(y, 0, h - 1)
        valid = None
    else:
        valid = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
        xc = np.clip(x, 0, w - 1)
        yc = np.clip(y, 0, h - 1)
    x0 = np.floor(xc).astype(np.int32)
    y0 = np.floor(yc).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    ax = xc - x0
    ay = yc - y0
    if img.ndim == 3:
        ax = ax[..., None]
        ay = ay[..., None]
    v = (img[y0, x0] * (1 - ax) * (1 - ay) + img[y0, x1] * ax * (1 - ay)
         + img[y1, x0] * (1 - ax) * ay + img[y1, x1] * ax * ay)
    if valid is not None:
        if img.ndim == 3:
            v = np.where(valid[..., None], v, fill)
        else:
            v = np.where(valid, v, fill)
    return v.astype(np.float32)


def nearest(img, x, y, fill=0.0):
    h, w = img.shape[:2]
    xi = np.rint(x).astype(np.int64)
    yi = np.rint(y).astype(np.int64)
    valid = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    v = img[np.clip(yi, 0, h - 1), np.clip(xi, 0, w - 1)].astype(np.float32)
    if img.ndim == 3:
        return np.where(valid[..., None], v, fill)
    return np.where(valid, v, fill)


def max_filter3(a):
    """3x3 maximum (border: -inf)."""
    p = np.pad(a, 1, mode="constant", constant_values=-np.inf)
    h, w = a.shape
    out = p[0:h, 0:w].copy()
    for dy in range(3):
        for dx in range(3):
            np.maximum(out, p[dy:dy + h, dx:dx + w], out=out)
    return out


def min_filter3(a):
    return -max_filter3(-a)


def max_filter(a, radius):
    """(2r+1)x(2r+1) maximum, separable."""
    p = np.pad(a, radius, mode="constant", constant_values=-np.inf)
    h, w = a.shape
    tmp = p[:, 0:w].copy()
    for dx in range(1, 2 * radius + 1):
        np.maximum(tmp, p[:, dx:dx + w], out=tmp)
    out = tmp[0:h].copy()
    for dy in range(1, 2 * radius + 1):
        np.maximum(out, tmp[dy:dy + h], out=out)
    return out
