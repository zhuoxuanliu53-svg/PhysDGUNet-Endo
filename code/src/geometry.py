"""Invertible nominal fisheye geometry and smooth hidden-deviation fields.

Coordinate conventions
----------------------
All *normalised* coordinates use the ``grid_sample`` convention: an image of
size ``(H, W)`` has pixel centres at ``u = 2*(x + 0.5)/W - 1`` and
``v = 2*(y + 0.5)/H - 1``, so the image boundary is ``[-1, 1]`` and pixel
centres are inset by half a pixel.  The target (undistorted) square is
``[-1, 1]^2``; the sensor (distorted) image is a disk of radius
``sensor_valid_radius`` in the same normalised units.

The nominal radial map is

    r(rho) = C(s) * rho / sqrt(1 + s * rho**2),
    C(s)   = sqrt((1 + 2*s) / 2),

which sends the target-square corner ``rho = sqrt(2)`` to ``r = 1`` and has an
analytic inverse

    rho(r) = r / sqrt(C(s)**2 - s * r**2).

On top of the radial map we allow an anisotropic scale, a rotation and a
centre offset.  The composition remains analytically invertible.

``SmoothDeviation`` is a *hidden* smooth vector field in target-normalised
coordinates.  It is used only by the synthetic observation generator and by
evaluation; it is never an input to the model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# basic grid helpers
# ---------------------------------------------------------------------------

def normalized_grid(height: int, width: int) -> np.ndarray:
    """Return ``[H, W, 2]`` normalised pixel-centre coordinates (x, y)."""
    xs = (np.arange(width, dtype=np.float64) + 0.5) * (2.0 / width) - 1.0
    ys = (np.arange(height, dtype=np.float64) + 0.5) * (2.0 / height) - 1.0
    gx, gy = np.meshgrid(xs, ys)
    return np.stack([gx, gy], axis=-1)


def norm_to_pixel(u: np.ndarray, size: int) -> np.ndarray:
    """Map one normalised axis to pixel-centre coordinates.

    ``u = 2*(x+0.5)/size - 1``  <=>  ``x = (u+1)*size/2 - 0.5``.
    """
    return (u + 1.0) * (size / 2.0) - 0.5


def pixel_to_norm(x: np.ndarray, size: int) -> np.ndarray:
    return (x + 0.5) * (2.0 / size) - 1.0


# ---------------------------------------------------------------------------
# nominal geometry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FisheyeParams:
    """Parameters of one nominal fisheye calibration.

    Attributes
    ----------
    k:
        Radial barrel strength (``k > 0``).  ``k = 1`` is a moderate fisheye.
    center_x, center_y:
        Sensor-normalised centre of the optical axis.
    theta:
        Sensor-plane rotation of the distortion pattern (radians).
    scale_x, scale_y:
        Extra anisotropic sensor scale (nominally 1).
    sensor_valid_radius:
        Radius of the valid sensor disk in normalised sensor coordinates.
    """

    k: float = 1.0
    center_x: float = 0.0
    center_y: float = 0.0
    theta: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0
    sensor_valid_radius: float = 0.995

    # -- derived constants -------------------------------------------------
    @property
    def c(self) -> float:
        return float(np.sqrt((1.0 + 2.0 * self.k) / 2.0))

    def as_vector(self) -> np.ndarray:
        return np.array(
            [self.k, self.center_x, self.center_y, self.theta,
             self.scale_x, self.scale_y], dtype=np.float64
        )

    @classmethod
    def from_vector(cls, v, sensor_valid_radius: float = 0.995) -> "FisheyeParams":
        v = np.asarray(v, dtype=np.float64).reshape(-1)
        return cls(k=float(v[0]), center_x=float(v[1]), center_y=float(v[2]),
                   theta=float(v[3]), scale_x=float(v[4]), scale_y=float(v[5]),
                   sensor_valid_radius=float(sensor_valid_radius))

    # -- radial map --------------------------------------------------------
    def radius(self, rho: np.ndarray) -> np.ndarray:
        """Nominal target radius -> sensor radius (both positive)."""
        return self.c * rho / np.sqrt(1.0 + self.k * rho * rho)

    def radius_inv(self, r: np.ndarray) -> np.ndarray:
        """Sensor radius -> target radius (analytic inverse)."""
        inside = self.c * self.c - self.k * r * r
        # Values outside the analytic domain should not occur for r <= 1
        # because C^2 - k = 1/2 > 0.  Guard anyway.
        inside = np.maximum(inside, 1e-12)
        return r / np.sqrt(inside)

    # -- forward / inverse -------------------------------------------------
    def target_to_sensor(self, q: np.ndarray) -> np.ndarray:
        """Map ``[..., 2]`` normalised target coordinates to sensor coordinates."""
        q = np.asarray(q, dtype=np.float64)
        rho = np.linalg.norm(q, axis=-1, keepdims=True)
        safe = np.maximum(rho, 1e-12)
        g = self.c / np.sqrt(1.0 + self.k * rho * rho)  # r / rho
        # (r/rho) * q, with the correct limit at rho = 0 (g(0) = C).
        p = g * q
        p = p * np.array([self.scale_x, self.scale_y])
        ct, st = np.cos(self.theta), np.sin(self.theta)
        px = ct * p[..., 0] - st * p[..., 1]
        py = st * p[..., 0] + ct * p[..., 1]
        return np.stack([px + self.center_x, py + self.center_y], axis=-1)

    def sensor_to_target(self, p: np.ndarray) -> np.ndarray:
        """Map ``[..., 2]`` normalised sensor coordinates to target coordinates."""
        p = np.asarray(p, dtype=np.float64)
        x = p[..., 0] - self.center_x
        y = p[..., 1] - self.center_y
        ct, st = np.cos(-self.theta), np.sin(-self.theta)
        xr = ct * x - st * y
        yr = st * x + ct * y
        u = xr / self.scale_x
        v = yr / self.scale_y
        r = np.sqrt(u * u + v * v)
        rho = self.radius_inv(r)
        safe = np.maximum(r, 1e-12)
        qx = rho * u / safe
        qy = rho * v / safe
        return np.stack([qx, qy], axis=-1)

    # -- analytic Jacobian -------------------------------------------------
    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """Analytic Jacobian ``d p / d q`` of shape ``[..., 2, 2]``.

        ``p = c + R S g(rho) q`` with ``g(rho) = C / sqrt(1 + k rho^2)``.
        Therefore

            dp/dq = R S [ g I + g'(rho) q q^T / rho ]

        and at ``rho = 0`` the second term vanishes, leaving ``C R S``.
        """
        q = np.asarray(q, dtype=np.float64)
        rho = np.linalg.norm(q, axis=-1, keepdims=True)
        safe = np.maximum(rho, 1e-12)
        g = self.c / np.sqrt(1.0 + self.k * rho * rho)
        gp = -self.c * self.k * rho / np.power(1.0 + self.k * rho * rho, 1.5)
        # grad g = g'(rho) * q / rho, so the outer product is divided by rho
        # (not rho^2); the product g' * (q q^T / rho) tends to zero at rho=0.
        outer = q[..., :, None] * q[..., None, :] / safe[..., None]
        # g and gp already have a trailing singleton dimension from keepdims;
        # one additional axis makes them broadcast against the 2x2 identity.
        base = g[..., None] * np.eye(2) + gp[..., None] * outer
        sm = np.diag([self.scale_x, self.scale_y])
        ct, st = np.cos(self.theta), np.sin(self.theta)
        rot = np.array([[ct, -st], [st, ct]])
        return rot @ sm @ base

    # -- pixel-space fields ------------------------------------------------
    def target_fields(
        self,
        target_hw: Tuple[int, int],
        sensor_hw: Tuple[int, int],
        target_valid_radius: float = 0.995,
    ) -> dict:
        """Nominal geometry fields on the target pixel grid.

        Returns a dict with
        ``p0``      [2, Ht, Wt] sensor pixel-centre coordinates,
        ``p0_norm`` [2, Ht, Wt] sensor normalised coordinates,
        ``J``       [4, Ht, Wt] ``d p_pix / d q_pix`` (row-major),
        ``valid``   [Ht, Wt] target validity (sensor disk and target disk),
        ``q_norm``  [2, Ht, Wt] target normalised coordinates.
        """
        ht, wt = target_hw
        hs, ws = sensor_hw
        q = normalized_grid(ht, wt)                       # [Ht, Wt, 2]
        p = self.target_to_sensor(q)                      # sensor normalised
        jn = self.jacobian(q)
        # du/dx = 2/W for both grids, so
        # dp_pix/dq_pix = (Ws/2)/(Wt/2) * dp_norm/dq_norm = Ws/Wt * jn.
        jp = jn * (ws / wt)
        p_pix = norm_to_pixel(p, ws)
        # ``norm_to_pixel`` assumes both axes have the same size; apply per axis.
        p_pix = np.stack([
            norm_to_pixel(p[..., 0], ws),
            norm_to_pixel(p[..., 1], hs),
        ], axis=-1)
        rho = np.linalg.norm(q, axis=-1)
        r = np.linalg.norm(p, axis=-1)
        valid = (r <= self.sensor_valid_radius) & (rho <= target_valid_radius)
        return {
            "p0": np.moveaxis(p_pix, -1, 0).astype(np.float32),
            "p0_norm": np.moveaxis(p, -1, 0).astype(np.float32),
            "J": np.stack([jp[..., 0, 0], jp[..., 0, 1],
                           jp[..., 1, 0], jp[..., 1, 1]], axis=0).astype(np.float32),
            "valid": valid.astype(np.float32),
            "q_norm": np.moveaxis(q, -1, 0).astype(np.float32),
        }


# ---------------------------------------------------------------------------
# hidden smooth deviation
# ---------------------------------------------------------------------------

class SmoothDeviation:
    """A smooth vector field in target-normalised coordinates.

    The field is represented by a small coarse grid (default 5x5) over
    ``[-extent, extent]^2`` and bilinearly interpolated.  It is the hidden
    ``delta`` of the synthetic forward model: it is *not* available to the
    model at inference.

    Construction helpers produce
      * ``smooth``   : random low-frequency displacement,
      * ``radial``   : a pure radial bias,
      * ``tangential``: a pure swirl,
      * ``bump``     : one local Gaussian bump,
      * ``mixed``    : random smooth field plus one local bump.
    """

    def __init__(self, coeffs: np.ndarray, extent: float = 1.5,
                 max_magnitude: Optional[float] = None):
        coeffs = np.asarray(coeffs, dtype=np.float64)
        if coeffs.ndim != 3 or coeffs.shape[0] != 2:
            raise ValueError("coeffs must have shape [2, G, G]")
        self.coeffs = coeffs
        self.extent = float(extent)
        self.max_magnitude = max_magnitude

    @property
    def grid_size(self) -> int:
        return self.coeffs.shape[-1]

    def __call__(self, q: np.ndarray) -> np.ndarray:
        """Evaluate the displacement at ``[..., 2]`` target-normalised points."""
        q = np.asarray(q, dtype=np.float64)
        g = self.grid_size
        # Map q from [-extent, extent] to [-1, 1] for grid_sample-like indexing.
        u = q / self.extent  # [..., 2]
        # Bilinear interpolation on the coarse grid with edge clamping.
        # Grid coordinates in [-1, 1] -> pixel coordinates in [0, g-1].
        gx = (u[..., 0] + 1.0) * (g - 1) / 2.0
        gy = (u[..., 1] + 1.0) * (g - 1) / 2.0
        gx = np.clip(gx, 0.0, g - 1.0)
        gy = np.clip(gy, 0.0, g - 1.0)
        x0 = np.floor(gx).astype(np.int64)
        y0 = np.floor(gy).astype(np.int64)
        x1 = np.minimum(x0 + 1, g - 1)
        y1 = np.minimum(y0 + 1, g - 1)
        fx = gx - x0
        fy = gy - y0

        def lerp(c):
            c00 = c[..., y0, x0]
            c01 = c[..., y0, x1]
            c10 = c[..., y1, x0]
            c11 = c[..., y1, x1]
            return ((1 - fy) * ((1 - fx) * c00 + fx * c01)
                    + fy * ((1 - fx) * c10 + fx * c11))

        return np.stack([lerp(self.coeffs[0]), lerp(self.coeffs[1])], axis=-1)

    def __repr__(self) -> str:
        return (f"SmoothDeviation(grid={self.grid_size}, extent={self.extent}, "
                f"max={self.max_magnitude})")


def _scale_to_max(field: np.ndarray, max_magnitude: float) -> np.ndarray:
    peak = float(np.max(np.linalg.norm(field, axis=0)))
    if peak > 1e-12:
        field = field * (max_magnitude / peak)
    return field


def make_deviation(
    rng: np.random.Generator,
    max_magnitude: float = 0.02,
    mode: str = "mixed",
    grid_size: int = 5,
    extent: float = 1.5,
) -> SmoothDeviation:
    """Sample a reproducible hidden deviation field.

    ``max_magnitude`` is in target-normalised units (``1.0`` is half the
    target width).  ``0.02`` corresponds to about 2.6 target pixels when the
    target is 256 pixels wide, or 5.1 pixels at 512.
    """
    g = grid_size
    axis = np.linspace(-extent, extent, g)
    xx, yy = np.meshgrid(axis, axis)  # [g, g]

    if mode == "radial":
        amp = rng.uniform(0.4, 1.0) * max_magnitude
        r = np.sqrt(xx * xx + yy * yy)
        field = np.stack([amp * xx, amp * yy], axis=0)
        # normalise so that the maximum displacement is max_magnitude
        field = _scale_to_max(field, max_magnitude * rng.uniform(0.7, 1.0))
    elif mode == "tangential":
        amp = rng.uniform(0.4, 1.0) * max_magnitude
        field = np.stack([-amp * yy, amp * xx], axis=0)
        field = _scale_to_max(field, max_magnitude * rng.uniform(0.7, 1.0))
    elif mode == "bump":
        cx, cy = rng.uniform(-0.8, 0.8, size=2)
        width = rng.uniform(0.25, 0.6)
        ang = rng.uniform(0, 2 * np.pi)
        amp = max_magnitude * rng.uniform(0.7, 1.0)
        gauss = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * width ** 2))
        field = np.stack([amp * np.cos(ang) * gauss,
                          amp * np.sin(ang) * gauss], axis=0)
    elif mode == "smooth":
        field = rng.normal(size=(2, g, g))
        field = _smooth_coarse(field)
        field = _scale_to_max(field, max_magnitude * rng.uniform(0.6, 1.0))
    elif mode == "mixed":
        field = rng.normal(size=(2, g, g))
        field = _smooth_coarse(field)
        # add a local bump
        cx, cy = rng.uniform(-0.9, 0.9, size=2)
        width = rng.uniform(0.25, 0.55)
        ang = rng.uniform(0, 2 * np.pi)
        amp = max_magnitude * rng.uniform(0.4, 0.8)
        gauss = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * width ** 2))
        field = field + np.stack([amp * np.cos(ang) * gauss,
                                  amp * np.sin(ang) * gauss], axis=0)
        field = _scale_to_max(field, max_magnitude * rng.uniform(0.8, 1.0))
    else:
        raise ValueError(f"unknown deviation mode: {mode}")

    return SmoothDeviation(field.astype(np.float64), extent=extent,
                           max_magnitude=max_magnitude)


def _smooth_coarse(field: np.ndarray) -> np.ndarray:
    """Small separable [1, 2, 1] smoothing on a coarse [2, G, G] grid."""
    out = field.copy()
    for axis in (-2, -1):
        out = (np.roll(out, 1, axis=axis) + 2.0 * out + np.roll(out, -1, axis=axis)) / 4.0
    return out


def deviation_from_coeffs(coeffs: np.ndarray, extent: float = 1.5,
                          max_magnitude: Optional[float] = None) -> SmoothDeviation:
    return SmoothDeviation(coeffs, extent=extent, max_magnitude=max_magnitude)


# ---------------------------------------------------------------------------
# geometry sampling helpers used by data generation and evaluation
# ---------------------------------------------------------------------------

def sample_bilinear(image: np.ndarray, coords: np.ndarray,
                    mode: str = "nearest") -> np.ndarray:
    """Sample ``image`` ``[C, H, W]`` at normalised ``coords`` ``[..., 2]``.

    Vectorised bilinear interpolation with either ``nearest`` edge handling or
    zero padding outside the image.  This is a numpy reference used by the data
    generator; the model uses torch's ``grid_sample`` with the same
    normalised-coordinate convention.
    """
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 3:
        raise ValueError("image must be [C,H,W]")
    C, H, W = image.shape
    x = norm_to_pixel(coords[..., 0], W)
    y = norm_to_pixel(coords[..., 1], H)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = x - x0
    fy = y - y0
    x0c = np.clip(x0, 0, W - 1)
    x1c = np.clip(x0 + 1, 0, W - 1)
    y0c = np.clip(y0, 0, H - 1)
    y1c = np.clip(y0 + 1, 0, H - 1)
    out = np.empty((C,) + x.shape, dtype=np.float64)
    for c in range(C):
        v00 = image[c][y0c, x0c]
        v01 = image[c][y0c, x1c]
        v10 = image[c][y1c, x0c]
        v11 = image[c][y1c, x1c]
        val = ((1.0 - fy) * ((1.0 - fx) * v00 + fx * v01)
               + fy * ((1.0 - fx) * v10 + fx * v11))
        if mode == "zeros":
            inside = (x >= -0.5) & (x <= W - 0.5) & (y >= -0.5) & (y <= H - 0.5)
            val = val * inside
        out[c] = val
    return out


def target_valid_mask(params: FisheyeParams, target_hw: Tuple[int, int],
                      sensor_hw: Tuple[int, int],
                      target_valid_radius: float = 0.995,
                      subsample: int = 2) -> np.ndarray:
    """Target validity: every target subcell maps inside the sensor disk."""
    ht, wt = target_hw
    q = normalized_grid(ht, wt)
    # sample a few sub-positions inside each output pixel
    offs = (np.arange(subsample, dtype=np.float64) + 0.5) / subsample - 0.5
    valid = np.ones((ht, wt), dtype=bool)
    for oy in offs:
        for ox in offs:
            qs = q + np.array([ox * (2.0 / wt), oy * (2.0 / ht)])
            p = params.target_to_sensor(qs)
            r = np.linalg.norm(p, axis=-1)
            valid &= (r <= params.sensor_valid_radius)
    rho = np.linalg.norm(q, axis=-1)
    valid &= (rho <= target_valid_radius)
    return valid


# ---------------------------------------------------------------------------
# a small self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    params = FisheyeParams(k=1.0, center_x=0.03, center_y=-0.02,
                           theta=0.1, scale_x=1.02, scale_y=0.98)
    q = rng.uniform(-1.2, 1.2, size=(1000, 2))
    p = params.target_to_sensor(q)
    q2 = params.sensor_to_target(p)
    print("round-trip max error:", np.max(np.abs(q2 - q)))
    # finite-difference Jacobian check
    eps = 1e-6
    J = params.jacobian(q)
    for i in range(2):
        dq = np.zeros_like(q)
        dq[:, i] = eps
        fd = (params.target_to_sensor(q + dq) - params.target_to_sensor(q - dq)) / (2 * eps)
        err = np.max(np.abs(fd - J[..., :, i]))
        print(f"jacobian column {i} max fd error:", err)
    # radial map endpoint
    print("r(sqrt2) =", params.radius(np.sqrt(2.0)))
    dev = make_deviation(rng, max_magnitude=0.02, mode="mixed")
    print(dev)
    print("deviation max:", np.max(np.linalg.norm(dev(q), axis=-1)))
