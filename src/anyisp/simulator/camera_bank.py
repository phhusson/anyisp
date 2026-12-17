"""Curated bank of real mobile/DSLR white-balanced Camera-RGB -> Linear sRGB matrices & illuminants."""

from __future__ import annotations

import numpy as np

# Diverse row-normalized white-balanced Camera-RGB -> Linear sRGB 3x3 matrices
# spanning mobile CMOS (Sony IMX, Samsung ISOCELL, OmniVision, Pixel, Moto, Galaxy) & DSLRs.
CAMERA_CCM_BANK: list[np.ndarray] = [
    # 0. Canonical average mobile CMOS
    np.array([[1.62, -0.52, -0.10], [-0.22, 1.44, -0.22], [0.04, -0.42, 1.38]], dtype=np.float32),
    # 1. Sony IMX-style vivid mobile sensor (e.g. Pixel / Xperia)
    np.array([[1.85, -0.72, -0.13], [-0.25, 1.50, -0.25], [0.02, -0.50, 1.48]], dtype=np.float32),
    # 2. Samsung ISOCELL-style daylight
    np.array([[1.76, -0.64, -0.12], [-0.18, 1.38, -0.20], [0.05, -0.46, 1.41]], dtype=np.float32),
    # 3. Samsung ISOCELL-style warm tungsten shift
    np.array([[1.48, -0.38, -0.10], [-0.30, 1.56, -0.26], [0.08, -0.55, 1.47]], dtype=np.float32),
    # 4. OmniVision / budget mobile sensor (stronger cross-talk -> higher off-diagonals)
    np.array([[1.96, -0.82, -0.14], [-0.32, 1.62, -0.30], [0.06, -0.60, 1.54]], dtype=np.float32),
    # 5. Motorola Razr / IMX519-like (derived from captured Android DNG ColorTransform)
    np.array([[1.64, -0.50, -0.14], [-0.21, 1.42, -0.21], [0.03, -0.39, 1.36]], dtype=np.float32),
    # 6. Mild/low-crosstalk DSLR-like (Canon/Nikon)
    np.array([[1.50, -0.40, -0.10], [-0.15, 1.30, -0.15], [0.02, -0.32, 1.30]], dtype=np.float32),
    # 7. High-saturation modern DSLR/Sony A7-like
    np.array([[1.72, -0.60, -0.12], [-0.20, 1.45, -0.25], [0.01, -0.44, 1.43]], dtype=np.float32),
]


def _normalize_rows(m: np.ndarray) -> np.ndarray:
    s = m.sum(axis=1, keepdims=True)
    return (m / np.where(np.abs(s) < 1e-6, 1.0, s)).astype(np.float32)


def sample_random_ccm(rng: np.random.Generator, perturb_std: float = 0.06) -> np.ndarray:
    """Sample a physically plausible, invertible Camera-RGB -> Linear sRGB 3x3 matrix."""
    n = len(CAMERA_CCM_BANK)
    for _ in range(16):
        # Random convex combination of 2-3 real camera profiles
        k = int(rng.integers(2, 4))
        idxs = rng.choice(n, size=k, replace=False)
        weights = rng.dirichlet(np.ones(k))
        mat = sum(float(w) * CAMERA_CCM_BANK[int(i)] for w, i in zip(weights, idxs))
        # Mild perturbation to create unseen virtual sensors
        if perturb_std > 0.0:
            mat = mat + rng.normal(0.0, perturb_std, size=(3, 3)).astype(np.float32)
        mat = _normalize_rows(mat)
        # Ensure diagonal dominance & good conditioning so inverse sRGB->Cam is clean
        if np.all(np.diag(mat) > 1.15) and np.all(np.diag(mat) < 2.4):
            cond = float(np.linalg.cond(mat.astype(np.float64)))
            if cond < 8.0:
                return mat
    return CAMERA_CCM_BANK[0].copy()


def sample_random_illuminant_wb(
    rng: np.random.Generator,
) -> tuple[tuple[float, float, float], float, float]:
    """Sample realistic camera WB gains (g_R, 1.0, g_B) along Planckian + off-Planckian locus.

    Returns:
        (wb_gains, cct_k, duv) where wb_gains = (g_R, 1.0, g_B) scales raw sensor R/G/B to neutral.
        Typical mobile sensors have green highest (~1.0), so g_R in [1.15, 2.7] and g_B in [1.15, 3.6].
    """
    # Sample uniformly in mireds (perceptually uniform across 2300K tungsten .. 9500K shade)
    mired = float(rng.uniform(1e6 / 9500.0, 1e6 / 2300.0))
    cct_k = 1e6 / mired

    # Normalized warmness t in [0 (9500K cool) .. 1 (2300K warm)]
    t = (mired - 1e6 / 9500.0) / (1e6 / 2300.0 - 1e6 / 9500.0)

    # Under warm light: red is strong (smaller g_R ~1.2-1.5), blue is weak (larger g_B ~2.5-3.6)
    # Under cool daylight/shade: red is weaker (larger g_R ~1.9-2.5), blue is stronger (smaller g_B ~1.2-1.7)
    base_gr = float(np.interp(t, [0.0, 0.5, 1.0], [2.35, 1.75, 1.25]))
    base_gb = float(np.interp(t, [0.0, 0.5, 1.0], [1.28, 1.75, 3.25]))

    # Sensor-specific CFA filter sensitivity variation (e.g. different R/G/B quantum efficiencies)
    sensor_r_scale = float(np.exp(rng.normal(0.0, 0.14)))
    sensor_b_scale = float(np.exp(rng.normal(0.0, 0.14)))

    # Off-Planckian green/magenta Duv tint (simulates fluorescent / cheap spiky indoor LEDs)
    duv = float(rng.normal(0.001, 0.005))
    duv = float(np.clip(duv, -0.015, 0.020))
    # Positive Duv (greenish light) means green is stronger -> both g_R and g_B scale slightly up
    tint_scale = float(np.exp(duv * 14.0))

    g_r = float(np.clip(base_gr * sensor_r_scale * tint_scale, 1.05, 3.4))
    g_b = float(np.clip(base_gb * sensor_b_scale * tint_scale, 1.05, 4.2))
    return (g_r, 1.0, g_b), cct_k, duv
