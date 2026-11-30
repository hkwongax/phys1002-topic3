"""Shared Gaussian templates and semi-NNLS model for fits and simulations."""

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import linalg, optimize

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SMOOTH_MIRI_FULL_WIDTH_UM = 0.20
MIRI_FINE = np.linspace(6.0, 12.0, 601)
FULL_FINE = np.linspace(0.8, 12.0, 1121)
GL_NODES, GL_WEIGHTS = np.polynomial.legendre.leggauss(16)


def load_bands_csv(path=DATA_DIR / "band_parameters.csv", *, basis="monomer"):
    """Read the one versioned band table, including the historical sensitivity bases."""
    if basis not in {"monomer", "rev9", "bend_only"}:
        raise ValueError(f"Unrecognized center basis: {basis}")
    result = {}
    with Path(path).open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            species = row["species"]
            historical = row["rev9_center_um"]
            selected_bend = species == "DMDS" and row["monomer_wavenumber_cm1"] == "1293"
            wavenumber = row["monomer_wavenumber_cm1"]
            center = 10000 / float(wavenumber) if wavenumber else float(row["center_um"])
            if historical and (basis == "rev9" or (basis == "bend_only" and not selected_bend)):
                center = float(historical)
            result.setdefault(species, []).append((center, float(row["sigma_um"]), float(row["relative_weight"])))
    return result


BANDS = load_bands_csv()


def gaussian_sum(wavelength, bands):
    return sum(weight * np.exp(-0.5 * ((wavelength - center) / sigma) ** 2)
               for center, sigma, weight in bands)


def continuous_peak(bands, search_grid):
    # Refine every sampled local maximum and check both edges. The 0.01 µm
    # search spacing resolves the input widths (at least 0.06 µm).
    values = gaussian_sum(search_grid, bands)
    peaks = np.flatnonzero((values[1:-1] >= values[:-2]) & (values[1:-1] >= values[2:])) + 1
    maxima = [values[0], values[-1]]
    for idx in peaks[values[peaks] > 0]:
        fit = optimize.minimize_scalar(lambda x: -gaussian_sum(x, bands), method="bounded",
                                       bounds=(search_grid[idx - 1], search_grid[idx + 1]),
                                       options={"xatol": 1e-12})
        maxima.append(-fit.fun)
    return max(maxima)


@lru_cache(maxsize=None)
def normalization(bands):
    peak_miri = continuous_peak(bands, MIRI_FINE)
    return peak_miri if peak_miri > 0.05 else continuous_peak(bands, FULL_FINE)


def eval_species(lam, sp, bands=None, half_widths=None):
    """Sample at centers, or average over wavelength edges with 16-point quadrature."""
    lam = np.asarray(lam, dtype=float)
    band = tuple((BANDS if bands is None else bands)[sp])
    peak = normalization(band)
    if half_widths is None:
        return gaussian_sum(lam, band) / peak
    hw = np.broadcast_to(half_widths, lam.shape)
    if np.any(hw <= 0):
        raise ValueError("Bin half-widths must be positive")
    nodes = lam[:, None] + hw[:, None] * GL_NODES
    return gaussian_sum(nodes, band) @ GL_WEIGHTS / (2 * peak)


def build_grid(coverage, dlam_miri=SMOOTH_MIRI_FULL_WIDTH_UM, phase=0.0, n_tr=1.0, floor_ppm=0.0):
    lam_miri = np.arange(6.0 + (0.5 + phase) * dlam_miri, 12.0, dlam_miri)
    lam_miri = lam_miri[(lam_miri >= 6.0) & (lam_miri <= 12.0)]
    x_m = (lam_miri - 6.0) / 6.0
    sig_m1 = 75.0 * np.exp(1.35 * (x_m ** 1.35)) * np.sqrt(SMOOTH_MIRI_FULL_WIDTH_UM / dlam_miri)
    sig_m = np.sqrt((sig_m1 ** 2) / n_tr + floor_ppm ** 2)
    if coverage == "MIRI":
        return lam_miri, sig_m, [len(lam_miri)]
    lam_nir = np.arange(0.85, 5.151, 0.10)  # 44 bins
    sig_nir = 26.0 + 18.0 * (((lam_nir - 2.6) / 2.6) ** 2)
    lam = np.concatenate([lam_nir, lam_miri])
    sig = np.concatenate([sig_nir, sig_m])
    return lam, sig, [len(lam_nir), len(lam_miri)]

def build_whitening(sig, block_sizes, gamma):
    N = len(sig)
    W = np.zeros((N, N), dtype=float)
    L_cov = np.zeros((N, N), dtype=float)
    idx = 0
    for M in block_sizes:
        s = sig[idx:idx+M]
        # Exact AR(1) covariance Sigma = diag(s) R diag(s)
        ii, jj = np.meshgrid(np.arange(M), np.arange(M), indexing="ij")
        R = (gamma ** np.abs(ii - jj)) if gamma > 0 else np.eye(M)
        Sig = np.outer(s, s) * R
        L_cov[idx:idx+M, idx:idx+M] = linalg.cholesky(Sig, lower=True)
        # Exact analytical Cholesky whitening W
        W_blk = np.zeros((M, M), dtype=float)
        W_blk[0, 0] = 1.0 / s[0]
        if M > 1:
            denom = np.sqrt(1.0 - gamma ** 2)
            for j in range(1, M):
                W_blk[j, j] = 1.0 / (s[j] * denom)
                W_blk[j, j-1] = -gamma / (s[j-1] * denom)
        W[idx:idx+M, idx:idx+M] = W_blk
        idx += M
    return W, L_cov

def build_templates(lam, block_sizes, coverage, bands=None, half_widths=None):
    bands = BANDS if bands is None else bands
    T = {sp: eval_species(lam, sp, bands, half_widths) for sp in bands}
    T["const"] = np.ones_like(lam)
    lnl = np.log(lam / 8.0)
    T["haze"] = -lnl / np.std(lnl)
    if coverage == "JOINT":
        off = np.zeros_like(lam)
        off[:block_sizes[0]] = 1.0
        T["offset"] = off
    return T

# ---------------------------------------------------------------------------
# 2. Exact Vectorized Semi-NNLS Solver (global convex optimum for p <= 7)
# ---------------------------------------------------------------------------
class SemiNNLSModel:
    def __init__(self, W, T, free_cols, pos_cols):
        self.X_free = np.column_stack([W @ T[c] for c in free_cols]) if free_cols else np.zeros((W.shape[0], 0))
        self.Q, _ = linalg.qr(self.X_free, mode="economic")
        self.p = len(pos_cols)
        if self.p > 0:
            Xp = np.column_stack([W @ T[c] for c in pos_cols])
            self.Xp_perp = Xp - self.Q @ (self.Q.T @ Xp)
            self.G = self.Xp_perp.T @ self.Xp_perp
            # Precompute inverses for all 2^p - 1 non-empty subsets
            self.subsets = []
            for mask in range(1, 1 << self.p):
                idx = [j for j in range(self.p) if (mask >> j) & 1]
                Gs = self.G[np.ix_(idx, idx)]
                try:
                    Gs_inv = linalg.inv(Gs)
                    self.subsets.append((idx, Gs_inv))
                except linalg.LinAlgError:
                    pass
        else:
            self.Xp_perp = np.zeros((W.shape[0], 0))
            self.subsets = []

    def rss_batch(self, Y):
        """Y has shape (N_bins, N_trials), already whitened (W @ d). Returns RSS of shape (N_trials,)."""
        Y_perp = Y - self.Q @ (self.Q.T @ Y)
        y_norm2 = np.sum(Y_perp ** 2, axis=0)
        if self.p == 0:
            return y_norm2
        B = self.Xp_perp.T @ Y_perp  # (p, N_trials)
        best_red = np.zeros(Y.shape[1], dtype=float)
        for idx, Gs_inv in self.subsets:
            Bs = B[idx, :]  # (k, N_trials)
            As = Gs_inv @ Bs
            feas = np.all(As >= -1e-12, axis=0)
            if np.any(feas):
                red = np.sum(Bs * As, axis=0)
                best_red = np.where(feas & (red > best_red), red, best_red)
        return np.maximum(0.0, y_norm2 - best_red)

    def solve_single(self, y):
        y_perp = y - self.Q @ (self.Q.T @ y)
        if self.p == 0:
            return np.array([]), float(np.sum(y_perp ** 2))
        a, rnorm = optimize.nnls(self.Xp_perp, y_perp)
        return a, float(rnorm ** 2)

