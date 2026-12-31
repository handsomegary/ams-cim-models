"""Behavioral model of analog compute-in-memory (SRAM-CIM) macros.

One column of N rows computes a binary dot product (1-bit input x 1-bit
weight per cell) in the analog domain, then a per-column ADC digitizes it.
Multi-bit inputs are applied bit-serially and multi-bit weights are split
into bit-plane columns; the digital periphery shift-adds the column codes.

Two analog schemes:
  * charge domain : each cell has a unit cap Cu(1+d), d ~ N(0, sigma_c),
                    frozen per chip. Cells with x*w = 1 charge their cap to
                    VDD, then the whole column (plus bit-line parasitic Cpar)
                    shares charge: V = VDD*sum(a*C)/(sum(C) + Cpar).
                    Noise: kT/C of the shared node.
  * current domain: each active cell sinks I0(1+e), e ~ N(0, sigma_i),
                    frozen per chip. The bit line compresses the sum (IR drop,
                    loss of headroom): y = s/(1 + alpha*s/N). Noise: a sense
                    noise of sigma_n counts.

The ADC spans [0, clip*N] counts with 2^B levels; the digital side assumes
the nominal (mismatch-free, linear) transfer, i.e. no per-column
calibration.

Also: textbook expressions (quantization noise, mismatch error variance,
kT/C), an energy proxy, a synthetic 10-class 8x8 image dataset and a small
MLP (64-32-10) trained in numpy, run through the CIM model.

All defaults are typical estimates for a ~28 nm SRAM-CIM, not measured and
not from a specific paper.
"""
from dataclasses import dataclass, replace
import numpy as np

KB = 1.380649e-23


@dataclass
class CIMParams:
    domain: str = "charge"     # 'charge' or 'current'
    adc_bits: int = 6
    clip: float = 1.0          # ADC full scale as a fraction of N
    sigma_c: float = 0.01      # unit-cap mismatch (1 fF MOM, estimate)
    Cu: float = 1e-15          # unit cap [F] (estimate)
    cpar_ratio: float = 0.5    # bit-line parasitic / (N*Cu) (estimate)
    VDD: float = 0.9
    Temp: float = 300.0
    sigma_i: float = 0.10      # cell-current mismatch (estimate)
    alpha: float = 0.1         # current-domain compression at full scale (estimate)
    sigma_n: float = 0.2       # current-domain sense noise [counts] (estimate)
    noise: bool = True
    cal_nl: bool = False       # digital inverse of the (global) bit-line compression
    # energy proxy (estimates)
    e_walden: float = 3e-15    # ADC energy per conversion step [J]
    e_thermal: float = 0.02e-15  # ADC thermal-limit coefficient x 4^B [J]
    activity: float = 0.25     # fraction of cells switching per evaluation


# ------------------------------------------------------------ column model
def chip_mismatch(shape, p: CIMParams, rng):
    s = p.sigma_c if p.domain == "charge" else p.sigma_i
    return s * rng.standard_normal(shape)


def ktc_sigma_counts(N, p: CIMParams):
    """kT/C noise of the charge-shared bit line in units of one count."""
    Ctot = N * p.Cu * (1 + p.cpar_ratio)
    return np.sqrt(KB * p.Temp * Ctot) / (p.VDD * p.Cu)


def analog_column(xb, wb, delta, p: CIMParams, rng):
    """xb: (S, N) {0,1} inputs; wb: (N, M) {0,1} weights; delta: (N, M) frozen
    mismatch. Returns analog column values in count units (S, M), as the
    digital side would read them with the nominal transfer."""
    N = xb.shape[1]
    if p.domain == "charge":
        num = xb @ (wb * (1 + delta))
        den = (1 + delta).sum(axis=0) + p.cpar_ratio * N
        y = num / den * (N * (1 + p.cpar_ratio))
        if p.noise:
            y = y + ktc_sigma_counts(N, p) * rng.standard_normal(y.shape)
    elif p.domain == "current":
        s = xb @ (wb * (1 + delta))
        y = s / (1 + p.alpha * s / N)
        if p.noise:
            y = y + p.sigma_n * rng.standard_normal(y.shape)
    else:
        raise ValueError(p.domain)
    return y


def adc(y, N, p: CIMParams):
    """B-bit ADC over [0, clip*N] counts; returns the reconstructed count.
    The step is never finer than one count (Delta = max(clip*N/(2^B-1), 1)):
    once the ADC resolves single counts, extra bits buy nothing and the
    digital code equals the integer count when the analog error < 0.5."""
    fs = p.clip * N
    L = 2 ** p.adc_bits - 1
    delta = max(fs / L, 1.0)
    return np.clip(np.round(y / delta), 0, L) * delta


def column_mac(xb, wb, delta, p: CIMParams, rng):
    N = xb.shape[1]
    y = adc(analog_column(xb, wb, delta, p, rng), N, p)
    if p.domain == "current" and p.cal_nl:
        y = y / np.maximum(1 - p.alpha * y / N, 1e-3)
    return y


def mac_snr(N=64, p=CIMParams(), S=4000, M=64, px=0.5, pw=0.5, seed=0, chips=1, pre_adc=False):
    """Signal-to-quantization-and-noise ratio [dB] of one binary column MAC:
    var(ideal) / mean((estimate - ideal)^2), random Bernoulli inputs/weights.
    pre_adc=True measures the analog value before the ADC. Returns inf when
    every sample was read exactly (ADC resolves counts, analog error < 0.5)."""
    rng = np.random.default_rng(seed)
    errs, sig = [], []
    for _ in range(chips):
        xb = (rng.random((S, N)) < px).astype(float)
        wb = (rng.random((N, M)) < pw).astype(float)
        d = chip_mismatch((N, M), p, rng)
        ideal = xb @ wb
        est = analog_column(xb, wb, d, p, rng) if pre_adc else column_mac(xb, wb, d, p, rng)
        errs.append(((est - ideal) ** 2).mean())
        sig.append(ideal.var())
    e = np.mean(errs)
    return float("inf") if e == 0 else 10 * np.log10(np.mean(sig) / e)


# ------------------------------------------------------------ textbook terms
def quantization_snr_theory(N, bits, clip=1.0, px=0.5, pw=0.5):
    """Uniform quantization noise Delta^2/12 against the binomial MAC
    variance N*q*(1-q), q = px*pw (valid when Delta >> 1 count and no
    clipping of the distribution; at Delta = 1 the true error of integer
    counts is zero, so this is only an upper bound there)."""
    q = px * pw
    delta = np.maximum(clip * N / (2 ** np.asarray(bits, float) - 1), 1.0)
    return 10 * np.log10(N * q * (1 - q) / (delta ** 2 / 12))


def mismatch_error_var_charge(N, sigma, px=0.5, pw=0.5):
    """Charge sharing V = sum(a(1+d))/sum(1+d) (Cpar=0): to first order the
    error is sum(a_i (d_i - dbar)); with k = sum(a) ~ Binomial(N, q):
        E[err^2] = sigma^2 * E[k - k^2/N] = sigma^2 * (N q - (N q (1-q) + (N q)^2)/N)."""
    q = px * pw
    Ek = N * q
    Ek2 = N * q * (1 - q) + Ek ** 2
    return sigma ** 2 * (Ek - Ek2 / N)


def mismatch_error_var_current(N, sigma, px=0.5, pw=0.5):
    """Current summing: err = sum(a_i e_i) -> E[err^2] = sigma^2 * N q."""
    return sigma ** 2 * N * px * pw


# ------------------------------------------------------------ energy proxy
def energy_per_conversion(N, p: CIMParams):
    """Array (bit-line) energy + ADC energy for one column evaluation [J]."""
    if p.domain == "charge":
        e_arr = (p.activity * N * p.Cu + p.cpar_ratio * N * p.Cu) * p.VDD ** 2
    else:
        e_arr = (p.activity * N * p.Cu + p.cpar_ratio * N * p.Cu) * p.VDD ** 2 * 2
    e_adc = p.e_walden * 2 ** p.adc_bits + p.e_thermal * 4 ** p.adc_bits
    return e_arr, e_adc


def energy_per_mac(N, p: CIMParams, in_bits=4, w_bits=4):
    """Energy per multi-bit MAC (in_bits x w_bits): conversions per output =
    in_bits * (w_bits-1 magnitude planes) * 2 polarities, shared by N MACs."""
    e_arr, e_adc = energy_per_conversion(N, p)
    n_conv = in_bits * (w_bits - 1) * 2
    return (e_arr + e_adc) * n_conv / N, e_arr * n_conv / N, e_adc * n_conv / N


# ------------------------------------------------------------ dataset + MLP
def make_dataset(n_train=8000, n_test=2000, n_classes=10, noise=0.2, seed=0):
    """Synthetic 8x8 'glyph' images: each class is a prototype made of random
    Gaussian blobs and a random line; samples are shifted by up to 1 pixel,
    scaled in intensity and corrupted by Gaussian noise; pixels in [0, 1]."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:8, 0:8]
    protos = []
    for _ in range(n_classes):
        img = np.zeros((8, 8))
        for _ in range(3):
            cy, cx = rng.uniform(1, 7, 2)
            s = rng.uniform(0.8, 1.6)
            img += np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s * s))
        if rng.random() < 0.7:
            r = rng.integers(0, 8)
            if rng.random() < 0.5:
                img[r, :] += 0.6
            else:
                img[:, r] += 0.6
        protos.append(img / img.max())
    protos = np.array(protos)

    def sample(n):
        y = rng.integers(0, n_classes, n)
        X = protos[y].copy()
        for i in range(n):
            X[i] = np.roll(X[i], (rng.integers(-1, 2), rng.integers(-1, 2)), axis=(0, 1))
        X *= rng.uniform(0.7, 1.2, (n, 1, 1))
        X += noise * rng.standard_normal(X.shape)
        return np.clip(X, 0, 1).reshape(n, 64), y
    Xtr, ytr = sample(n_train)
    Xte, yte = sample(n_test)
    return Xtr, ytr, Xte, yte


def train_mlp(X, y, hidden=32, n_classes=10, epochs=30, lr=0.05, seed=0, batch=64):
    """Plain numpy MLP (ReLU, softmax cross-entropy, SGD with momentum)."""
    rng = np.random.default_rng(seed)
    W1 = rng.standard_normal((X.shape[1], hidden)) * np.sqrt(2 / X.shape[1])
    b1 = np.zeros(hidden)
    W2 = rng.standard_normal((hidden, n_classes)) * np.sqrt(2 / hidden)
    b2 = np.zeros(n_classes)
    params = [W1, b1, W2, b2]
    vel = [np.zeros_like(q) for q in params]
    Y = np.eye(n_classes)[y]
    for ep in range(epochs):
        idx = rng.permutation(len(X))
        for i in range(0, len(X), batch):
            j = idx[i:i + batch]
            h = np.maximum(X[j] @ W1 + b1, 0)
            z = h @ W2 + b2
            z -= z.max(axis=1, keepdims=True)
            pr = np.exp(z)
            pr /= pr.sum(axis=1, keepdims=True)
            dz = (pr - Y[j]) / len(j)
            gW2 = h.T @ dz
            gb2 = dz.sum(0)
            dh = dz @ W2.T * (h > 0)
            gW1 = X[j].T @ dh
            gb1 = dh.sum(0)
            for q, v, g in zip(params, vel, (gW1, gb1, gW2, gb2)):
                v *= 0.9
                v -= lr * g
                q += v
    return dict(W1=W1, b1=b1, W2=W2, b2=b2)


def mlp_float_acc(m, X, y):
    h = np.maximum(X @ m["W1"] + m["b1"], 0)
    return float(((h @ m["W2"] + m["b2"]).argmax(1) == y).mean())


@dataclass
class QuantNet:
    W1q: np.ndarray
    W2q: np.ndarray
    s_w1: float
    s_w2: float
    s_h: float
    b1: np.ndarray
    b2: np.ndarray
    in_bits: int = 4
    w_bits: int = 4


def quantize_mlp(m, Xtr, in_bits=4, w_bits=4, w_pct=99.0):
    """Post-training quantization: symmetric per-layer weights (w_bits incl.
    sign, scale from the w_pct percentile of |W|, larger weights clipped),
    unsigned in_bits activations; hidden scale from the 99.5th percentile
    of the training ReLU outputs."""
    wmax = 2 ** (w_bits - 1) - 1
    s1 = np.percentile(np.abs(m["W1"]), w_pct) / wmax
    s2 = np.percentile(np.abs(m["W2"]), w_pct) / wmax
    W1q = np.clip(np.round(m["W1"] / s1), -wmax, wmax)
    W2q = np.clip(np.round(m["W2"] / s2), -wmax, wmax)
    amax = 2 ** in_bits - 1
    h = np.maximum(Xtr @ m["W1"] + m["b1"], 0)
    sh = np.percentile(h, 99.5) / amax
    return QuantNet(W1q, W2q, s1, s2, sh, m["b1"], m["b2"], in_bits, w_bits)


def _bitplanes(Wq, w_bits):
    """Signed integer weights -> binary columns (N, M*2*(w_bits-1)) and the
    digital weight of each column (+-2^b)."""
    nb = w_bits - 1
    pos, neg = np.maximum(Wq, 0).astype(int), np.maximum(-Wq, 0).astype(int)
    cols, cw = [], []
    for sgn, mag in ((1, pos), (-1, neg)):
        for b in range(nb):
            cols.append((mag >> b) & 1)
            cw.append(np.full(Wq.shape[1], sgn * 2.0 ** b))
    # column order: [plane0 all M, plane1 all M, ...]
    return np.concatenate(cols, axis=1).astype(float), np.concatenate(cw)


def cim_matmul(Aq, Wq, p: CIMParams, rng, delta=None, w_bits=4, in_bits=4, ideal=False):
    """Integer matmul Aq @ Wq (Aq unsigned in_bits, Wq signed w_bits) through
    the CIM column model with bit-serial inputs and bit-plane weights."""
    N, M = Wq.shape
    Wb, cw = _bitplanes(Wq, w_bits)
    if delta is None:
        delta = np.zeros_like(Wb)
    out = np.zeros((Aq.shape[0], M))
    Ai = Aq.astype(int)
    P = Wb.shape[1] // M
    for bx in range(in_bits):
        xb = ((Ai >> bx) & 1).astype(float)
        if ideal:
            cnt = xb @ Wb
        else:
            cnt = column_mac(xb, Wb, delta, p, rng)
        out += 2.0 ** bx * (cnt * cw).reshape(len(Aq), P, M).sum(axis=1)
    return out


def cim_infer(qn: QuantNet, X, p: CIMParams, seed=0, chip_seed=0, ideal=False):
    """Run the quantized MLP with both layers on the CIM model. Returns
    predicted labels. chip_seed fixes the frozen mismatch (one chip)."""
    rng = np.random.default_rng(seed)
    crng = np.random.default_rng(1000 + chip_seed)
    amax = 2 ** qn.in_bits - 1
    Xq = np.clip(np.round(X * amax), 0, amax)
    n1 = qn.W1q.shape[1] * 2 * (qn.w_bits - 1)
    n2 = qn.W2q.shape[1] * 2 * (qn.w_bits - 1)
    d1 = chip_mismatch((qn.W1q.shape[0], n1), p, crng)
    d2 = chip_mismatch((qn.W2q.shape[0], n2), p, crng)
    y1 = cim_matmul(Xq, qn.W1q, p, rng, d1, qn.w_bits, qn.in_bits, ideal)
    h = np.maximum(y1 * (qn.s_w1 / amax) + qn.b1, 0)
    hq = np.clip(np.round(h / qn.s_h), 0, amax)
    y2 = cim_matmul(hq, qn.W2q, p, rng, d2, qn.w_bits, qn.in_bits, ideal)
    z = y2 * (qn.s_w2 * qn.s_h) + qn.b2
    return z.argmax(1)


def cim_accuracy(qn, X, y, p, chips=3, seed=0):
    accs = [float((cim_infer(qn, X, p, seed=seed + c, chip_seed=c) == y).mean()) for c in range(chips)]
    return float(np.mean(accs)), float(np.min(accs)), float(np.max(accs))
