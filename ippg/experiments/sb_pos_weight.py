"""Sub-band POS with pulse-colour (Pbv) bin weights — stage 1: measure Pbv, synthetic test, clean-only gate.

    py ippg/experiments/sb_pos_weight.py --synthetic < /dev/null
    py ippg/experiments/sb_pos_weight.py < /dev/null
Plan: research/SB_WEIGHT_PLAN.md (v2, project library) · criteria: docs/plans/sb_weight_criteria.md
SB core ported from research/sb_pos_weight_ref.py (rfft/irfft, eps everywhere, full complex norm in cos θ).
Outputs: outputs/sb_pos_weight/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ippg_v2_refactored as core  # noqa: E402
import live_monitor as live  # noqa: E402
import web_reference as web  # noqa: E402
from skin_select.reference import load_reference, window_reference_hz  # noqa: E402
from fft_s14 import read_bpm  # noqa: E402
from webcam_sim_extract import FORBIDDEN, OUT as FRAMES_OUT, SUBJECTS  # noqa: E402

WINDOW_S = 8.0
FPS = web.WEB_FPS
EPS = 1e-9
LOW, HIGH = 0.6, 3.0
E1 = np.array([1, -1, 0]) / np.sqrt(2)
E2 = np.array([1, 1, -2]) / np.sqrt(6)
SIGMA_FLOOR = np.deg2rad(10.0)
COH_MIN = 0.7
DRIFT_CONDITIONS = ("jpeg50", "jpeg20", "mp4v", "dark", "combo", "h264_crf18", "h264_crf23", "h264_crf28")
GATE = 97.4 - 1.0
OUT = web.OUTPUT.parent / "sb_pos_weight"


def _plane(x):
    """Remove the (1,1,1) brightness component (rows = R, G, B); works for complex arrays."""

    return x - x.mean(axis=0, keepdims=True)


def colour_vectors(R, G, B):
    """u: colour change in phase with G (real), vp/up: with brightness removed, nv: full complex norm of vp."""

    v = np.vstack([R, G, B])
    gmag = np.abs(G)
    rot = np.where(gmag > EPS, np.conj(G) / (gmag + EPS), 0)
    u = np.real(v * rot)
    vp, up = _plane(v), _plane(u)
    nv = np.sqrt((np.abs(vp) ** 2).sum(axis=0))
    ok = (gmag > EPS) & (nv > EPS)
    return u, up, nv, ok


def sb_pulse(rgb, fs=FPS, weight="none", pbv=None, mu=None, sigma=None):
    """rgb: (N, 3). Returns a zero-mean, unit-std pulse of length N."""

    c = (rgb / rgb.mean(axis=0) - 1).T
    n = c.shape[1]
    F = np.fft.rfft(c, axis=1)
    f = np.fft.rfftfreq(n, 1 / fs)
    band = (f >= LOW) & (f <= HIGH)
    R, G, B = F[0, band], F[1, band], F[2, band]
    S1, S2 = G - B, G + B - 2 * R
    Z = S1 + np.abs(S1) / (np.abs(S2) + EPS) * S2
    energy = np.sqrt(np.abs(R) ** 2 + np.abs(G) ** 2 + np.abs(B) ** 2) + EPS
    if weight == "none":
        w = np.ones(Z.shape)
    elif weight == "paper_fixed":
        w = np.abs(Z) / energy
    else:
        _, up, nv, ok = colour_vectors(R, G, B)
        if weight in ("w1", "w2"):
            pp = _plane(pbv[:, None])[:, 0]
            cos = (up.T @ pp) / ((nv + EPS) * np.linalg.norm(pp))
            w = np.where(ok, np.clip(cos, 0, None) ** 2, 0)
            if weight == "w2":
                w = w * np.abs(Z) / energy
        elif weight == "w3":
            phi = np.arctan2(up.T @ E2, up.T @ E1)
            d = np.angle(np.exp(1j * (phi - mu)))
            coh = np.sqrt((up ** 2).sum(axis=0)) / (nv + EPS)
            w = np.where(ok, np.exp(-d ** 2 / (2 * sigma ** 2)) * coh ** 2, 0)
        else:
            raise ValueError(weight)
    Zf = np.zeros(F.shape[1], dtype=complex)
    Zf[band] = w * Z
    p = np.fft.irfft(Zf, n=n)
    return (p - p.mean()) / (p.std() + EPS)


def bpm_of(pulse, grid, config):
    filtered = core.process_pulse(pulse, FPS, "pos", config).filtered
    return read_bpm(grid, filtered, FPS, LOW, HIGH)


def pulse_bin_vector(rgb, hz):
    """Colour vector of the window at the bin nearest the true HR."""

    c = (rgb / rgb.mean(axis=0) - 1).T
    F = np.fft.rfft(c, axis=1)
    f = np.fft.rfftfreq(c.shape[1], 1 / FPS)
    k = int(np.argmin(np.abs(f - hz)))
    R, G, B = F[0, k:k + 1], F[1, k:k + 1], F[2, k:k + 1]
    u, up, nv, ok = colour_vectors(R, G, B)
    if not ok[0]:
        return None
    u = u[:, 0] / (np.linalg.norm(u[:, 0]) + EPS)
    upn = up[:, 0]
    phi = float(np.arctan2(upn @ E2, upn @ E1))
    coh = float(np.linalg.norm(upn) / (nv[0] + EPS))
    return u, phi, coh, float(np.abs(G[0]))


def ppg_snr(ref, start, end, hz):
    sel = (ref.time >= start) & (ref.time <= end)
    seg = ref.filtered[sel]
    seg = (seg - seg.mean()) * np.hanning(seg.size)
    n = 1 << 14
    spec = np.abs(np.fft.rfft(seg, n)) ** 2
    f = np.fft.rfftfreq(n, 1 / ref.fs)
    snr, _ = live.self_snr_db(f, spec, LOW, HIGH, peak_hz=hz)
    return snr


def windows(n, cond, config, ref):
    """(time, grid, rgb, ppg_hz, ppg_snr, live_bpm) for every scored reading, as LiveEstimator sees it."""

    d = np.load(FRAMES_OUT / "frames" / f"s{n}_{cond}.npz")
    est = live.LiveEstimator(config, window_s=WINDOW_S, fixed_fps=FPS, hide_poor=False)
    out = []
    for t, v, s in zip(d["time_s"], d["rgb"], d["status"]):
        r = est.push(float(t), None if np.any(np.isnan(v)) else v, str(s))
        if r is None or r.status != "estimated":
            continue
        hz = window_reference_hz(ref, r.time_s - WINDOW_S, r.time_s)
        if hz is None:
            continue
        st = est.last_stages
        out.append((r.time_s, st["time_seconds"], st["rgb"], hz,
                    ppg_snr(ref, r.time_s - WINDOW_S, r.time_s, hz), r.bpm))
    return out


def circ_mean(a, w=None):
    return float(np.angle(np.average(np.exp(1j * np.asarray(a)), weights=w)))


def circ_std(a):
    r = np.abs(np.mean(np.exp(1j * np.asarray(a))))
    return float(np.sqrt(-2 * np.log(max(r, 1e-12))))


# ---------------------------------------------------------------- synthetic
def synthetic() -> bool:
    """Pulse along Pbv + specular 0.7 Hz + red 2.5 Hz + 2 Hz noise with R, B opposite and G 90° off (plan §6)."""

    config = core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise="none")
    t = np.arange(int(WINDOW_S * FPS)) / FPS
    pbv = np.array([0.27, 0.80, 0.54])
    pulse = np.outer(np.sin(2 * np.pi * 1.25 * t), pbv) * 1.0
    spec = np.outer(np.sin(2 * np.pi * 0.7 * t), np.array([1.0, 1.0, 1.0]) + 0.3 * np.array([1, 0, -1]))
    red = np.outer(np.sin(2 * np.pi * 2.5 * t + 1), np.array([1.0, -0.2, -0.2]))
    two = np.stack([np.sin(2 * np.pi * 2 * t), np.cos(2 * np.pi * 2 * t), -np.sin(2 * np.pi * 2 * t)], axis=1)
    rgb = np.array([180.0, 140.0, 120.0]) * (1 + 1e-3 * (pulse + 1.5 * spec + 1.5 * red + 2.0 * two))
    mu = float(np.arctan2(_plane(pbv[:, None])[:, 0] @ E2, _plane(pbv[:, None])[:, 0] @ E1))
    arms = {"POS": core.calculate_pos(rgb, FPS, 1.6, 1e-8), "SB0": sb_pulse(rgb),
            "SBp2": sb_pulse(rgb, weight="paper_fixed"), "W1": sb_pulse(rgb, weight="w1", pbv=pbv),
            "W2": sb_pulse(rgb, weight="w2", pbv=pbv), "W3": sb_pulse(rgb, weight="w3", mu=mu, sigma=np.deg2rad(15))}
    res = {a: bpm_of(p, t, config) for a, p in arms.items()}
    print(" ".join(f"{a} {v:.1f}" for a, v in res.items()))
    ok = all(abs(res[a] - 75) <= 1 for a in ("W1", "W3"))  # W2 keeps the |Z|/energy factor; reported, not required
    print("synthetic check (W1, W3 read 75):", "PASS" if ok else "FAIL", "| W2 read", f"{res['W2']:.1f}")
    return ok


# ---------------------------------------------------------------- stage 1
def main() -> None:
    assert not FORBIDDEN & set(SUBJECTS)
    OUT.mkdir(parents=True, exist_ok=True)
    config = core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise="none")
    refs = {n: load_reference(web.subject_folder(n) / "ground_truth.txt") for n in SUBJECTS}
    clean = {n: windows(n, "clean", config, refs[n]) for n in SUBJECTS}
    print("clean windows loaded", flush=True)

    # --- Pbv per window (clean)
    meas = {n: [] for n in SUBJECTS}
    dropped = {n: [0, 0] for n in SUBJECTS}     # coh, ppg snr
    for n in SUBJECTS:
        for (_, _, rgb, hz, psnr, _) in clean[n]:
            m = pulse_bin_vector(rgb, hz)
            if m is None:
                continue
            if psnr is None or psnr < 0:
                dropped[n][1] += 1
                continue
            if m[2] < COH_MIN:
                dropped[n][0] += 1
                continue
            meas[n].append(m)

    def model(exclude):
        rows = [m for k in SUBJECTS if k != exclude for m in meas[k]]
        us = np.array([m[0] for m in rows])
        gs = np.array([m[3] for m in rows])
        pbv = (us * gs[:, None]).sum(axis=0)
        pbv /= np.linalg.norm(pbv)
        phis = [m[1] for m in rows]
        return pbv, circ_mean(phis), max(circ_std(phis), SIGMA_FLOOR)

    lines = ["## Pbv per subject (clean, kept windows)", "",
             "| subject | kept | dropped coh<0.7 | dropped PPG SNR<0 | pbv R, G, B (own) | φ (deg) | coh mean |",
             "|---|---|---|---|---|---|---|"]
    own_phi = {}
    for n in SUBJECTS:
        if not meas[n]:
            lines.append(f"| S{n} | 0 | {dropped[n][0]} | {dropped[n][1]} | – | – | – |")
            continue
        us = np.array([m[0] for m in meas[n]])
        gs = np.array([m[3] for m in meas[n]])
        p = (us * gs[:, None]).sum(axis=0)
        p /= np.linalg.norm(p)
        own_phi[n] = circ_mean([m[1] for m in meas[n]])
        lines.append(f"| S{n} | {len(meas[n])} | {dropped[n][0]} | {dropped[n][1]} | "
                     f"{p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f} | {np.degrees(own_phi[n]):.1f} | "
                     f"{np.mean([m[2] for m in meas[n]]):.2f} |")
    allm = [m for n in SUBJECTS for m in meas[n]]
    pbv_all = (np.array([m[0] for m in allm]) * np.array([m[3] for m in allm])[:, None]).sum(axis=0)
    pbv_all /= np.linalg.norm(pbv_all)
    mu_all = circ_mean([m[1] for m in allm])
    lines += ["", f"All 11: pbv = {pbv_all[0]:.3f}, {pbv_all[1]:.3f}, {pbv_all[2]:.3f} · μ = {np.degrees(mu_all):.1f}° · "
              f"σ between subjects (of per-subject φ) = {np.degrees(circ_std(list(own_phi.values()))):.1f}° · "
              f"σ over all windows = {np.degrees(circ_std([m[1] for m in allm])):.1f}°"]

    # --- φ drift and coh on degraded conditions (report only)
    lines += ["", "## Pulse-bin colour on degraded copies (report only, all windows at the true-HR bin)", "",
              "| condition | mean abs φ drift vs clean μ (deg) | coh mean | coh < 0.7 share |", "|---|---|---|---|"]
    cphis = [pulse_bin_vector(w[2], w[3]) for n in SUBJECTS for w in clean[n]]
    cphis = [m for m in cphis if m is not None]
    lines.append(f"| clean | {np.degrees(np.mean(np.abs(np.angle(np.exp(1j * (np.array([m[1] for m in cphis]) - mu_all)))))):.1f}"
                 f" | {np.mean([m[2] for m in cphis]):.2f} | {100 * np.mean([m[2] < COH_MIN for m in cphis]):.0f}% |")
    drift = {}
    for cond in DRIFT_CONDITIONS:
        ms = []
        for n in SUBJECTS:
            for w in windows(n, cond, config, refs[n]):
                m = pulse_bin_vector(w[2], w[3])
                if m is not None:
                    ms.append(m)
        d = np.degrees(np.mean(np.abs(np.angle(np.exp(1j * (np.array([m[1] for m in ms]) - mu_all))))))
        drift[cond] = d
        lines.append(f"| {cond} | {d:.1f} | {np.mean([m[2] for m in ms]):.2f} | "
                     f"{100 * np.mean([m[2] < COH_MIN for m in ms]):.0f}% |")
        print(f"{cond} drift done", flush=True)
    bad_drift = np.mean([drift[c] for c in ("jpeg50", "jpeg20", "mp4v", "dark", "combo")])
    lines += ["", f"Mean |φ drift| over bad conditions = {bad_drift:.1f}° → "
              + ("> 30°: W is not expected to help bad conditions." if bad_drift > 30 else "≤ 30°.")]

    # --- arms on clean, leave-one-subject-out
    arms = ("POS", "SB0", "W1", "W2", "W3")
    hits = {a: [] for a in arms}
    per = {a: {} for a in arms}
    for n in SUBJECTS:
        pbv, mu, sigma = model(n)
        for (_, grid, rgb, hz, _, live_bpm) in clean[n]:
            truth = 60 * hz
            res = {"POS": live_bpm,
                   "SB0": bpm_of(sb_pulse(rgb), grid, config),
                   "W1": bpm_of(sb_pulse(rgb, weight="w1", pbv=pbv), grid, config),
                   "W2": bpm_of(sb_pulse(rgb, weight="w2", pbv=pbv), grid, config),
                   "W3": bpm_of(sb_pulse(rgb, weight="w3", mu=mu, sigma=sigma), grid, config)}
            for a in arms:
                hits[a].append(abs(res[a] - truth) <= 5)
                per[a].setdefault(n, []).append(abs(res[a] - truth) <= 5)
    score = {a: 100 * np.mean(hits[a]) for a in arms}
    lines += ["", "## Clean video, ±5 BPM raw (leave-one-subject-out Pbv)", "",
              "| arm | clean ±5 | gate (≥ 96.4) |", "|---|---|---|"]
    for a in arms:
        gate = "—" if a in ("POS", "SB0") else ("pass" if score[a] >= GATE - 1e-9 else "fail")
        lines.append(f"| {a} | {score[a]:.1f} | {gate} |")
    lines += ["", f"Code check: SB0 {score['SB0']:.1f} vs earlier SB8 93.9 → "
              + ("ok (within 0.5)" if abs(score["SB0"] - 93.9) <= 0.5 else "MISMATCH"),
              "", "Per subject clean ±5 (POS / SB0 / W1 / W2 / W3): " + " | ".join(
                  f"S{n} " + "/".join(f"{100 * np.mean(per[a][n]):.0f}" for a in arms) for n in SUBJECTS)]
    text = "\n".join(lines)
    (OUT / "stage1.md").write_text(text, encoding="utf-8")
    (OUT / "scores.json").write_text(json.dumps(score))
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()
    if args.synthetic:
        sys.exit(0 if synthetic() else 1)
    main()
