"""
T3 — Kiểm chứng đính chính Định lý 7(iii) (mục 3 của Route1_v4_review_response_and_roadmap.md).

Ba claim được kiểm, độc lập nhau:

  T3.1  RÀNG BUỘC TỔNG.  sum_{v in T} h_vv = d - eta*tr(M), nên mean(m*h_vv) = d
        chính xác. Mọi công thức leverage phải thoả. Công thức v3
        m*h = d + Psi^2/(1+gamma^2) cho giá trị > d với MỌI node ⇒ vi phạm.

  T3.2  CÔNG THỨC ĐÍNH CHÍNH.  m*h_vv = d + (Psi_v^2 - gt^2)/(1 + gt^2),
        với gt^2 = gamma^2 + (1-lam^2)*snr^2 và gamma = |lam| sqrt(D) snr.
        So sai số trung bình của ba ứng viên: v3, đính chính-gamma, đính chính-gt.

  T3.3  TỈ SỐ TÍN HIỆU/NHIỄU.  Hồi quy m*h - d lên phần profile dự báo được.
        Claim: slope ~ 1 nhưng corr thấp và sd(dư) >> sd(dự báo) khi d/m -> 0,
        tức leverage KHÔNG mang tín hiệu khai thác được trong chế độ này;
        tỉ số này phải cải thiện khi d/m tăng.

Chạy:  python t3_leverage_law.py --preset full
"""

from __future__ import annotations

import argparse
import itertools
import os

import numpy as np

import common as C


def one_cell(n, d, lam, D, snr, m, eta, rng):
    g = C.make_csbm(n=n, d=d, lam=lam, D=D, snr=snr, rng=rng)
    T, _ = C.sample_membership(g, m, rng, sampler="uniform")
    Xt = g.propagated()
    fit = C.ridge_fit(Xt[T], g.y[T], eta)

    psi = g.psi()[T]
    gamma2 = lam ** 2 * D * snr ** 2
    gt2 = gamma2 + (1.0 - lam ** 2) * snr ** 2

    mh = m * fit.h
    pred_v3 = d + psi ** 2 / (1.0 + gamma2)          # công thức v3 T7(iii)
    pred_g = d + (psi ** 2 - gamma2) / (1.0 + gamma2)  # đính chính, gamma thô
    pred_gt = d + (psi ** 2 - gt2) / (1.0 + gt2)      # đính chính, gamma tinh

    # T3.3: hồi quy phần dao động lên phần profile giải thích được
    x = (psi ** 2 - psi.mean() ** 2 - psi.var()) / (1.0 + gt2)
    ycen = mh - d
    if x.std() > 1e-12:
        slope = float(np.polyfit(x, ycen, 1)[0])
        corr = float(np.corrcoef(x, ycen)[0, 1])
    else:
        slope, corr = float("nan"), float("nan")

    return {
        "n": n, "d": d, "lam": lam, "D": D, "snr": snr, "m": m,
        "d_over_m": d / m, "eta": eta,
        # T3.1
        "sum_h": float(fit.h.sum()),
        "sum_h_minus_d": float(fit.h.sum() - d),
        "mean_mh": float(mh.mean()),
        # T3.2 — sai số tuyệt đối trung bình của từng ứng viên
        "mae_v3": float(np.abs(mh - pred_v3).mean()),
        "mae_corrected_gamma": float(np.abs(mh - pred_g).mean()),
        "mae_corrected_gammatilde": float(np.abs(mh - pred_gt).mean()),
        "bias_v3": float((pred_v3 - mh).mean()),
        "bias_corrected_gammatilde": float((pred_gt - mh).mean()),
        # T3.3
        "slope": slope, "corr": corr,
        "sd_fluct": float(ycen.std()),
        "sd_pred": float(x.std()),
        "sd_ratio": float(x.std() / (ycen.std() + 1e-12)),
        "sqrt_2d": float(np.sqrt(2 * d)),
        "gamma2": gamma2, "gammatilde2": gt2,
    }


PRESETS = {
    "smoke": dict(n=1500, reps=3, ds=[6], lams=[0.0, 0.4], Ds=[20],
                  snrs=[1.0], dms=[0.02, 0.25]),
    "full": dict(n=4000, reps=10, ds=[6, 16], lams=[0.0, 0.2, 0.4, 0.8],
                 Ds=[16, 40], snrs=[0.5, 1.0, 2.0],
                 dms=[0.005, 0.02, 0.05, 0.15, 0.3, 0.5]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="full", choices=list(PRESETS))
    ap.add_argument("--seed", type=int, default=20260730)
    ap.add_argument("--eta", type=float, default=1e-6)
    ap.add_argument("--resume", action="store_true",
                    help="bỏ qua cell đã có trong CSV")
    ap.add_argument("--out", default="results/verification")
    a = ap.parse_args()

    cfg = PRESETS[a.preset]
    rng = np.random.default_rng(a.seed)
    grid = list(itertools.product(cfg["ds"], cfg["lams"], cfg["Ds"],
                                 cfg["snrs"], cfg["dms"]))
    od = C.out_dir("T3", a.out)
    csv_path = os.path.join(od, "leverage_law.csv")
    csv = C.IncrementalCSV(csv_path, resume=a.resume)
    KEY = ('lam', 'D', 'snr', 'd_over_m', 'replica')
    done = csv.done_keys(KEY)
    if done:
        print(f"  [resume] bỏ qua {len(done)} cell-replica đã xong")
    pr = C.Progress(len(grid) * cfg["reps"], "T3")
    for d, lam, D, snr, dm in grid:
        m = int(round(d / dm))
        if m < d + 5 or 2 * m > cfg["n"] * 0.9:
            pr.step(cfg["reps"])
            continue
        for rep in range(cfg["reps"]):
            if (lam, D, snr, round(d / m, 10), rep) in done:
                pr.step()
                continue
            r = one_cell(cfg["n"], d, lam, D, snr, m, a.eta, rng)
            r["replica"] = rep
            csv.append([r])
            pr.step()

    pr.close()
    print(f"  -> {csv_path}  ({csv.n} hàng)")
    C.write_meta(os.path.join(od, "meta.json"), gate="T3", preset=a.preset,
                 seed=a.seed, eta=a.eta, config=cfg, n_rows=csv.n)


if __name__ == "__main__":
    import sys
    try:
        main()
    except BaseException:
        C.dump_error("T3", sys.argv)
        raise
