"""
Gate G2 — Cơ chế tương quan: PP^T có thật sự là nguồn rò rỉ không?

Đây là gate SINH TỬ cho Trụ B. Nếu không qua, toàn bộ câu chuyện graph-correlated
phải bị rút và headline chuyển sang Định lý E (bất khả nhận dạng).

Ba thiết kế, cùng phần tín hiệu S = P y, cùng phương sai biên V_v, khác nhau
duy nhất ở cấu trúc tương quan ngoài đường chéo của G = P P^T:

  D1  graph        eps~ = P Xi                      G đầy đủ (thực)
  D2  decorrelated eps~_v = sqrt(V_v) z_v, z iid    G -> diag(V)  (phá sạch off-diagonal,
                                                    GIỮ NGUYÊN marginal từng hàng)
  D3  permuted     eps~ = rescale( Pi (P Xi) )      giữ phổ của G, phá liên kết giữa
                                                    cấu trúc tương quan và profile

Dự báo nếu lý thuyết đúng:  leakage(D1) > leakage(D2), có hệ thống trên lưới d/m.
D3 tách thêm: nếu D3 ~ D1 thì cái quan trọng là PHỔ; nếu D3 ~ D2 thì là SỰ CĂN CHỈNH
giữa tương quan và profile.

TIÊU CHÍ BÁC BỎ:  nếu CI(paired diff D1 - D2) chứa 0 trên toàn lưới d/m
                  => PP^T không phải cơ chế => NO-GO cho Trụ B.

Chạy:  python g2_correlation.py --preset full
"""

from __future__ import annotations

import argparse
import itertools
import os

import numpy as np

import common as C

DESIGNS = ("graph", "decorrelated", "permuted")


def build_design(g: C.Graph, design: str, rng: np.random.Generator) -> np.ndarray:
    """
    Dựng X~ cho từng thiết kế. Phần tín hiệu S_v * mu GIỮ NGUYÊN ở cả ba —
    chỉ phần nhiễu lan truyền thay đổi. Đây là điều làm cho phép so sánh
    'marginal-matched': mọi thứ E10 gọi là profile đều bằng nhau theo dựng.
    """
    S = g.signal()
    V = g.V()
    n = g.n
    signal = S[:, None] * g.mu[None, :]

    # GHÉP CẶP: cả ba thiết kế dùng CÙNG một realization nhiễu Xi. Điều này loại
    # bỏ phương sai do rút nhiễu khác nhau, nên hiệu D1-D2 đo đúng tác động của
    # cấu trúc tương quan chứ không lẫn nhiễu Monte Carlo.
    Xi = (g.X - g.y[:, None] * g.mu[None, :]) / g.sigma
    sv = np.sqrt(np.clip(V, 0, None))

    if design == "graph":
        eps = g.P @ Xi
    elif design == "decorrelated":
        # cùng Xi, nhưng mỗi hàng chỉ lấy nhiễu của CHÍNH nó, scale về đúng V_v:
        # marginal (mean, variance) khớp hệt D1, off-diagonal của G bị xoá sạch.
        eps = sv[:, None] * Xi
    elif design == "permuted":
        raw = g.P @ Xi
        perm = rng.permutation(n)
        scale = sv / np.clip(sv[perm], 1e-300, None)
        eps = raw[perm] * scale[:, None]
    else:
        raise ValueError(design)

    return signal + g.sigma * eps


def one_cell(n, d, lam, D, snr, m, eta, rng, null_reps):
    """Một graph replica: dùng CÙNG một đồ thị cho cả ba thiết kế (ghép cặp)."""
    g = C.make_csbm(n=n, d=d, lam=lam, D=D, snr=snr, rng=rng)
    T, Q = C.sample_membership(g, m, rng, sampler="uniform")

    out = []
    for design in DESIGNS:
        Xt = build_design(g, design, rng)
        fit = C.ridge_fit(Xt[T], g.y[T], eta)
        l_in = fit.r_in ** 2
        l_out = (g.y[Q] - Xt[Q] @ fit.w) ** 2
        mt = C.metric_triple(-l_in, -l_out, rng, null_reps=null_reps)

        # Chẩn đoán độ lớn cơ chế: hệ số tương quan hàng do PP^T sinh ra là
        # G_uv / V_v ~ (1/n)/(1/D) = D/n. Ở chế độ thưa nó ~ 0 và G2 mất hết
        # công suất phát hiện DÙ cơ chế có thật. Vì vậy D/n phải là một trục
        # được quét và được báo cáo, không phải hằng số nền.
        Gsub = g.G[np.ix_(T, T)]
        off = Gsub[~np.eye(m, dtype=bool)]
        rec = dict(n=n, d=d, lam=lam, D=D, snr=snr, m=m, d_over_m=d / m,
                   D_over_n=D / n, design=design,
                   row_corr_true=float(off.mean() / (np.diag(Gsub).mean() + 1e-300)),
                   mean_leverage=float(fit.h.mean()),
                   train_risk=float(l_in.mean()), test_risk=float(l_out.mean()),
                   gap=float(l_out.mean() - l_in.mean()))
        rec.update(mt)
        out.append(rec)
    return out


# (n, D) được chọn để D/n trải rộng: tương quan hàng ~ D/n, nên nếu chỉ chạy
# chế độ thưa (D/n ~ 0.003) thì G2 không có công suất phát hiện dù cơ chế có thật.
PRESETS = {
    "smoke": dict(reps=4, d=8, lams=[0.0, 0.4], nD=[(1500, 16), (400, 60)],
                  snr=1.0, dms=[0.05, 0.3], null_reps=0),
    "full": dict(reps=24, d=8, lams=[-0.4, 0.0, 0.2, 0.4, 0.6],
                 nD=[(3000, 8), (3000, 32), (1500, 60), (800, 80), (400, 100)],
                 snr=1.0, dms=[0.01, 0.05, 0.15, 0.3, 0.5, 0.8], null_reps=20),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="full", choices=list(PRESETS))
    ap.add_argument("--seed", type=int, default=20260731)
    ap.add_argument("--eta", type=float, default=1e-3)
    ap.add_argument("--resume", action="store_true",
                    help="bỏ qua cell đã có trong CSV")
    ap.add_argument("--out", default="results/verification")
    a = ap.parse_args()

    cfg = PRESETS[a.preset]
    rng = np.random.default_rng(a.seed)
    grid = list(itertools.product(cfg["lams"], cfg["nD"], cfg["dms"]))
    od = C.out_dir("G2", a.out)
    csv_path = os.path.join(od, "correlation_mechanism.csv")
    csv = C.IncrementalCSV(csv_path, resume=a.resume)
    KEY = ('lam', 'D', 'n', 'd_over_m', 'replica')
    done = csv.done_keys(KEY)
    if done:
        print(f"  [resume] bỏ qua {len(done)} cell-replica đã xong")
    pr = C.Progress(len(grid) * cfg["reps"], "G2")
    for lam, (n, D), dm in grid:
        m = int(round(cfg["d"] / dm))
        if m < cfg["d"] + 5 or 2 * m > n * 0.9 or D >= n * 0.5:
            pr.step(cfg["reps"])
            continue
        for rep in range(cfg["reps"]):
            if (lam, D, n, round(cfg["d"] / m, 10), rep) in done:
                pr.step()
                continue
            batch = one_cell(n, cfg["d"], lam, D, cfg["snr"], m,
                             a.eta, rng, cfg["null_reps"])
            for r in batch:
                r["replica"] = rep
            csv.append(batch)   # checkpoint: cả ba design của một replica
            pr.step()

    pr.close()
    print(f"  -> {csv_path}  ({csv.n} hàng)")
    C.write_meta(os.path.join(od, "meta.json"), gate="G2", preset=a.preset,
                 seed=a.seed, eta=a.eta, config=cfg, n_rows=csv.n)


if __name__ == "__main__":
    import sys
    try:
        main()
    except BaseException:
        C.dump_error("G2", sys.argv)
        raise
