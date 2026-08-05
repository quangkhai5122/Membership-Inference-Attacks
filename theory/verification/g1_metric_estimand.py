"""
Gate G1 — Metric và estimand (phản biện §6.1 và §6.4).

Hai câu hỏi tách rời:

  G1.A  METRIC. Cùng một thí nghiệm, báo cáo song song:
          AUC          (chance 0.5)
          ks_adv       (chance 0;  = TV khi likelihood ratio đơn điệu)
          bal_acc      (chance 0.5; = (1+ks_adv)/2)
          ks_adv_corr  (đã trừ null hoán vị)
        Mục tiêu: cho thấy ba con số KHÁC NHAU về độ lớn cho cùng một hiện tượng,
        nên mọi phát biểu "Adv -> 1/2" trong v3 là mơ hồ và phải khai báo metric.

  G1.B  ESTIMAND. Ba đại lượng thường bị đồng nhất trong tài liệu MIA:
          delete_one     l_v(model trên T\\{v}) - l_v(model trên T)      [LOO exact]
          swap_one       như trên nhưng thêm một non-member để giữ |T| = m
          train_test     mean(loss non-member) - mean(loss member), một model
        Claim cần kiểm: chênh lệch giữa chúng là O(1/m) — tức CÙNG BẬC với
        chính tín hiệu MIA, nên không được gọi là bỏ qua được.
        Ta fit log|chênh lệch| ~ a + b*log(m) và kiểm b ~ -1.

Chạy:  python g1_metric_estimand.py --preset full
"""

from __future__ import annotations

import argparse
import itertools
import os

import numpy as np

import common as C


def one_cell(n, d, lam, D, snr, m, eta, rng, n_pairs, null_reps):
    g = C.make_csbm(n=n, d=d, lam=lam, D=D, snr=snr, rng=rng)
    T, Q = C.sample_membership(g, m, rng, sampler="uniform")
    Xt = g.propagated()
    fit = C.ridge_fit(Xt[T], g.y[T], eta)

    l_in = fit.r_in ** 2
    l_out_q = (g.y[Q] - Xt[Q] @ fit.w) ** 2

    # ---- G1.A: ba metric trên cùng một cặp phân phối score ----
    mt = C.metric_triple(-l_in, -l_out_q, rng, null_reps=null_reps)

    # ---- G1.B: ba estimand ----
    # 1) delete-one, exact qua đồng nhất thức LOO
    delete_one = C.loo_loss_gap(fit)

    # 2) swap-one, exact qua cập nhật rank-2
    k = min(n_pairs, m, len(Q))
    vs = rng.choice(m, size=k, replace=False)
    us = rng.choice(len(Q), size=k, replace=False)
    swap_one = C.swap_one_gap(Xt[T], g.y[T], Xt[Q], g.y[Q], eta,
                              list(zip(vs.tolist(), us.tolist())))

    # 3) train-test gap, một model duy nhất
    train_test = float(l_out_q.mean() - l_in.mean())

    d1 = float(delete_one.mean())
    d2 = float(swap_one.mean())
    rec = dict(n=n, d=d, lam=lam, D=D, snr=snr, m=m, d_over_m=d / m, eta=eta,
               est_delete_one=d1, est_swap_one=d2, est_train_test=train_test,
               diff_delete_swap=d1 - d2,
               diff_delete_traintest=d1 - train_test,
               rel_diff_delete_swap=abs(d1 - d2) / (abs(d1) + 1e-12),
               rel_diff_delete_traintest=abs(d1 - train_test) / (abs(d1) + 1e-12),
               n_swap_pairs=k,
               mean_leverage=float(fit.h.mean()), sum_h=float(fit.h.sum()))
    rec.update(mt)
    return rec


PRESETS = {
    "smoke": dict(n=1500, reps=4, d=8, lams=[0.0, 0.4], Ds=[16], snr=1.0,
                  ms=[40, 200], n_pairs=60, null_reps=20),
    "full": dict(n=4000, reps=24, d=8, lams=[0.0, 0.4], Ds=[8, 32], snr=1.0,
                 ms=[16, 32, 64, 128, 256, 512, 1024], n_pairs=200, null_reps=50),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="full", choices=list(PRESETS))
    ap.add_argument("--seed", type=int, default=20260732)
    ap.add_argument("--eta", type=float, default=1e-3)
    ap.add_argument("--resume", action="store_true",
                    help="bỏ qua cell đã có trong CSV")
    ap.add_argument("--out", default="results/verification")
    a = ap.parse_args()

    cfg = PRESETS[a.preset]
    rng = np.random.default_rng(a.seed)
    grid = list(itertools.product(cfg["lams"], cfg["Ds"], cfg["ms"]))
    od = C.out_dir("G1", a.out)
    csv_path = os.path.join(od, "metric_estimand.csv")
    csv = C.IncrementalCSV(csv_path, resume=a.resume)
    KEY = ('lam', 'D', 'm', 'replica')
    done = csv.done_keys(KEY)
    if done:
        print(f"  [resume] bỏ qua {len(done)} cell-replica đã xong")
    pr = C.Progress(len(grid) * cfg["reps"], "G1")
    for lam, D, m in grid:
        if m < cfg["d"] + 5 or 2 * m > cfg["n"] * 0.9:
            pr.step(cfg["reps"])
            continue
        for rep in range(cfg["reps"]):
            if (lam, D, m, rep) in done:
                pr.step()
                continue
            r = one_cell(cfg["n"], cfg["d"], lam, D, cfg["snr"], m, a.eta,
                         rng, cfg["n_pairs"], cfg["null_reps"])
            r["replica"] = rep
            csv.append([r])
            pr.step()

    pr.close()
    print(f"  -> {csv_path}  ({csv.n} hàng)")
    C.write_meta(os.path.join(od, "meta.json"), gate="G1", preset=a.preset,
                 seed=a.seed, eta=a.eta, config=cfg, n_rows=csv.n)


if __name__ == "__main__":
    import sys
    try:
        main()
    except BaseException:
        C.dump_error("G1", sys.argv)
        raise
