"""
Gate G3 — q_v có phải thống kê đủ graph-specific không?

Quyết định số phận đề xuất Schur complement của bản phản biện §8.2, và cùng với
đó là việc có đáng đầu tư vào Định lý B/C hay không.

Bốn attacker LỒNG NHAU, cùng dữ liệu, cùng calibration, so trên HELD-OUT:

    A0 : (r^2)                                  — Yeom/loss-only
    A1 : (h, r^2)                               — Dorseuil i.i.d.
    A2 : (h, r^2, Psi, V, deg)                  — thêm profile (đã có trong v3)
    A3 : (h, r^2, Psi, V, deg, q_v, ||g_vT||)   — thêm thống kê graph-correlation

GO   : A3 cải thiện held-out log-lik / AUC so với A2, CI ghép cặp không chứa 0.
NO-GO: A2 ~ A3  =>  q_v là scaffolding, không phải cơ chế  =>  đừng làm Định lý C.

LƯU Ý THREAT MODEL (bắt buộc ghi vào paper): q_v và Psi_v đều là ORACLE feature —
q_v cần biết tập train T, Psi_v cần nhãn hàng xóm thật. G3 KHÔNG phải claim về
attacker thực tế; nó là câu hỏi lý thuyết "luật của (h, r) có phụ thuộc q_v không".
Diễn giải nó như một attack sẽ lặp lại đúng lỗi M3 mà E7 đã phơi bày.

q_v được tính bằng schur_qv_matched: cả member lẫn non-member đều điều kiện trên
m-1 hàng train, để chênh lệch kích thước tập điều kiện không tự tạo ra tín hiệu.

Chạy:  python g3_sufficient_stat.py --preset full
"""

from __future__ import annotations

import argparse
import itertools
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import common as C

ATTACKERS = {
    "A0_loss": ["r2"],
    "A1_dorseuil": ["h", "r2"],
    "A2_profile": ["h", "r2", "psi", "psi2", "V", "deg"],
    "A3_graphcorr": ["h", "r2", "psi", "psi2", "V", "deg", "qv", "gnorm"],
}


def _cross_fit(X, ylab, rng, folds=5, creg=0.5):
    """
    Cross-fitting K-fold: mỗi điểm được chấm bởi model KHÔNG thấy nó, và toàn bộ
    điểm đều được dùng để đánh giá.

    Vì sao không dùng split 50/50 một lần: ở các cell d/m lớn, m nhỏ (~30), nên
    attacker chỉ có ~30 mẫu để học 8 feature. Split một lần làm A2/A3 thua A1 do
    overfit của CHÍNH attacker, không phải do feature vô dụng — tức là ta sẽ đo
    nhầm phương sai ước lượng thành "q_v không có ích". Cross-fitting + phạt
    mạnh hơn (C=0.5) loại được nhầm lẫn đó.
    """
    N = len(ylab)
    idx = rng.permutation(N)
    p = np.full(N, 0.5)
    for k in range(folds):
        te = idx[k::folds]
        tr = np.setdiff1d(idx, te, assume_unique=False)
        if len(tr) < 10 or len(np.unique(ylab[tr])) < 2:
            continue
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=3000, C=creg)
        clf.fit(sc.transform(X[tr]), ylab[tr])
        p[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    p = np.clip(p, 1e-9, 1 - 1e-9)
    ll = float(np.mean(ylab * np.log(p) + (1 - ylab) * np.log(1 - p)))
    return C.auc(p[ylab == 1], p[ylab == 0]), ll, p


def one_cell(n, d, lam, D, snr, m, eta, rng, null_reps):
    g = C.make_csbm(n=n, d=d, lam=lam, D=D, snr=snr, rng=rng)
    T, Q = C.sample_membership(g, m, rng, sampler="uniform")
    Xt = g.propagated()
    fit = C.ridge_fit(Xt[T], g.y[T], eta)

    V = g.V()
    psi = g.psi()
    deg = g.degrees().astype(float)
    qmap, gmap = C.schur_qv_matched(g.G, T, Q, V, rng)

    # ---- đặc trưng per-node ----
    # r2 phải là OBSERVABLE MÀ ATTACKER THẬT SỰ THẤY: loss in-sample cho member,
    # loss out-of-sample cho non-member. Dùng r_out (LOO) cho member là dùng đại
    # lượng phản thực của lý thuyết, không phải quan sát — và làm attacker
    # loss-only tụt xuống dưới chance. Giữ r_out riêng làm biến chẩn đoán.
    h_m = fit.h
    h_q = np.einsum("ij,jk,ik->i", Xt[Q], fit.M, Xt[Q])
    r_m_obs = fit.r_in
    r_q_obs = g.y[Q] - Xt[Q] @ fit.w

    def pack(idx, h, r):
        return dict(h=h, r2=r ** 2, psi=psi[idx], psi2=psi[idx] ** 2,
                    V=V[idx], deg=deg[idx],
                    qv=np.array([qmap[int(i)] for i in idx]),
                    gnorm=np.array([gmap[int(i)] for i in idx]))

    fm, fq = pack(T, h_m, r_m_obs), pack(Q, h_q, r_q_obs)
    label = np.concatenate([np.ones(len(T)), np.zeros(len(Q))])
    feats = {k: np.concatenate([fm[k], fq[k]]) for k in fm}

    # ---- chẩn đoán artifact: q_v THÔ (không khớp kích thước tập điều kiện) ----
    # Với v in T, q thô = 0 chính xác vì v nằm trong chính tập điều kiện. Nếu dùng
    # bản thô làm feature, attacker tách hai nhóm HOÀN HẢO — 100% artifact.
    # Cột này để chứng minh việc khớp kích thước là bắt buộc, không phải tuỳ chọn.
    q_raw, _ = C.schur_qv(g.G, T, V)
    auc_qv_raw = C.auc(-q_raw[T], -q_raw[Q])

    rec = dict(n=n, d=d, lam=lam, D=D, snr=snr, m=m, d_over_m=d / m,
               m_over_n=m / n, eta=eta,
               mean_qv_member=float(np.mean(fm["qv"])),
               mean_qv_nonmember=float(np.mean(fq["qv"])),
               qv_group_diff=float(np.mean(fm["qv"]) - np.mean(fq["qv"])),
               mean_V=float(V.mean()),
               qv_over_V=float(np.mean(fm["qv"]) / (V[T].mean() + 1e-300)),
               auc_qv_raw_ARTIFACT=float(auc_qv_raw),
               mean_r_out2_member=float(np.mean(fit.r_out ** 2)),
               mean_r_in2_member=float(np.mean(fit.r_in ** 2)))

    # baseline không học: loss-only theo ngưỡng
    rec.update({f"raw_{k}": v for k, v in
                C.metric_triple(-fm["r2"], -fq["r2"], rng, null_reps=null_reps).items()})

    for name, cols in ATTACKERS.items():
        Xa = np.column_stack([feats[c] for c in cols])
        try:
            a_, ll_, _ = _cross_fit(Xa, label, rng)
        except Exception:
            a_, ll_ = float("nan"), float("nan")
        rec[f"auc_{name}"] = a_
        rec[f"ll_{name}"] = ll_
    rec["gain_A3_over_A2_auc"] = rec["auc_A3_graphcorr"] - rec["auc_A2_profile"]
    rec["gain_A3_over_A2_ll"] = rec["ll_A3_graphcorr"] - rec["ll_A2_profile"]
    rec["gain_A2_over_A1_auc"] = rec["auc_A2_profile"] - rec["auc_A1_dorseuil"]
    rec["gain_A1_over_A0_auc"] = rec["auc_A1_dorseuil"] - rec["auc_A0_loss"]
    return rec


PRESETS = {
    # n giữ nhỏ vì G3 cần dựng G (n^2) và nghịch đảo G_T (m^3).
    # Hai giá trị n để m/n biến thiên độc lập với d/m: q_v chỉ có biên độ khi
    # tập train phủ được một phần đáng kể đồ thị, nên m/n là trục thứ hai bắt buộc.
    "smoke": dict(ns=[1200], reps=4, d=8, lams=[0.0, 0.4], Ds=[16], snr=1.0,
                  dms=[0.05, 0.3], null_reps=0),
    "full": dict(ns=[1200, 2500], reps=20, d=8, lams=[0.0, 0.2, 0.4, 0.6],
                 Ds=[8, 32], snr=1.0,
                 dms=[0.01, 0.02, 0.05, 0.15, 0.3, 0.5], null_reps=20),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="full", choices=list(PRESETS))
    ap.add_argument("--seed", type=int, default=20260733)
    ap.add_argument("--eta", type=float, default=1e-3)
    ap.add_argument("--resume", action="store_true",
                    help="bỏ qua cell đã có trong CSV")
    ap.add_argument("--out", default="results/verification")
    a = ap.parse_args()

    cfg = PRESETS[a.preset]
    rng = np.random.default_rng(a.seed)
    grid = list(itertools.product(cfg["ns"], cfg["lams"], cfg["Ds"], cfg["dms"]))
    od = C.out_dir("G3", a.out)
    csv_path = os.path.join(od, "sufficient_stat.csv")
    csv = C.IncrementalCSV(csv_path, resume=a.resume)
    KEY = ('lam', 'D', 'n', 'd_over_m', 'replica')
    done = csv.done_keys(KEY)
    if done:
        print(f"  [resume] bỏ qua {len(done)} cell-replica đã xong")
    pr = C.Progress(len(grid) * cfg["reps"], "G3")
    for n, lam, D, dm in grid:
        m = int(round(cfg["d"] / dm))
        if m < cfg["d"] + 5 or 2 * m > n * 0.9:
            pr.step(cfg["reps"])
            continue
        for rep in range(cfg["reps"]):
            if (lam, D, n, round(cfg["d"] / m, 10), rep) in done:
                pr.step()
                continue
            r = one_cell(n, cfg["d"], lam, D, cfg["snr"], m, a.eta,
                         rng, cfg["null_reps"])
            r["replica"] = rep
            csv.append([r])
            pr.step()

    pr.close()
    print(f"  -> {csv_path}  ({csv.n} hàng)")
    C.write_meta(os.path.join(od, "meta.json"), gate="G3", preset=a.preset,
                 seed=a.seed, eta=a.eta, config=cfg, n_rows=csv.n)


if __name__ == "__main__":
    import sys
    try:
        main()
    except BaseException:
        C.dump_error("G3", sys.argv)
        raise
