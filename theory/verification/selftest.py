"""
selftest.py — CHẠY CÁI NÀY TRƯỚC TIÊN.

Kiểm tra mọi bất biến toán học và mọi đường code trong ~1 phút, trước khi bỏ ra
vài giờ cho lượt chạy đầy đủ. Mỗi kiểm tra là một mệnh đề có thể sai độc lập;
nếu một cái FAIL thì mọi kết luận dựa trên nó đều vô nghĩa.

    python selftest.py

Phần torch chỉ chạy nếu import được torch; nếu không, nó SKIP và các gate khác
vẫn dùng được (G0 chạy với --no-torch).
"""

from __future__ import annotations

import sys
import traceback

import numpy as np

import common as C

OK, BAD, SKIP = [], [], []


def check(name, fn):
    try:
        detail = fn()
        OK.append((name, detail))
        print(f"  [PASS] {name}" + (f"   {detail}" if detail else ""))
    except AssertionError as e:
        BAD.append((name, str(e)))
        print(f"  [FAIL] {name}\n         {e}")
    except Exception as e:
        BAD.append((name, f"{type(e).__name__}: {e}"))
        print(f"  [ERR ] {name}\n         {type(e).__name__}: {e}")
        traceback.print_exc(limit=3)


def skip(name, why):
    SKIP.append((name, why))
    print(f"  [SKIP] {name}   ({why})")


# ---------------------------------------------------------------------------
print("\n=== 1. Sinh CSBM và toán tử lan truyền ===")
RNG = np.random.default_rng(42)
G = C.make_csbm(n=1500, d=6, lam=0.4, D=25, snr=1.0, rng=RNG)


def t_degree():
    dm = G.degrees().mean()
    assert abs(dm - 25) / 25 < 0.10, f"bậc TB {dm:.2f}, kỳ vọng ~25"
    return f"bậc TB = {dm:.2f}"


def t_rowstoch():
    s = G.P[G.keep].sum(1)
    assert np.abs(s - 1).max() < 1e-12, "P không chuẩn hoá hàng"
    return "P chuẩn hoá hàng ✓"


def t_gram_diag():
    err = np.abs(np.diag(G.G) - G.V()).max()
    assert err < 1e-12, f"diag(G) != V, sai số {err:.2e}"
    return f"diag(PP^T) = V, sai số {err:.1e}"


def t_Vv_scale():
    v = G.V().mean()
    assert abs(v * 25 - 1) < 0.25, f"V_v*D = {v*25:.3f}, kỳ vọng ~1"
    return f"V_v ≈ 1/D  (V*D = {v*25:.3f})"


check("bậc trung bình khớp D", t_degree)
check("P là ma trận ngẫu nhiên hàng", t_rowstoch)
check("đường chéo Gram = V_v", t_gram_diag)
check("V_v ~ 1/D", t_Vv_scale)

# ---------------------------------------------------------------------------
print("\n=== 2. Định lý 7(ii): chữ ký common-neighbor 1 ± λ² ===")


def t_signature():
    n, y, Gm = G.n, G.y, G.G
    off = ~np.eye(n, dtype=bool)
    same = (y[:, None] == y[None, :]) & off
    diff = (y[:, None] != y[None, :]) & off
    ms, md = Gm[same].mean() * n, Gm[diff].mean() * n
    ps, pd = 1 + 0.4 ** 2, 1 - 0.4 ** 2
    assert abs(ms - ps) < 0.06 and abs(md - pd) < 0.06, \
        f"đo {ms:.4f}/{md:.4f}, dự báo {ps}/{pd}"
    return f"cùng lớp {ms:.4f} (dự báo {ps}), khác lớp {md:.4f} (dự báo {pd})"


check("E[n·G_uv | y_u y_v] = 1 + λ² y_u y_v", t_signature)

# ---------------------------------------------------------------------------
print("\n=== 3. Ridge: leverage, LOO, swap-one ===")
Xt = G.propagated()
T, Q = C.sample_membership(G, 400, RNG)
FIT = C.ridge_fit(Xt[T], G.y[T], 1e-6)


def t_sumrule():
    err = abs(FIT.h.sum() - G.d)
    assert err < 1e-4, f"Σh = {FIT.h.sum():.6f}, phải = d = {G.d}"
    return f"Σ h_vv = {FIT.h.sum():.6f} = d  (đây là RÀNG BUỘC T3.1)"


def t_loo():
    v = 3
    keep = np.delete(np.arange(len(T)), v)
    Xk, yk = Xt[T][keep], G.y[T][keep]
    w2 = np.linalg.solve(Xk.T @ Xk + 1e-6 * np.eye(G.d), Xk.T @ yk)
    brute = G.y[T][v] - Xt[T][v] @ w2
    err = abs(FIT.r_out[v] - brute)
    assert err < 1e-8, f"r_out sai lệch {err:.2e} so với train lại"
    return f"r_out khớp brute-force, sai số {err:.1e}"


def t_swap():
    v, u = 5, 7
    got = C.swap_one_gap(Xt[T], G.y[T], Xt[Q], G.y[Q], 1e-6, [(v, u)])[0]
    Xn = np.vstack([np.delete(Xt[T], v, 0), Xt[Q][u:u + 1]])
    yn = np.concatenate([np.delete(G.y[T], v), G.y[Q][u:u + 1]])
    w2 = np.linalg.solve(Xn.T @ Xn + 1e-6 * np.eye(G.d), Xn.T @ yn)
    brute = (G.y[T][v] - Xt[T][v] @ w2) ** 2 - (G.y[T][v] - Xt[T][v] @ FIT.w) ** 2
    err = abs(got - brute) / (abs(brute) + 1e-12)
    assert err < 1e-6, f"swap-one lệch {err:.2e} tương đối so với train lại"
    return f"cập nhật rank-2 khớp train lại, lệch tương đối {err:.1e}"


def t_leverage_formula():
    lam, D, snr, m, d = G.lam, 25, G.snr, len(T), G.d
    psi = G.psi()[T]
    g2 = lam ** 2 * D * snr ** 2 + (1 - lam ** 2) * snr ** 2
    pred = d + (psi ** 2 - g2) / (1 + g2)
    bias_new = float((pred - m * FIT.h).mean())
    bias_v3 = float((d + psi ** 2 / (1 + lam ** 2 * D * snr ** 2)
                     - m * FIT.h).mean())
    assert abs(bias_new) < abs(bias_v3), \
        f"đính chính không tốt hơn v3 ({bias_new:+.3f} vs {bias_v3:+.3f})"
    return f"bias: v3 = {bias_v3:+.4f}, đính chính = {bias_new:+.4f}"


check("RÀNG BUỘC TỔNG Σ h_vv = d", t_sumrule)
check("đồng nhất thức LOO r_out = r_in/(1-h)", t_loo)
check("swap-one rank-2 = train lại", t_swap)
check("công thức leverage đính chính tốt hơn v3", t_leverage_formula)

# ---------------------------------------------------------------------------
print("\n=== 4. Phần bù Schur q_v ===")


def t_schur_raw():
    q, _ = C.schur_qv(G.G, T, G.V())
    assert np.abs(q[T]).max() < 1e-8, "q thô phải = 0 trên T"
    return f"q thô trên T = {np.abs(q[T]).max():.1e} (bằng 0 ⇒ dùng nó làm feature là ARTIFACT)"


def t_schur_matched():
    qm, gm = C.schur_qv_matched(G.G, T, Q, G.V(), RNG)
    a = np.mean([qm[int(v)] for v in T])
    b = np.mean([qm[int(v)] for v in Q])
    assert a > 0 and b > 0, "q khớp kích thước phải dương ở cả hai nhóm"
    rel = abs(a - b) / max(a, b)
    assert rel < 0.25, f"lệch nhóm {rel:.3f} quá lớn — khớp kích thước hỏng"
    return f"q member {a:.5f} vs non-member {b:.5f} (lệch {100*rel:.1f}%)"


def t_schur_identity():
    """q_v cho v in T phải = 1/(G_T^{-1})_vv."""
    GT = G.G[np.ix_(T, T)] + 1e-9 * np.eye(len(T))
    inv = np.linalg.inv(GT)
    qm, _ = C.schur_qv_matched(G.G, T, Q, G.V(), RNG)
    got = np.array([qm[int(v)] for v in T])
    want = 1.0 / np.diag(inv)
    err = np.abs(got - want).max()
    assert err < 1e-9, f"đồng nhất thức Schur sai, sai số {err:.2e}"
    return f"q_v = 1/(G_T^-1)_vv, sai số {err:.1e}"


check("q_v thô = 0 trên T (bằng chứng artifact)", t_schur_raw)
check("q_v khớp kích thước dương và cân bằng hai nhóm", t_schur_matched)
check("đồng nhất thức Schur 1/(G_T^-1)_vv", t_schur_identity)

# ---------------------------------------------------------------------------
print("\n=== 5. Metric ===")


def t_metric_null():
    z = RNG.normal(size=4000)
    r = C.metric_triple(z[:2000], z[2000:], RNG, null_reps=30)
    assert abs(r["auc"] - 0.5) < 0.05, f"AUC dưới null = {r['auc']:.3f}"
    assert r["ks_adv"] < 0.10, f"ks_adv dưới null = {r['ks_adv']:.3f}"
    return f"null: auc {r['auc']:.3f}, ks {r['ks_adv']:.3f}, corr {r['ks_adv_corr']:+.3f}"


def t_metric_sep():
    r = C.metric_triple(RNG.normal(3, 1, 3000), RNG.normal(0, 1, 3000), RNG)
    assert r["auc"] > 0.95 and r["ks_adv"] > 0.8, "không phát hiện tách rõ"
    return f"tách 3σ: auc {r['auc']:.3f}, ks {r['ks_adv']:.3f}, bal_acc {r['bal_acc']:.3f}"


def t_metric_distinct():
    r = C.metric_triple(RNG.normal(0.5, 1, 3000), RNG.normal(0, 1, 3000), RNG)
    assert abs((r["auc"] - 0.5) - r["ks_adv"]) > 0.02, \
        "AUC-0.5 và ks_adv trùng nhau — mất ý nghĩa của G1.A"
    return f"AUC−0.5 = {r['auc']-0.5:.4f} ≠ ks_adv = {r['ks_adv']:.4f} (đúng: ba metric khác nhau)"


check("metric ở mức chance dưới null", t_metric_null)
check("metric phát hiện tách rõ", t_metric_sep)
check("AUC−0.5 và ks_adv là hai đại lượng khác nhau", t_metric_distinct)

# ---------------------------------------------------------------------------
print("\n=== 6. Thiết kế G2 (phá tương quan) ===")


def t_g2_designs():
    import g2_correlation as g2
    Xs = {dz: g2.build_design(G, dz, RNG) for dz in g2.DESIGNS}
    V = G.V()
    out = []
    for dz, Xd in Xs.items():
        eps = (Xd - G.signal()[:, None] * G.mu[None, :]) / G.sigma
        emp = (eps ** 2).sum(1) / G.d
        rel = np.abs(emp.mean() - V.mean()) / V.mean()
        assert rel < 0.15, f"{dz}: phương sai biên lệch {rel:.3f} — không marginal-matched"
        off = np.corrcoef(eps[:400, 0], eps[:400, 1])[0, 1]
        out.append(f"{dz}: var khớp (lệch {100*rel:.1f}%)")
    Xg = (Xs["graph"] - G.signal()[:, None] * G.mu[None, :])[:, 0]
    Xdc = (Xs["decorrelated"] - G.signal()[:, None] * G.mu[None, :])[:, 0]
    cg = np.abs(np.corrcoef(np.stack([Xg[i::3] for i in range(3)]))[0, 1])
    return "; ".join(out)


def t_g2_offdiag():
    """
    Thiết kế decorrelated phải thật sự phá tương quan ngoài đường chéo.

    KHÔNG đo bằng |off-diagonal| trung bình của Gram thực nghiệm: ở d nhỏ, đại
    lượng đó bị sàn nhiễu lấy mẫu (~V/sqrt(d)) áp đảo và HAI thiết kế cho cùng
    một con số — kiểm tra kiểu đó luôn FAIL dù code đúng.
    Đo bằng TƯƠNG QUAN giữa Gram thực nghiệm và G_uv thật: graph phải dương rõ,
    decorrelated phải ~ 0.
    """
    import g2_correlation as g2
    idx = np.arange(0, G.n, 3)[:400]  # mẫu con để ma trận cặp vừa bộ nhớ
    Gtrue = G.G[np.ix_(idx, idx)]
    off = ~np.eye(len(idx), dtype=bool)
    res = {}
    for dz in ["graph", "decorrelated"]:
        # trung bình nhiều lần rút để hạ sàn nhiễu
        acc = np.zeros((len(idx), len(idx)))
        R = 12
        for _ in range(R):
            gg = C.make_csbm(n=G.n, d=G.d, lam=G.lam, D=25, snr=G.snr, rng=RNG)
            gg.P[:], gg.A[:] = G.P, G.A  # cố định đồ thị, chỉ rút lại nhiễu
            Xd = g2.build_design(gg, dz, RNG)
            eps = (Xd - gg.signal()[:, None] * gg.mu[None, :]) / gg.sigma
            acc += eps[idx] @ eps[idx].T / gg.d
        acc /= R
        res[dz] = float(np.corrcoef(acc[off], Gtrue[off])[0, 1])
    assert res["graph"] > 0.15, \
        f"thiết kế graph không mang cấu trúc G (corr {res['graph']:.3f})"
    assert abs(res["decorrelated"]) < 0.5 * res["graph"], \
        f"decorrelated chưa phá được off-diagonal: {res}"
    return (f"corr(Gram thực nghiệm, G_uv thật): graph {res['graph']:+.3f}, "
            f"decorrelated {res['decorrelated']:+.3f}")


def t_g2_correlation_magnitude():
    """
    CẢNH BÁO ĐỘ LỚN — không phải kiểm tra code mà là kiểm tra tính khả thi của G2.

    Hệ số tương quan hàng do PP^T sinh ra là G_uv/V_v ~ (1/n)/(1/D) = D/n.
    Ở chế độ thưa (D/n nhỏ) tương quan gần như bằng 0, nên G2 KHÔNG THỂ phát hiện
    hiệu ứng dù nó có thật. Đây chính là điểm §6.8 của bản phản biện nêu, nhưng
    áp cho toàn bộ cơ chế PP^T chứ không chỉ số hạng chéo hàng xóm.
    """
    V = G.V().mean()
    off = G.G[~np.eye(G.n, dtype=bool)]
    rho = off.mean() / V
    assert rho > 0, "tương quan hàng trung bình phải dương"
    return (f"tương quan hàng trung bình = {rho:.4f} ≈ D/n = {25/G.n:.4f} "
            f"⇒ G2 CẦN quét D/n, nếu chỉ chạy chế độ thưa sẽ vô hiệu")


check("ba thiết kế G2 khớp phương sai biên", t_g2_designs)
check("thiết kế decorrelated thật sự phá off-diagonal", t_g2_offdiag)
check("độ lớn tương quan hàng ~ D/n (khả thi của G2)", t_g2_correlation_magnitude)

# ---------------------------------------------------------------------------
print("\n=== 7. Đường code torch (G0 neural) ===")
try:
    import torch
    HAVE_TORCH = True
    print(f"  torch {torch.__version__}, cuda={torch.cuda.is_available()}")
except ImportError:
    HAVE_TORCH = False

if not HAVE_TORCH:
    skip("mọi kiểm tra GNN", "không import được torch — chạy G0 với --no-torch")
else:
    import g0_regime as g0

    Gs = C.make_csbm(n=400, d=6, lam=0.4, D=10, snr=1.0, rng=RNG)
    DEV = "cpu"
    CTX = g0.make_ctx(Gs, DEV)
    Ts, Qs = C.sample_membership(Gs, 100, RNG)

    def t_sparse_matches_dense():
        A = Gs.A.astype(np.float64)
        deg = np.clip(A.sum(1), 1, None)
        Pd = A / deg[:, None]
        Xd = torch.tensor(Gs.X, dtype=torch.float32)
        got = torch.sparse.mm(CTX["Pmean"], Xd).numpy()
        want = (Pd @ Gs.X).astype(np.float32)
        err = np.abs(got - want).max()
        assert err < 1e-3, f"sparse mm != dense mm, sai số {err:.2e}"
        return f"sparse mm khớp dense, sai số {err:.1e}"

    def t_ahat_symmetric():
        Ah = CTX["Ahat"].to_dense().numpy()
        err = np.abs(Ah - Ah.T).max()
        assert err < 1e-5, f"Â không đối xứng, sai số {err:.2e}"
        return f"Â đối xứng, sai số {err:.1e}"

    def mk(name, hid=8):
        return g0.build_torch_models()[name](Gs.d, hid)

    def t_forward_backward():
        msgs = []
        Xd, yd = CTX["X"], CTX["y"]
        for name in ["gcn", "sage", "fagcn", "mlp", "linear_sgd"]:
            net = mk(name)
            out = net(Xd, CTX)
            assert out.shape == (Gs.n,), f"{name}: shape {tuple(out.shape)}"
            assert torch.isfinite(out).all(), f"{name}: output có NaN/Inf"
            ((out[torch.tensor(Ts)] - yd[torch.tensor(Ts)]) ** 2).mean().backward()
            nog = [n for n, p in net.named_parameters()
                   if p.grad is None or not torch.isfinite(p.grad).all()]
            assert not nog, f"{name}: gradient hỏng ở {nog}"
            assert hasattr(net, "rep") and net.rep.shape[0] == Gs.n, \
                f"{name}: thiếu last-layer representation"
            msgs.append(name)
        return "forward+backward ok: " + ", ".join(msgs)

    def t_training_reduces_loss():
        msgs = []
        for name in ["gcn", "sage", "fagcn", "linear_sgd"]:
            r0 = g0.run_neural(Gs, Ts, Qs, name, 8, "mse", 1, 0.01, 5e-4,
                               1e-3, RNG, 0, DEV, 0, CTX)
            r1 = g0.run_neural(Gs, Ts, Qs, name, 8, "mse", 200, 0.01, 5e-4,
                               1e-3, RNG, 0, DEV, 0, CTX)
            assert r1["train_risk"] < r0["train_risk"], \
                f"{name}: huấn luyện không giảm loss ({r0['train_risk']:.4f} → {r1['train_risk']:.4f})"
            msgs.append(f"{name} {r0['train_risk']:.3f}→{r1['train_risk']:.3f}")
        return "; ".join(msgs)

    def t_deff_linear_equals_d():
        r = g0.run_neural(Gs, Ts, Qs, "linear_sgd", 8, "mse", 50, 0.01, 5e-4,
                          1e-6, RNG, 0, DEV, 0, CTX)
        err = abs(r["d_eff"] - Gs.d)
        assert err < 0.05, f"d_eff của linear = {r['d_eff']:.4f}, phải = d = {Gs.d}"
        return f"d_eff(linear_sgd) = {r['d_eff']:.4f} = d ✓ (neo để so với ridge)"

    def t_deff_ordering():
        vals = {}
        for hid in [4, 16, 48]:
            r = g0.run_neural(Gs, Ts, Qs, "gcn", hid, "mse", 100, 0.01, 5e-4,
                              1e-3, RNG, 0, DEV, 0, CTX)
            vals[hid] = r["d_eff"]
        assert vals[4] < vals[48], f"d_eff không tăng theo hidden: {vals}"
        return "d_eff theo hidden: " + ", ".join(f"{k}→{v:.2f}" for k, v in vals.items())

    def t_ce_loss():
        r = g0.run_neural(Gs, Ts, Qs, "gcn", 8, "ce", 100, 0.01, 5e-4, 1e-3,
                          RNG, 0, DEV, 0, CTX)
        assert np.isfinite(r["train_risk"]) and r["train_risk"] > 0
        return f"loss logistic ok (train_risk {r['train_risk']:.4f}, acc {r['train_acc']:.3f})"

    check("sparse mm khớp dense mm", t_sparse_matches_dense)
    check("Â đối xứng", t_ahat_symmetric)
    check("5 model: forward + backward + representation", t_forward_backward)
    check("huấn luyện thật sự giảm loss", t_training_reduces_loss)
    check("d_eff(linear_sgd) = d", t_deff_linear_equals_d)
    check("d_eff tăng theo hidden", t_deff_ordering)
    check("loss cross-entropy chạy", t_ce_loss)

# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print(f"KẾT QUẢ:  {len(OK)} PASS,  {len(BAD)} FAIL,  {len(SKIP)} SKIP")
if BAD:
    print("\nCÁC KIỂM TRA HỎNG — KHÔNG chạy lượt đầy đủ trước khi sửa:")
    for n, e in BAD:
        print(f"  - {n}\n      {e}")
    sys.exit(1)
if SKIP:
    print("\nBỏ qua:")
    for n, w in SKIP:
        print(f"  - {n}: {w}")
print("\nTất cả bất biến đều đúng. Chạy tiếp:")
print("    python run_all.py --preset smoke      # ~5 phút, kiểm đường ống")
print("    python run_all.py --preset full       # vài giờ, dữ liệu để kết luận")
