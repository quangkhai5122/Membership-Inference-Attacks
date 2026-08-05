"""
Gate G0 — Tái định vị regime.  ĐÂY LÀ GATE QUYẾT ĐỊNH CÂU CHUYỆN CỦA PAPER.

Claim cần kiểm (mục 4 của Route1_v4_review_response_and_roadmap.md):

  G0.A  Rò rỉ MIA của ridge/linear TĂNG ĐƠN ĐIỆU theo d/m, từ ~chance tại
        d/m ~ 0.01 lên AUC ~ 0.7 tại d/m ~ 0.5.  =>  E1 đo AUC ~ 0.50 vì
        d/m -> 0, KHÔNG phải vì Bayes alignment.

  G0.B  Alignment alpha_w GẦN NHƯ KHÔNG ĐỔI trên toàn sweep d/m.
        =>  Định lý 9(a) quy kết "linear ⇒ kênh fit tắt" cho alignment là
        KHÔNG NHẬN DẠNG ĐƯỢC: hai biến biến thiên cùng nhau trong lưới E1.

  G0.C  Sau khi khớp d_eff/m, khoảng cách rò rỉ linear vs GNN THU HẸP.
        =>  Định lý 9(b),(c) (architecture gating) bị confound bởi effective
        dimension.  Nếu khoảng cách VẪN CÒN sau khi khớp, architecture gating
        là hiệu ứng thật và phải giữ (nhưng phát biểu lại có control).

Thiết kế để G0.C có sức phân giải: quét ĐỘC LẬP hai trục dung lượng
  - linear:  d      in {4, 8, 16, 32, 64}
  - GNN:     hidden in {8, 16, 32, 64, 128}
để hai họ model PHỦ CHỒNG nhau trên trục d_eff/m. Không có phần phủ chồng thì
không thể tách architecture khỏi dimension.

d_eff = generalized leverage của last-layer representation (khuyến nghị §9.3 của
bản phản biện, và là đại lượng thu về đúng d cho model tuyến tính).

Ngữ nghĩa: (L) label-membership — đồ thị đầy đủ dùng cho message passing ở cả
train lẫn query; membership chỉ quyết định node nào vào supervised objective.
Query protocol đối xứng (quy tắc R1). Sampler uniform.

Chạy:  python g0_regime.py --preset full            # cần torch
       python g0_regime.py --preset full --no-torch # chỉ phần tuyến tính
"""

from __future__ import annotations

import argparse
import itertools
import os

import numpy as np

import common as C

# ---------------------------------------------------------------------------
# Phần tuyến tính — không cần torch
# ---------------------------------------------------------------------------


def run_ridge(g: C.Graph, T, Q, eta, rng, null_reps, label_noise=0.0):
    """
    label_noise: xác suất lật nhãn TRAIN. Đây là can thiệp phá confound của G0.B —
    nó hạ alignment alpha_w mà KHÔNG đụng tới d/m. Không có nó thì alpha_w và d/m
    biến thiên cùng nhau (đúng lỗi nhận dạng mà lưới E1 mắc phải) và ta lặp lại
    chính sai lầm mình đang phê phán.
    """
    Xt = g.propagated()
    y_train = g.y[T].astype(float).copy()
    if label_noise > 0:
        flip = rng.random(len(T)) < label_noise
        y_train[flip] *= -1.0
    fit = C.ridge_fit(Xt[T], y_train, eta)
    l_in = fit.r_in ** 2
    l_out = (g.y[Q] - Xt[Q] @ fit.w) ** 2
    alpha = float(fit.w @ g.mu / (np.linalg.norm(fit.w) * np.linalg.norm(g.mu) + 1e-300))
    rec = dict(model="ridge", family="linear", capacity=g.d,
               n_params=g.d, loss_type="mse", label_noise=label_noise,
               d_eff=C.leverage_from_features(Xt[T], eta),
               alpha_w=alpha, abs_alpha_w=abs(alpha),
               train_risk=float(l_in.mean()), test_risk=float(l_out.mean()),
               train_acc=float(np.mean(np.sign(Xt[T] @ fit.w) == y_train)),
               test_acc=float(np.mean(np.sign(Xt[Q] @ fit.w) == g.y[Q])),
               mean_leverage=float(fit.h.mean()))
    rec.update(C.metric_triple(-l_in, -l_out, rng, null_reps=null_reps))
    return rec


# ---------------------------------------------------------------------------
# Phần neural — torch thuần, dense/edge-list, không cần torch-geometric
# ---------------------------------------------------------------------------


def _edge_index(A: np.ndarray):
    src, dst = np.nonzero(A)
    return src.astype(np.int64), dst.astype(np.int64)


_MODEL_CACHE: dict | None = None


def build_torch_models():
    """Dựng một lần rồi cache: trước đây hàm này bị gọi lại cho MỖI lượt huấn
    luyện (20160 lần ở preset full), mỗi lần định nghĩa lại 5 class."""
    global _MODEL_CACHE
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE
    _MODEL_CACHE = _build_torch_models_impl()
    return _MODEL_CACHE


def _build_torch_models_impl():
    import torch
    import torch.nn as nn

    class GCN(nn.Module):
        """Â = D~^{-1/2}(A+I)D~^{-1/2}; hai lớp."""

        def __init__(self, d, hid, nclass=1):
            super().__init__()
            self.l1, self.l2 = nn.Linear(d, hid), nn.Linear(hid, nclass)

        def forward(self, X, ctx):
            H = torch.relu(torch.sparse.mm(ctx["Ahat"], self.l1(X)))
            self.rep = H
            return self.l2(torch.sparse.mm(ctx["Ahat"], H)).squeeze(-1)

    class SAGE(nn.Module):
        """h' = relu(W_self h + W_nbr mean_{j~i} h_j)."""

        def __init__(self, d, hid, nclass=1):
            super().__init__()
            self.s1, self.n1 = nn.Linear(d, hid), nn.Linear(d, hid, bias=False)
            self.s2, self.n2 = nn.Linear(hid, nclass), nn.Linear(hid, nclass, bias=False)

        def forward(self, X, ctx):
            P = ctx["Pmean"]
            H = torch.relu(self.s1(X) + self.n1(torch.sparse.mm(P, X)))
            self.rep = H
            return (self.s2(H) + self.n2(torch.sparse.mm(P, H))).squeeze(-1)

    class FAGCN(nn.Module):
        """
        Cổng cạnh có dấu kiểu FAGCN: alpha_ij = tanh(g1^T h_i + g2^T h_j),
        h'_i = eps*h0_i + sum_{j~i} alpha_ij h_j / sqrt(d_i d_j).
        Cho phép trọng số ÂM nên xử lý được heterophily — đây là lý do E11 thấy
        nó bền nhất; ta giữ đúng cơ chế đó.
        """

        def __init__(self, d, hid, nclass=1, eps=0.3, layers=2):
            super().__init__()
            self.inp = nn.Linear(d, hid)
            self.g1 = nn.ModuleList(nn.Linear(hid, 1, bias=False) for _ in range(layers))
            self.g2 = nn.ModuleList(nn.Linear(hid, 1, bias=False) for _ in range(layers))
            self.out = nn.Linear(hid, nclass)
            self.eps, self.layers = eps, layers

        def forward(self, X, ctx):
            import torch
            src, dst, norm, n = ctx["src"], ctx["dst"], ctx["enorm"], X.shape[0]
            H0 = torch.relu(self.inp(X))
            H = H0
            for k in range(self.layers):
                a = self.g1[k](H).squeeze(-1)
                b = self.g2[k](H).squeeze(-1)
                alpha = torch.tanh(a[src] + b[dst]) * norm
                agg = torch.zeros_like(H).index_add(0, src, alpha.unsqueeze(-1) * H[dst])
                H = self.eps * H0 + agg
            self.rep = H
            return self.out(H).squeeze(-1)

    class MLP(nn.Module):
        """Control không dùng đồ thị — tách 'phi tuyến' khỏi 'message passing'."""

        def __init__(self, d, hid, nclass=1):
            super().__init__()
            self.l1, self.l2 = nn.Linear(d, hid), nn.Linear(hid, nclass)

        def forward(self, X, ctx):
            H = torch.relu(self.l1(X))
            self.rep = H
            return self.l2(H).squeeze(-1)

    class LinearSGC(nn.Module):
        """
        Tuyến tính trên đặc trưng lan truyền, huấn luyện bằng SGD — đây là
        `linear_ce` của E11. Representation cuối CHÍNH LÀ X~, nên d_eff = d và
        nó là điểm neo để so với ridge dạng đóng.
        """

        def __init__(self, d, hid=0, nclass=1):
            super().__init__()
            self.out = nn.Linear(d, nclass)

        def forward(self, X, ctx):
            H = torch.sparse.mm(ctx["Pmean"], X)
            self.rep = H
            return self.out(H).squeeze(-1)

    return {"gcn": GCN, "sage": SAGE, "fagcn": FAGCN, "mlp": MLP,
            "linear_sgd": LinearSGC}


def make_ctx(g: C.Graph, device):
    """
    Dựng ngữ cảnh đồ thị MỘT LẦN cho mỗi graph và tái dùng cho mọi model/hidden.

    Dùng sparse COO chứ không dense: với dense, mỗi epoch GCN tốn O(n^2 * hid)
    (~1.2 GFLOP ở n=3000, hid=64) và toàn bộ lưới full sẽ mất khoảng 35 giờ.
    Sparse đưa về O(|E| * hid), nhanh hơn hai bậc độ lớn.
    """
    import torch

    n = g.n
    deg = g.A.sum(1).astype(np.float64)
    src, dst = _edge_index(g.A)

    # Â = D~^{-1/2}(A+I)D~^{-1/2}, kể cả self-loop
    s2 = np.concatenate([src, np.arange(n)])
    d2 = np.concatenate([dst, np.arange(n)])
    dt = deg + 1.0
    dinv = 1.0 / np.sqrt(np.clip(dt, 1e-12, None))
    vhat = dinv[s2] * dinv[d2]

    # P mean-agg, không self-loop
    dsafe = np.clip(deg, 1.0, None)
    vmean = 1.0 / dsafe[src]

    def sp(rows, cols, vals):
        i = torch.tensor(np.stack([rows, cols]), dtype=torch.long, device=device)
        v = torch.tensor(vals, dtype=torch.float32, device=device)
        return torch.sparse_coo_tensor(i, v, (n, n)).coalesce()

    enorm = 1.0 / np.sqrt(dsafe[src] * dsafe[dst])
    return {"Ahat": sp(s2, d2, vhat), "Pmean": sp(src, dst, vmean),
            "src": torch.tensor(src, dtype=torch.long, device=device),
            "dst": torch.tensor(dst, dtype=torch.long, device=device),
            "enorm": torch.tensor(enorm, dtype=torch.float32, device=device),
            "X": torch.tensor(g.X, dtype=torch.float32, device=device),
            "y": torch.tensor(g.y, dtype=torch.float32, device=device)}


def run_neural(g, T, Q, name, hid, loss_type, epochs, lr, wd, eta, rng,
               null_reps, device, seed, ctx):
    import torch

    torch.manual_seed(seed)
    Model = build_torch_models()[name]
    net = Model(g.d, hid).to(device)
    X = ctx["X"]
    y = ctx["y"]
    Ti = torch.tensor(np.asarray(T), dtype=torch.long, device=device)
    Qi = torch.tensor(np.asarray(Q), dtype=torch.long, device=device)

    def loss_fn(out, tgt):
        if loss_type == "mse":
            return (out - tgt) ** 2
        return torch.nn.functional.softplus(-out * tgt)  # logistic trên nhãn ±1

    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    net.train()
    for _ in range(epochs):
        opt.zero_grad()
        out = net(X, ctx)
        loss_fn(out[Ti], y[Ti]).mean().backward()
        opt.step()

    net.eval()
    with torch.no_grad():
        out = net(X, ctx)
        li = loss_fn(out[Ti], y[Ti]).cpu().numpy()
        lo = loss_fn(out[Qi], y[Qi]).cpu().numpy()
        rep = net.rep.detach().cpu().numpy().astype(np.float64)
        pred = torch.sign(out).cpu().numpy()

    fam = {"mlp": "nograph", "linear_sgd": "linear"}.get(name, "neural")
    rec = dict(model=name, family=fam,
               capacity=hid, loss_type=loss_type, label_noise=0.0,
               n_params=int(sum(p.numel() for p in net.parameters())),
               d_eff=C.leverage_from_features(rep[np.asarray(T)], eta),
               alpha_w=float("nan"), abs_alpha_w=float("nan"),
               train_risk=float(li.mean()), test_risk=float(lo.mean()),
               train_acc=float(np.mean(pred[np.asarray(T)] == g.y[T])),
               test_acc=float(np.mean(pred[np.asarray(Q)] == g.y[Q])),
               mean_leverage=float("nan"))
    rec.update(C.metric_triple(-li, -lo, rng, null_reps=null_reps))
    return rec


# ---------------------------------------------------------------------------

PRESETS = {
    "smoke": dict(n=1200, reps=3, lams=[0.0, 0.4], Ds=[8], snr=1.0,
                  dms=[0.02, 0.3], lin_ds=[8, 32], hiddens=[16, 64],
                  losses=["mse"], epochs=200, null_reps=0,
                  label_noises=[0.0, 0.25],
                  neural=["gcn", "sage", "fagcn", "mlp", "linear_sgd"]),
    # medium: đủ để ra phán quyết G0.A/G0.B/G0.C, chạy được trong ~1-2 giờ CPU
    "medium": dict(n=2000, reps=10, lams=[0.0, 0.4], Ds=[8, 32], snr=1.0,
                   dms=[0.01, 0.05, 0.15, 0.3, 0.6],
                   lin_ds=[4, 8, 16, 32, 64], hiddens=[8, 24, 64],
                   losses=["mse"], epochs=250, null_reps=10,
                   label_noises=[0.0, 0.15, 0.3],
                   neural=["gcn", "sage", "fagcn", "mlp", "linear_sgd"]),
    "full": dict(n=3000, reps=12, lams=[-0.4, 0.0, 0.4], Ds=[8, 32], snr=1.0,
                 dms=[0.01, 0.03, 0.08, 0.15, 0.3, 0.5, 0.8],
                 lin_ds=[4, 8, 16, 32, 64], hiddens=[8, 16, 32, 64, 128],
                 losses=["mse", "ce"], epochs=300, null_reps=20,
                 label_noises=[0.0, 0.1, 0.2, 0.35],
                 neural=["gcn", "sage", "fagcn", "mlp", "linear_sgd"]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="full", choices=list(PRESETS))
    ap.add_argument("--seed", type=int, default=20260734)
    ap.add_argument("--eta", type=float, default=1e-3)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--no-torch", action="store_true", help="bỏ phần GNN")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--reps", type=int, default=0, help="ghi đè số replica")
    ap.add_argument("--epochs", type=int, default=0, help="ghi đè số epoch")
    ap.add_argument("--resume", action="store_true",
                    help="bỏ qua cell đã có trong CSV, chạy tiếp phần còn thiếu")
    ap.add_argument("--calibrate", type=int, default=0, metavar="N",
                    help="đo N lượt huấn luyện thật rồi ngoại suy tổng thời gian và THOÁT")
    ap.add_argument("--out", default="results/verification")
    a = ap.parse_args()

    cfg = dict(PRESETS[a.preset])
    if a.reps:
        cfg["reps"] = a.reps
    if a.epochs:
        cfg["epochs"] = a.epochs
    use_torch = not a.no_torch
    device = "cpu"
    if use_torch:
        try:
            import torch
            device = a.device if a.device != "auto" else (
                "cuda" if torch.cuda.is_available() else "cpu")
            print(f"  torch {torch.__version__} trên {device}")
        except ImportError:
            print("  !! không tìm thấy torch — chỉ chạy phần tuyến tính")
            use_torch = False

    rng = np.random.default_rng(a.seed)
    cells = list(itertools.product(cfg["lams"], cfg["Ds"], cfg["dms"]))

    # ---- đếm CHÍNH XÁC số lượt chạy sau khi áp mọi guard ----
    # runs_per_dm cũng dùng để nhảy đúng số bước khi resume bỏ qua một cell.
    runs_per_dm: dict[float, int] = {}
    n_lin = n_train = 0
    for dm in cfg["dms"]:
        lin = neu = 0
        for dd in cfg["lin_ds"]:
            m = int(round(dd / dm))
            if not (m < dd + 5 or 2 * m > cfg["n"] * 0.9):
                lin += len(cfg["label_noises"])
        if use_torch:
            for hid in cfg["hiddens"]:
                m = int(round(hid / dm))
                if not (m < 10 or 2 * m > cfg["n"] * 0.9):
                    neu += len(cfg["neural"]) * len(cfg["losses"])
        runs_per_dm[dm] = lin + neu
        n_lin += lin * len(cfg["lams"]) * len(cfg["Ds"])
        n_train += neu * len(cfg["lams"]) * len(cfg["Ds"])
    n_lin *= cfg["reps"]
    n_train *= cfg["reps"]
    print(f"  {len(cells)} cell × {cfg['reps']} replica = {len(cells)*cfg['reps']} cell-replica")
    print(f"  {n_lin} lượt ridge + {n_train} lượt huấn luyện neural "
          f"× {cfg['epochs']} epoch")

    od = C.out_dir("G0", a.out)
    csv_path = os.path.join(od, "regime_sweep.csv")

    # ---- chế độ đo thời gian: chạy thật vài lượt rồi ngoại suy ----
    if a.calibrate and not use_torch:
        print("  --calibrate chỉ có ý nghĩa cho phần neural; với --no-torch thì "
              "G0 chỉ mất vài phút. Bỏ qua và chạy bình thường.")
    if a.calibrate and use_torch:
        import time as _t
        gcal = C.make_csbm(n=cfg["n"], d=cfg["lin_ds"][1], lam=cfg["lams"][-1],
                           D=cfg["Ds"][-1], snr=cfg["snr"], rng=rng)
        ctxc = make_ctx(gcal, device)
        Tc, Qc = C.sample_membership(gcal, 300, rng, sampler="uniform")
        combos = [(nm, h) for h in cfg["hiddens"] for nm in cfg["neural"]]
        times = []
        print(f"\n  đo {a.calibrate} lượt huấn luyện thật ({cfg['epochs']} epoch)...")
        for i in range(a.calibrate):
            nm, h = combos[i % len(combos)]
            t0 = _t.time()
            run_neural(gcal, Tc, Qc, nm, h, cfg["losses"][0], cfg["epochs"],
                       a.lr, a.weight_decay, a.eta, rng, 0, device,
                       a.seed + i, ctxc)
            times.append(_t.time() - t0)
            print(f"    {nm:<11} hid={h:<4} {times[-1]:6.2f}s")
        med = float(np.median(times))
        print(f"\n  trung vị {med:.2f}s/lượt (thấp nhất {min(times):.2f}, "
              f"cao nhất {max(times):.2f})")
        print(f"  => {n_train} lượt neural ≈ **{n_train*med/3600:.1f} giờ**"
              f" (+ ~{n_lin*0.04/60:.0f} phút phần tuyến tính)")
        print("\n  Quá lâu? Giảm bằng một trong các cách sau:")
        print(f"    python g0_regime.py --preset medium            # ~{2400*med/3600:.1f} giờ")
        print("    python g0_regime.py --preset full --reps 6      # nửa thời gian")
        print("    python g0_regime.py --preset full --epochs 150  # nửa thời gian")
        return

    csv = C.IncrementalCSV(csv_path, resume=a.resume)
    KEY = ("lam", "D", "d_over_m_nominal", "replica")
    done = csv.done_keys(KEY)
    if done:
        print(f"  [resume] bỏ qua {len(done)} cell-replica đã xong")

    # Tiến độ tính theo LƯỢT MODEL, không theo cell: một cell-replica ở preset full
    # tốn ~1 phút, nên thanh theo cell gần như đứng yên.
    pr = C.Progress(n_lin + n_train, "G0", unit="run")

    for lam, D, dm in cells:
        for rep in range(cfg["reps"]):
            rows = []
            if (round(lam, 10), round(D, 10), round(dm, 10), rep) in done:
                # nhảy đúng số lượt mà cell này lẽ ra đóng góp, nếu không thanh
                # tiến độ sẽ không bao giờ chạm 100% khi resume.
                # Lưu ý: bỏ qua cell làm lệch chuỗi rng so với lượt chạy liền mạch,
                # nên kết quả resume hợp lệ về thống kê nhưng không bit-identical.
                pr.step(runs_per_dm.get(dm, 1))
                continue
            base = dict(n=cfg["n"], lam=lam, D=D, snr=cfg["snr"],
                        d_over_m_nominal=dm, replica=rep)

            # --- họ tuyến tính dạng đóng: quét d và label_noise (chỉ MSE) ---
            for dd in cfg["lin_ds"]:
                m = int(round(dd / dm))
                if m < dd + 5 or 2 * m > cfg["n"] * 0.9:
                    continue
                g = C.make_csbm(n=cfg["n"], d=dd, lam=lam, D=D,
                                snr=cfg["snr"], rng=rng)
                T, Q = C.sample_membership(g, m, rng, sampler="uniform")
                for ln in cfg["label_noises"]:
                    r = run_ridge(g, T, Q, a.eta, rng, cfg["null_reps"],
                                  label_noise=ln)
                    r.update(base)
                    r.update(d=dd, m=m, d_over_m=dd / m,
                             d_eff_over_m=r["d_eff"] / m)
                    rows.append(r)
                    pr.step(1, cell=f"λ{lam:+.1f}/D{D}/dm{dm:g}", model=f"ridge d={dd}")

            if not use_torch:
                csv.append(rows)
                continue

            # --- họ neural: MỘT đồ thị + MỘT ctx cho mọi hidden/model/loss ---
            # Đồ thị chỉ phụ thuộc (n, d_fixed, lam, D, snr); chỉ m đổi theo hidden,
            # mà m chỉ ảnh hưởng tới sampler. Dựng lại đồ thị và ctx cho từng model
            # là lãng phí O(n^2) lặp lại hàng nghìn lần.
            d_fixed = cfg["lin_ds"][1] if len(cfg["lin_ds"]) > 1 else cfg["lin_ds"][0]
            g = C.make_csbm(n=cfg["n"], d=d_fixed, lam=lam, D=D,
                            snr=cfg["snr"], rng=rng)
            ctx = make_ctx(g, device)
            for hid in cfg["hiddens"]:
                m = int(round(hid / dm))  # neo m theo hidden để phủ trục d_eff/m
                if m < 10 or 2 * m > cfg["n"] * 0.9:
                    continue
                T, Q = C.sample_membership(g, m, rng, sampler="uniform")
                for loss_type in cfg["losses"]:
                    for name in cfg["neural"]:
                        try:
                            r = run_neural(g, T, Q, name, hid, loss_type,
                                           cfg["epochs"], a.lr, a.weight_decay,
                                           a.eta, rng, cfg["null_reps"], device,
                                           a.seed + rep, ctx)
                        except Exception as e:  # không để một cell làm hỏng cả run
                            print(f"    [bỏ qua] {name} hid={hid} m={m}: {e}")
                            pr.step(1)
                            continue
                        r.update(base)
                        r.update(d=d_fixed, m=m, d_over_m=d_fixed / m,
                                 d_eff_over_m=r["d_eff"] / m)
                        rows.append(r)
                        pr.step(1, cell=f"λ{lam:+.1f}/D{D}/dm{dm:g}",
                                model=f"{name} h={hid}")
            del ctx
            # CHECKPOINT sau mỗi cell-replica: một lượt 8 giờ bị ngắt ở giờ thứ 7
            # trước đây mất trắng vì CSV chỉ được ghi ở cuối main().
            csv.append(rows)

    pr.close()
    print(f"  -> {csv_path}  ({csv.n} hàng)")
    C.write_meta(os.path.join(od, "meta.json"), gate="G0", preset=a.preset,
                 seed=a.seed, eta=a.eta, lr=a.lr, weight_decay=a.weight_decay,
                 torch=use_torch, device=device, config=cfg,
                 n_rows=csv.n, n_ridge_runs=n_lin, n_neural_runs=n_train)


if __name__ == "__main__":
    main()
