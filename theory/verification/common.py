"""
common.py — nền dùng chung cho bộ kiểm chứng G0–G3 + T3.

Độc lập hoàn toàn với source/route1_csbm: chỉ numpy/scipy/sklearn.
Mục tiêu là một đường kiểm chứng thứ hai, không kế thừa giả định nào của pipeline chính.

Quy ước ký hiệu (khớp Route1_v4_review_response_and_roadmap.md):
    n     số node                      d      chiều feature
    lam   affinity CSBM in [-1,1]      D      bậc trung bình
    snr   ||mu||/sigma                 P      toán tử lan truyền (mean-agg, no self-loop)
    G     = P P^T  (Gram lan truyền)   V_v    = G_vv
    S_v   = (P y)_v                    Psi_v  = S_v y_v sqrt(D) snr   (mean-agg, V_v ~ 1/D)
    h_vv  leverage ridge               q_v    = G_vv - g_vT G_T^+ g_Tv  (phần bù Schur)
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from typing import Iterable, Sequence

import numpy as np


def force_utf8_stdio() -> None:
    """
    Ép stdout/stderr sang UTF-8.

    Trên Windows, console mặc định là cp1252 và — quan trọng hơn — khi stdout bị
    subprocess pipe, Python dùng locale encoding chứ không phải UTF-8. Mọi log của
    bộ này là tiếng Việt, nên ký tự như 'đ' (\\u0111) ném UnicodeEncodeError và
    giết cả tiến trình giữa chừng. Đây là lỗi hạ tầng, không phải lỗi khoa học,
    nhưng nó làm mất trắng cả lượt chạy nên phải chặn ngay tại import.

    errors="replace" để một ký tự lạ không bao giờ làm hỏng một lượt chạy dài.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass  # stream đã bị thay bằng thứ không phải TextIOWrapper


force_utf8_stdio()

# ----------------------------------------------------------------------------
# 1. Sinh CSBM
# ----------------------------------------------------------------------------


@dataclass
class Graph:
    """Một realization CSBM. Chỉ giữ những gì các gate cần."""

    y: np.ndarray  # (n,) in {-1,+1}
    A: np.ndarray  # (n,n) bool, đối xứng, không self-loop
    X: np.ndarray  # (n,d)
    P: np.ndarray  # (n,n) mean-agg row-normalized
    keep: np.ndarray  # (n,) bool — node có bậc > 0
    mu: np.ndarray  # (d,)
    lam: float
    D_target: float
    snr: float
    sigma: float

    # dẫn xuất, cache lười
    _G: np.ndarray | None = field(default=None, repr=False, compare=False)
    _Xt: np.ndarray | None = field(default=None, repr=False, compare=False)

    @property
    def n(self) -> int:
        return len(self.y)

    @property
    def d(self) -> int:
        return self.X.shape[1]

    @property
    def G(self) -> np.ndarray:
        """Gram lan truyền G = P P^T. O(n^2) bộ nhớ — chỉ gọi khi cần."""
        if self._G is None:
            self._G = self.P @ self.P.T
        return self._G

    def degrees(self) -> np.ndarray:
        return self.A.sum(1)

    def propagated(self) -> np.ndarray:
        """X~ = P X. Cache: đây là matmul dense (n,n)@(n,d), ~30ms ở n=3000,
        và trước đây bị gọi lại cho mỗi mức label_noise trên cùng một đồ thị."""
        if self._Xt is None:
            self._Xt = self.P @ self.X
        return self._Xt

    def signal(self) -> np.ndarray:
        """S = P y."""
        return self.P @ self.y

    def V(self) -> np.ndarray:
        """V_v = G_vv = sum_j P_vj^2. Tính trực tiếp, không dựng G."""
        return np.einsum("ij,ij->i", self.P, self.P)

    def psi(self) -> np.ndarray:
        """Psi_v = H_v * snr / sqrt(V_v), với H_v = S_v y_v."""
        V = self.V()
        H = self.signal() * self.y
        out = np.zeros(self.n)
        ok = V > 0
        out[ok] = H[ok] * self.snr / np.sqrt(V[ok])
        return out


def _bernoulli_block(pmat_row_fn, n: int, rng: np.random.Generator,
                     block: int = 512) -> np.ndarray:
    """Sinh ma trận kề đối xứng theo khối hàng để giới hạn bộ nhớ."""
    A = np.zeros((n, n), dtype=bool)
    for start in range(0, n, block):
        stop = min(start + block, n)
        pr = pmat_row_fn(start, stop)  # (stop-start, n)
        draw = rng.random((stop - start, n)) < pr
        A[start:stop] = draw
    # đối xứng hoá bằng tam giác trên, bỏ self-loop
    A = np.triu(A, 1)
    return A | A.T


def make_csbm(n: int, d: int, lam: float, D: float, snr: float,
              rng: np.random.Generator, sigma: float = 1.0,
              signal_dim: int = 1) -> Graph:
    """
    CSBM cân bằng:
        y_i ~ Unif{-1,+1}
        x_i = y_i mu + sigma xi_i,  xi_i ~ N(0, I_d)
        p = (D/n)(1+lam)  (cùng lớp),  q = (D/n)(1-lam)  (khác lớp)

    signal_dim: số toạ độ mà mu trải trên (giữ ||mu|| = snr*sigma bất kể d).
                Mặc định 1 để khớp mô phỏng trong báo cáo v4.
    """
    if not (-1.0 <= lam <= 1.0):
        raise ValueError(f"lam phải trong [-1,1], nhận {lam}")
    p = D / n * (1.0 + lam)
    q = D / n * (1.0 - lam)
    if not (0.0 <= p <= 1.0 and 0.0 <= q <= 1.0):
        raise ValueError(f"p={p:.4g}, q={q:.4g} ngoài [0,1]; giảm D hoặc tăng n")

    y = rng.choice(np.array([-1, 1]), size=n)

    def row_fn(start, stop):
        same = y[start:stop, None] == y[None, :]
        return np.where(same, p, q)

    A = _bernoulli_block(row_fn, n, rng)

    deg = A.sum(1)
    keep = deg > 0
    P = np.zeros((n, n))
    P[keep] = A[keep].astype(np.float64) / deg[keep][:, None]

    mu = np.zeros(d)
    k = min(signal_dim, d)
    mu[:k] = snr * sigma / np.sqrt(k)
    X = y[:, None] * mu[None, :] + sigma * rng.standard_normal((n, d))

    return Graph(y=y, A=A, X=X, P=P, keep=keep, mu=mu,
                 lam=lam, D_target=D, snr=snr, sigma=sigma)


# ----------------------------------------------------------------------------
# 2. Membership sampler
# ----------------------------------------------------------------------------


def sample_membership(g: Graph, m: int, rng: np.random.Generator,
                      sampler: str = "uniform",
                      bias_strength: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    """
    Trả về (T, Q): chỉ số train và chỉ số query non-member, rời nhau,
    cả hai đều là node có bậc > 0. |T| = m, |Q| = min(m, còn lại).

    sampler:
        uniform        — fixed-size ngẫu nhiên đều (trục (U))
        degree_biased  — propensity ∝ deg^bias_strength (trục (B))
        profile_biased — propensity ∝ exp(bias_strength * Psi_v)
    """
    idx = np.where(g.keep)[0]
    if len(idx) < 2 * m:
        raise ValueError(f"không đủ node bậc dương: cần {2*m}, có {len(idx)}")

    if sampler == "uniform":
        w = np.ones(len(idx))
    elif sampler == "degree_biased":
        w = g.degrees()[idx].astype(float) ** bias_strength
    elif sampler == "profile_biased":
        z = g.psi()[idx]
        z = (z - z.mean()) / (z.std() + 1e-12)
        w = np.exp(bias_strength * z)
    else:
        raise ValueError(f"sampler không hỗ trợ: {sampler}")

    # Gumbel-top-k cho lấy mẫu fixed-size không hoàn lại theo trọng số
    gumbel = rng.gumbel(size=len(idx))
    key = np.log(w + 1e-300) + gumbel
    order = np.argsort(-key)
    T = idx[order[:m]]
    rest = idx[order[m:]]
    rng.shuffle(rest)
    Q = rest[: min(m, len(rest))]
    return T, Q


# ----------------------------------------------------------------------------
# 3. Metric — tách bạch AUC / threshold advantage / balanced accuracy
# ----------------------------------------------------------------------------


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """AUC theo thống kê hạng Mann–Whitney. Score cao ⇒ dự đoán member."""
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    n1, n0 = len(pos), len(neg)
    if n1 == 0 or n0 == 0:
        return float("nan")
    s = np.concatenate([pos, neg])
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), float)
    sorted_s = s[order]
    i = 0
    while i < len(s):  # xử lý ties bằng hạng trung bình
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def ks_advantage(pos: np.ndarray, neg: np.ndarray) -> float:
    """
    Threshold advantage = sup_t |TPR(t) - FPR(t)| = KS(P_1, P_0).
    Bằng TV khi score có monotone likelihood ratio; nói chung là cận dưới của TV.
    Chance = 0.
    """
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    grid = np.unique(np.concatenate([pos, neg]))
    tpr = np.searchsorted(np.sort(pos), grid, side="right") / len(pos)
    fpr = np.searchsorted(np.sort(neg), grid, side="right") / len(neg)
    return float(np.max(np.abs(tpr - fpr)))


def metric_triple(pos: np.ndarray, neg: np.ndarray,
                  rng: np.random.Generator | None = None,
                  null_reps: int = 0) -> dict:
    """
    Ba metric cạnh nhau + hiệu chỉnh null. Đây là hiện thực của Gate G1.

        auc          chance 0.5
        ks_adv       chance 0    (= TV nếu LR đơn điệu)
        bal_acc      chance 0.5  (= (1 + ks_adv)/2)
        ks_adv_null  kỳ vọng của ks_adv dưới hoán vị nhãn membership
        ks_adv_corr  ks_adv - ks_adv_null  (hiệu chỉnh bias mẫu hữu hạn)
    """
    a = auc(pos, neg)
    k = ks_advantage(pos, neg)
    out = {"auc": a, "ks_adv": k, "bal_acc": 0.5 * (1.0 + k),
           "n_pos": len(pos), "n_neg": len(neg)}
    if null_reps > 0 and rng is not None:
        allv = np.concatenate([pos, neg])
        nulls = []
        for _ in range(null_reps):
            perm = rng.permutation(len(allv))
            nulls.append(ks_advantage(allv[perm[:len(pos)]], allv[perm[len(pos):]]))
        out["ks_adv_null"] = float(np.mean(nulls))
        out["ks_adv_corr"] = k - out["ks_adv_null"]
    return out


# ----------------------------------------------------------------------------
# 4. Ridge: fit, leverage, LOO exact, swap-one exact
# ----------------------------------------------------------------------------


@dataclass
class RidgeFit:
    w: np.ndarray
    M: np.ndarray  # (X_T^T X_T + eta I)^{-1}
    h: np.ndarray  # leverage h_vv cho v in T
    r_in: np.ndarray  # residual in-sample
    r_out: np.ndarray  # residual LOO exact = r_in / (1 - h)
    eta: float


def ridge_fit(Xt: np.ndarray, yt: np.ndarray, eta: float) -> RidgeFit:
    d = Xt.shape[1]
    A = Xt.T @ Xt + eta * np.eye(d)
    M = np.linalg.inv(A)
    w = M @ (Xt.T @ yt)
    h = np.einsum("ij,jk,ik->i", Xt, M, Xt)
    r_in = yt - Xt @ w
    denom = np.clip(1.0 - h, 1e-12, None)
    return RidgeFit(w=w, M=M, h=h, r_in=r_in, r_out=r_in / denom, eta=eta)


def loo_loss_gap(fit: RidgeFit) -> np.ndarray:
    """Bổ đề 7.0 exact: l_out - l_in = (r_out)^2 h (2 - h)."""
    return fit.r_out ** 2 * fit.h * (2.0 - fit.h)


def swap_one_gap(Xt: np.ndarray, yt: np.ndarray, Xq: np.ndarray, yq: np.ndarray,
                 eta: float, pairs: Sequence[tuple[int, int]]) -> np.ndarray:
    """
    Estimand "swap-one": bỏ member v khỏi T, thêm non-member u vào để giữ |T| = m.
    Trả về l_v(model không có v) - l_v(model có v) cho từng cặp (v, u).
    Cập nhật rank-2 chính xác qua Woodbury; không train lại.
    """
    d = Xt.shape[1]
    A = Xt.T @ Xt + eta * np.eye(d)
    M = np.linalg.inv(A)
    b = Xt.T @ yt
    out = np.empty(len(pairs))
    for k, (v, u) in enumerate(pairs):
        xv, xu = Xt[v], Xq[u]
        # A' = A - xv xv^T + xu xu^T ; cập nhật hai bước Sherman–Morrison
        Mv = M - np.outer(M @ xv, xv @ M) / (float(xv @ M @ xv) - 1.0)
        Mu = Mv - np.outer(Mv @ xu, xu @ Mv) / (1.0 + float(xu @ Mv @ xu))
        b2 = b - yt[v] * xv + yq[u] * xu
        w2 = Mu @ b2
        w1 = M @ b
        out[k] = (yt[v] - float(xv @ w2)) ** 2 - (yt[v] - float(xv @ w1)) ** 2
    return out


def schur_qv(G: np.ndarray, T: np.ndarray, V: np.ndarray,
             rcond: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """
    Phần bù Schur theo đề xuất phản biện §8.2, tính cho MỌI node:

        q_v          = G_vv - g_vT G_T^+ g_Tv
        gnorm_v      = || g_vT ||_{G_T^+} = sqrt(g_vT G_T^+ g_Tv)

    q_v là phương sai điều kiện của nhiễu lan truyền tại v khi đã biết nhiễu
    lan truyền trên toàn bộ hàng train. Với v in T thì q_v = 0 về mặt lý thuyết;
    ta vẫn tính để kiểm tra sai số số học.
    """
    GT = G[np.ix_(T, T)]
    GTinv = np.linalg.pinv(GT, rcond=rcond, hermitian=True)
    gvT = G[:, T]  # (n, m)
    proj = np.einsum("ij,jk,ik->i", gvT, GTinv, gvT)
    proj = np.clip(proj, 0.0, None)
    q = np.clip(V - proj, 0.0, None)
    return q, np.sqrt(proj)


def schur_qv_matched(G: np.ndarray, T: np.ndarray, Q: np.ndarray, V: np.ndarray,
                     rng: np.random.Generator, jitter: float = 1e-9
                     ) -> tuple[dict[int, float], dict[int, float]]:
    """
    Phần bù Schur ĐÃ KHỚP KÍCH THƯỚC — bản dùng được cho MIA.

    Vấn đề với schur_qv thô: với v in T thì q_v = 0 hệt nhau (v nằm trong chính
    tập điều kiện), còn với v ngoài T thì tập điều kiện có m phần tử. Chênh lệch
    kích thước tập điều kiện tự nó tạo ra chênh lệch có hệ thống giữa hai nhóm —
    đúng loại protocol artifact mà Mệnh đề 2 cảnh báo. Nếu dùng bản thô làm
    feature tấn công thì "rò rỉ" đo được là artifact, không phải cơ chế.

    Bản này điều kiện trên ĐÚNG m-1 hàng train cho cả hai nhóm:
        v in T   : tập điều kiện = T \\ {v}      -> dùng đồng nhất thức
                   q_v = 1 / (G_T^{-1})_{vv}
        v in Q   : tập điều kiện = T \\ {u}, u ngẫu nhiên cố định
                   q_v = G_vv - g_vT' G_T'^{-1} g_T'v

    Trả về (q, gnorm) dưới dạng dict index -> giá trị, cho các node trong T ∪ Q.
    """
    m = len(T)
    GT = G[np.ix_(T, T)] + jitter * np.eye(m)
    GTinv = np.linalg.inv(GT)

    q: dict[int, float] = {}
    gn: dict[int, float] = {}

    # member: đồng nhất thức phần bù Schur cho phần tử đường chéo của nghịch đảo
    diag_inv = np.clip(np.diag(GTinv), 1e-300, None)
    for i, v in enumerate(T):
        qv = 1.0 / diag_inv[i]
        q[int(v)] = float(max(qv, 0.0))
        gn[int(v)] = float(np.sqrt(max(V[v] - qv, 0.0)))

    # non-member: bỏ một hàng train ngẫu nhiên để tập điều kiện cũng có m-1 phần tử
    drop = int(rng.integers(0, m))
    Tp = np.delete(T, drop)
    GTp = G[np.ix_(Tp, Tp)] + jitter * np.eye(m - 1)
    GTpinv = np.linalg.inv(GTp)
    gvT = G[np.ix_(Q, Tp)]
    proj = np.clip(np.einsum("ij,jk,ik->i", gvT, GTpinv, gvT), 0.0, None)
    for i, v in enumerate(Q):
        q[int(v)] = float(max(V[v] - proj[i], 0.0))
        gn[int(v)] = float(np.sqrt(proj[i]))
    return q, gn


def leverage_from_features(Phi: np.ndarray, eta: float) -> float:
    """
    Effective dimension theo generalized leverage của last-layer representation:
        d_eff = tr( Phi (Phi^T Phi + eta I)^{-1} Phi^T ).
    Với model tuyến tính (Phi = X~_T) và eta -> 0 thì d_eff -> d. Đây là proxy
    được khuyến nghị ở §9.3 của bản phản biện.
    """
    p = Phi.shape[1]
    A = Phi.T @ Phi + eta * np.eye(p)
    S = np.linalg.solve(A, Phi.T @ Phi)
    return float(np.trace(S))


# ----------------------------------------------------------------------------
# 5. Bootstrap ở mức graph replica (E8: KHÔNG bootstrap theo node)
# ----------------------------------------------------------------------------


def replica_ci(values: Iterable[float], level: float = 0.95,
               reps: int = 2000, rng: np.random.Generator | None = None
               ) -> tuple[float, float, float]:
    """Percentile bootstrap trên các graph replica. Trả về (mean, lo, hi)."""
    v = np.asarray([x for x in values if np.isfinite(x)], float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(v) == 1:
        return float(v[0]), float("nan"), float("nan")
    rng = rng or np.random.default_rng(0)
    boot = v[rng.integers(0, len(v), size=(reps, len(v)))].mean(1)
    a = (1.0 - level) / 2.0
    return float(v.mean()), float(np.quantile(boot, a)), float(np.quantile(boot, 1 - a))


def paired_diff_ci(a: Sequence[float], b: Sequence[float], level: float = 0.95,
                   reps: int = 2000, rng: np.random.Generator | None = None
                   ) -> tuple[float, float, float]:
    """CI cho hiệu ghép cặp theo replica (a - b). Dùng cho mọi so sánh gate."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return replica_ci(a[ok] - b[ok], level=level, reps=reps, rng=rng)


# ----------------------------------------------------------------------------
# 6. IO
# ----------------------------------------------------------------------------


def out_dir(gate: str, root: str = "results/verification") -> str:
    path = os.path.join(root, gate)
    os.makedirs(path, exist_ok=True)
    return path


def write_csv(rows: list[dict], path: str) -> None:
    import pandas as pd

    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"  -> {path}  ({len(df)} hàng, {len(df.columns)} cột)")


def dump_error(gate: str, argv: Sequence[str]) -> None:
    """
    Ghi traceback ra <out>/<gate>/error.txt.

    Cần vì run_all giờ kế thừa stdout của tiến trình con (để tqdm chạy được), nên
    nó không còn giữ stderr trong bộ nhớ để in lại khi gate lỗi. Traceback phải
    được chính gate ghi xuống đĩa.
    """
    import traceback

    out = "results/verification"
    if "--out" in argv:
        i = list(argv).index("--out")
        if i + 1 < len(argv):
            out = argv[i + 1]
    try:
        d = out_dir(gate, out)
        with open(os.path.join(d, "error.txt"), "w", encoding="utf-8") as f:
            f.write(" ".join(argv) + "\n\n" + traceback.format_exc())
    except Exception:
        pass


def write_meta(path: str, **kw) -> None:
    kw.setdefault("timestamp", time.strftime("%Y-%m-%dT%H:%M:%S"))
    kw.setdefault("numpy", np.__version__)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(kw, f, indent=2, default=str)
    print(f"  -> {path}")


class Progress:
    """
    Thanh tiến độ: tqdm nếu có, nếu không thì in theo CHU KỲ THỜI GIAN.

    Bản cũ in mỗi `total//40` bước. Với G0 preset full (total = 504 cell-replica,
    50 lượt huấn luyện mỗi cell) nghĩa là dòng đầu tiên chỉ xuất hiện sau 600 lượt
    huấn luyện — nhiều giờ im lặng, không phân biệt được với treo máy. Ngưỡng phải
    theo thời gian, không theo số bước, vì chi phí mỗi bước khác nhau hai bậc độ lớn
    giữa các gate.
    """

    def __init__(self, total: int, label: str, unit: str = "cell"):
        self.total, self.label = total, label
        self.i, self.t0, self._last = 0, time.time(), time.time()
        self._bar = None
        try:
            from tqdm.auto import tqdm
            self._bar = tqdm(total=total, desc=f"[{label}]", unit=unit,
                             dynamic_ncols=True, mininterval=0.5,
                             smoothing=0.05, file=sys.stdout)
        except ImportError:
            print(f"  [{label}] bắt đầu, {total} {unit} "
                  f"(cài tqdm để có thanh tiến độ)", flush=True)

    def step(self, k: int = 1, **postfix) -> None:
        self.i += k
        if self._bar is not None:
            if postfix:
                self._bar.set_postfix(postfix, refresh=False)
            self._bar.update(k)
            return
        now = time.time()
        if now - self._last >= 20.0 or self.i >= self.total:
            self._last = now
            el = now - self.t0
            eta = el / max(self.i, 1) * (self.total - self.i)
            extra = "  " + " ".join(f"{k}={v}" for k, v in postfix.items()) if postfix else ""
            print(f"  [{self.label}] {self.i}/{self.total}  "
                  f"đã {el/60:.1f}m, còn ~{eta/60:.1f}m{extra}", flush=True)

    def close(self) -> None:
        if self._bar is not None:
            self._bar.close()


class IncrementalCSV:
    """
    Ghi CSV theo lô ngay trong lúc chạy, và cho phép resume.

    Bản cũ giữ toàn bộ `rows` trong RAM và chỉ ghi một lần ở cuối `main()`. Một lượt
    G0 dài 8 giờ bị Ctrl-C ở giờ thứ 7 mất trắng — đó là điều đã xảy ra. Mọi gate dài
    phải checkpoint được.
    """

    def __init__(self, path: str, resume: bool = False):
        import pandas as pd

        self.path = path
        self.cols: list[str] | None = None
        self.prev = None
        self.n = 0
        if resume and os.path.exists(path):
            try:
                self.prev = pd.read_csv(path)
                self.cols = list(self.prev.columns)
                self.n = len(self.prev)
                print(f"  [resume] đọc lại {self.n} hàng từ {path}")
            except Exception as e:
                print(f"  [resume] không đọc được ({e}) — bắt đầu lại")
                self.prev = None
        elif os.path.exists(path):
            os.remove(path)

    def done_keys(self, cols: Sequence[str]) -> set:
        """Tập các tổ hợp khoá đã hoàn tất, để bỏ qua khi resume."""
        if self.prev is None or not set(cols) <= set(self.prev.columns):
            return set()
        sub = self.prev[list(cols)].round(10)
        return set(map(tuple, sub.values.tolist()))

    def append(self, rows: list[dict]) -> None:
        if not rows:
            return
        import pandas as pd

        df = pd.DataFrame(rows)
        if self.cols is None:
            self.cols = list(df.columns)
            df.to_csv(self.path, index=False)
        else:
            # giữ nguyên thứ tự cột của file cũ; cột mới/thiếu -> NaN, không lệch hàng
            df = df.reindex(columns=self.cols)
            df.to_csv(self.path, mode="a", header=False, index=False)
        self.n += len(df)
