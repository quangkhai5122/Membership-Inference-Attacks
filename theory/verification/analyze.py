"""
analyze.py — đọc CSV của T3/G0/G1/G2/G3, ra PHÁN QUYẾT go/no-go cho từng claim,
và xuất một báo cáo gọn để dán lại vào hội thoại.

Mọi CI đều là percentile bootstrap Ở MỨC GRAPH REPLICA (không bootstrap theo node —
E8 đã cho thấy node-IID bootstrap sai nghiêm trọng vì node không độc lập).

Chạy:  python analyze.py
       python analyze.py --results results/verification --out VERIFICATION_REPORT.md
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

import common as C

RNG = np.random.default_rng(12345)
L: list[str] = []


def say(s: str = "") -> None:
    print(s)
    L.append(s)


def fmt_ci(mean, lo, hi, nd=4):
    if not np.isfinite(lo):
        return f"{mean:.{nd}f}"
    return f"{mean:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


def verdict(lo, hi, direction="pos"):
    """PASS nếu CI nằm hẳn một phía của 0; INCONCLUSIVE nếu chứa 0."""
    if not np.isfinite(lo):
        return "N/A"
    if direction == "pos":
        return "PASS" if lo > 0 else ("FAIL (sai dấu)" if hi < 0 else "INCONCLUSIVE")
    return "PASS" if hi < 0 else ("FAIL (sai dấu)" if lo > 0 else "INCONCLUSIVE")


def load(root, gate, fname):
    p = os.path.join(root, gate, fname)
    return pd.read_csv(p) if os.path.exists(p) else None


def split_lo_hi(df, col, frac=0.34):
    """
    Tách nhóm thấp/cao theo PHÂN VỊ của giá trị thực có trong dữ liệu, thay vì
    ngưỡng cứng. Ngưỡng cứng (kiểu `>= 0.3`) làm phán quyết phụ thuộc vào việc
    preset có chứa đúng giá trị đó hay không — đã sinh ra NaN và FAIL giả trong
    lần chạy smoke đầu tiên.
    """
    v = df[col].dropna().unique()
    if len(v) < 2:
        return df.iloc[0:0], df.iloc[0:0], float("nan"), float("nan")
    tlo, thi = np.quantile(v, frac), np.quantile(v, 1 - frac)
    return df[df[col] <= tlo], df[df[col] >= thi], float(tlo), float(thi)


# ---------------------------------------------------------------------------


def do_t3(df):
    say("\n## T3 — Đính chính công thức leverage\n")
    say(f"Số hàng: {len(df)}; cấu hình: {df['lam'].nunique()} λ × "
        f"{df['d_over_m'].nunique()} d/m × {df['replica'].nunique()} replica\n")

    say("**T3.1 — Ràng buộc tổng `Σ h_vv = d`.**  "
        f"max |Σh − d| = {df['sum_h_minus_d'].abs().max():.2e}  "
        f"→ {'PASS (thoả tới sai số máy)' if df['sum_h_minus_d'].abs().max() < 1e-4 else 'FAIL'}\n")

    say("**T3.2 — Bias trung bình của ba ứng viên công thức** "
        "(0 là đúng; bias dương = công thức ước lượng vượt):\n")
    t = (df.groupby(["lam", "snr", "d_over_m"])
           [["bias_v3", "bias_corrected_gammatilde"]].mean().round(4))
    say("```\n" + t.to_string() + "\n```\n")
    bv3 = df["bias_v3"].abs().mean()
    bco = df["bias_corrected_gammatilde"].abs().mean()
    say(f"|bias| trung bình:  v3 = **{bv3:.4f}**,  đính chính = **{bco:.4f}**  "
        f"(giảm {100*(1-bco/max(bv3,1e-12)):.1f}%)\n")
    say("> Lưu ý đọc: MAE per-node KHÔNG phân định được hai công thức vì nó bị "
        "dao động χ² (sd ≈ √(2d)) áp đảo. Đại lượng phân định là BIAS.\n")

    say("**T3.3 — Tín hiệu/nhiễu của leverage theo chế độ.**\n")
    t3 = (df.groupby("d_over_m")[["slope", "corr", "sd_fluct", "sd_pred", "sd_ratio"]]
            .mean().round(4))
    say("```\n" + t3.to_string() + "\n```\n")
    dlo, dhi, tlo, thi = split_lo_hi(df, "d_over_m")
    lowdm, highdm = dlo["sd_ratio"].mean(), dhi["sd_ratio"].mean()
    if np.isfinite(lowdm) and np.isfinite(highdm):
        say(f"sd(dự báo)/sd(dao động):  d/m ≤ {tlo:.3g} → **{lowdm:.3f}**;  "
            f"d/m ≥ {thi:.3g} → **{highdm:.3f}**\n")
        say(f"→ {'PASS' if highdm > lowdm else 'FAIL'}: "
            "tỉ số tín hiệu/nhiễu của leverage "
            f"{'cải thiện' if highdm > lowdm else 'KHÔNG cải thiện'} "
            "khi vào chế độ tỉ lệ.\n")
    else:
        say("→ N/A: lưới d/m quá hẹp để tách nhóm thấp/cao "
            "(cần preset `full` hoặc thêm mức d/m).\n")


def do_g0(df):
    G0A: list = []  # giữ hiệu ứng d/m để G0.B so độ lớn tương đối
    say("\n## G0 — Tái định vị regime (GATE QUYẾT ĐỊNH)\n")
    say(f"Số hàng: {len(df)}; model: {sorted(df['model'].unique())}\n")

    # --- G0.A: leakage tăng theo d/m cho họ tuyến tính ---
    lin = df[(df["family"] == "linear") & (df.get("label_noise", 0) == 0)]
    if len(lin):
        say("**G0.A — Rò rỉ của model tuyến tính theo d/m** (label_noise = 0):\n")
        t = lin.groupby(["lam", "d_over_m"]).agg(
            auc=("auc", "mean"), ks=("ks_adv", "mean"),
            alpha=("abs_alpha_w", "mean"), test_acc=("test_acc", "mean"),
            k=("auc", "size")).round(4)
        say("```\n" + t.to_string() + "\n```\n")
        lo_dm, hi_dm, tlo, thi = split_lo_hi(lin, "d_over_m")
        pairs = []
        for (lam, rep), gh in hi_dm.groupby(["lam", "replica"]):
            gl = lo_dm[(lo_dm["lam"] == lam) & (lo_dm["replica"] == rep)]
            if len(gl):
                pairs.append((gh["auc"].mean(), gl["auc"].mean()))
        if pairs:
            a, b = zip(*pairs)
            mu, lo, hi = C.paired_diff_ci(a, b, rng=RNG)
            G0A[:] = [mu, lo, hi]
            say(f"AUC(d/m ≥ {thi:.3g}) − AUC(d/m ≤ {tlo:.3g}) = {fmt_ci(mu, lo, hi)}  "
                f"→ **{verdict(lo, hi, 'pos')}**  (n = {len(pairs)} cặp replica)\n")
            say("> PASS ⇒ E1 đo AUC ≈ 0.50 là do d/m → 0, không phải do Bayes alignment.\n")
        else:
            say("*Không đủ cặp replica để so — cần preset `full`.*\n")

    # --- G0.B: alignment không giải thích được leakage ---
    if "label_noise" in df.columns and df["label_noise"].nunique() > 1:
        say("**G0.B — Can thiệp label_noise: hạ alignment mà GIỮ NGUYÊN d/m**\n")
        t = (df[df["family"] == "linear"]
             .groupby(["lam", "d_over_m", "label_noise"])
             [["abs_alpha_w", "auc", "ks_adv"]].mean().round(4))
        say("```\n" + t.to_string() + "\n```\n")
        ln = df[(df["family"] == "linear") & (df["lam"].abs() > 0.1)]
        hi_n = ln[ln["label_noise"] >= ln["label_noise"].max()]
        lo_n = ln[ln["label_noise"] == 0]
        pairs = []
        for (lam, dm, rep), gh in hi_n.groupby(["lam", "d_over_m", "replica"]):
            gl = lo_n[(lo_n["lam"] == lam) & (lo_n["d_over_m"] == dm)
                      & (lo_n["replica"] == rep)]
            if len(gl):
                pairs.append((gh["auc"].mean(), gl["auc"].mean()))
        if pairs:
            a, b = zip(*pairs)
            mu, lo, hi = C.paired_diff_ci(a, b, rng=RNG)
            say(f"ΔAUC do hạ alignment (giữ d/m cố định) = {fmt_ci(mu, lo, hi)}  "
                f"(n = {len(pairs)} cặp)\n")
            if G0A:
                ratio = abs(mu) / max(abs(G0A[0]), 1e-12)
                say(f"**So độ lớn:** |hiệu ứng alignment| / |hiệu ứng d/m| = "
                    f"**{ratio:.2f}**\n")
                if ratio < 0.5 or mu < 0:
                    say("→ **Định lý 9(a) KHÔNG ĐỨNG**: hạ alignment không làm "
                        "tăng rò rỉ (hoặc tăng ít hơn nhiều so với d/m). "
                        "Quy kết 'linear ⇒ kênh fit tắt vì Bayes alignment' "
                        "là quy kết nhầm biến. **RÚT.**\n")
                else:
                    say("→ Alignment có hiệu ứng cùng bậc với d/m: Định lý 9(a) "
                        "có thể giữ, nhưng phải phát biểu với cả hai biến.\n")
            say("> Đây là can thiệp phá confound: label_noise đổi alpha_w mà không "
                "đụng d/m. Lưới E1 gốc không có nó, nên không thể tách hai biến.\n")

    # --- G0.C: architecture vs effective dimension ---
    if df["family"].nunique() > 1 and "d_eff_over_m" in df.columns:
        say("**G0.C — Architecture có còn hiệu ứng sau khi khống chế d_eff/m?**\n")
        t = df.groupby(["model", "loss_type"]).agg(
            deff_m=("d_eff_over_m", "mean"), auc=("auc", "mean"),
            n_params=("n_params", "mean"), k=("auc", "size")).round(4)
        say("```\n" + t.to_string() + "\n```\n")
        d = df.dropna(subset=["d_eff_over_m", "auc"]).copy()
        d = d[d["d_eff_over_m"] > 0]
        if len(d) > 30 and d["family"].nunique() > 1:
            d["x"] = np.log(d["d_eff_over_m"])
            fams = sorted(d["family"].unique())
            Xd = [np.ones(len(d)), d["x"].values, d["x"].values ** 2]
            for f in fams[1:]:
                Xd.append((d["family"] == f).astype(float).values)
            Xd = np.column_stack(Xd)
            beta, *_ = np.linalg.lstsq(Xd, d["auc"].values, rcond=None)
            resid = d["auc"].values - Xd @ beta
            se = np.sqrt(np.diag(np.linalg.pinv(Xd.T @ Xd)) *
                         (resid @ resid) / max(len(d) - Xd.shape[1], 1))
            say("Hồi quy `auc ~ log(d_eff/m) + log(d_eff/m)² + family`:\n")
            say("```")
            say(f"  {'log(d_eff/m)':<22}{beta[1]:+.4f}  (se {se[1]:.4f})")
            say(f"  {'log(d_eff/m)^2':<22}{beta[2]:+.4f}  (se {se[2]:.4f})")
            for i, f in enumerate(fams[1:]):
                say(f"  {'family=' + f:<22}{beta[3+i]:+.4f}  (se {se[3+i]:.4f})   "
                    f"{'CÒN hiệu ứng' if abs(beta[3+i]) > 2*se[3+i] else 'triệt tiêu'}")
            say(f"  (chuẩn: family='{fams[0]}')")
            say("```\n")
            say("> Hệ số family nhỏ và không có ý nghĩa ⇒ Định lý 9(b),(c) bị "
                "confound bởi effective dimension ⇒ RÚT.\n"
                "> Hệ số family lớn và có ý nghĩa ⇒ architecture gating là hiệu ứng "
                "THẬT ⇒ GIỮ nhưng phát biểu lại có control d_eff/m.\n")


def do_g1(df):
    say("\n## G1 — Metric và estimand\n")
    say("**G1.A — Cùng một hiện tượng, ba metric cho ba con số khác nhau:**\n")
    cols = [c for c in ["auc", "ks_adv", "bal_acc", "ks_adv_null", "ks_adv_corr"]
            if c in df.columns]
    t = df.groupby(["lam", "m"])[cols].mean().round(4)
    say("```\n" + t.to_string() + "\n```\n")
    if "ks_adv_corr" in df.columns:
        say(f"Khoảng cách điển hình: AUC−0.5 = {(df['auc']-0.5).mean():.4f} vs "
            f"ks_adv = {df['ks_adv'].mean():.4f} vs "
            f"ks_adv đã trừ null = {df['ks_adv_corr'].mean():.4f}\n")
        say("> ⇒ Mọi phát biểu kiểu `Adv → 1/2` trong v3 là mơ hồ. "
            "Bắt buộc ghi metric cạnh mọi con số.\n")

    say("**G1.B — Ba estimand có bằng nhau không?**\n")
    t = (df.groupby(["lam", "m"])
         [["est_delete_one", "est_swap_one", "est_train_test",
           "rel_diff_delete_swap", "rel_diff_delete_traintest"]].mean().round(4))
    say("```\n" + t.to_string() + "\n```\n")
    for col, name in [("rel_diff_delete_swap", "delete-one vs swap-one"),
                      ("rel_diff_delete_traintest", "delete-one vs train–test gap")]:
        sub = df.dropna(subset=[col, "m"])
        if len(sub) > 5 and sub["m"].nunique() > 2:
            gm = sub.groupby("m")[col].mean()
            gm = gm[gm > 0]
            if len(gm) > 2:
                sl = np.polyfit(np.log(gm.index.values), np.log(gm.values), 1)[0]
                say(f"- {name}: chênh lệch tương đối trung bình "
                    f"**{sub[col].mean():.3f}**, độ dốc log–log theo m = "
                    f"**{sl:+.2f}** (nếu ~ −1 thì là O(1/m); nếu ~ 0 hoặc dương "
                    f"thì KHÔNG tắt theo m)")
    say("\n> Nếu chênh lệch delete-one vs train–test gap không tắt theo m, "
        "không được phép đồng nhất hai đại lượng — Bổ đề 7.0 phải khai báo "
        "estimand tường minh.\n")


def do_g2(df):
    say("\n## G2 — Cơ chế tương quan (GATE SINH TỬ cho Trụ B)\n")
    p = df.pivot_table(index=["lam", "D", "d_over_m", "replica"],
                       columns="design", values="auc").reset_index()
    if not {"graph", "decorrelated"} <= set(p.columns):
        say("Thiếu design; bỏ qua.\n")
        return
    say("**AUC theo thiết kế** (ghép cặp trên cùng đồ thị + cùng realization nhiễu):\n")
    t = (df.groupby(["lam", "d_over_m", "design"])[["auc", "ks_adv"]]
         .mean().round(4).unstack("design"))
    say("```\n" + t.to_string() + "\n```\n")

    mu, lo, hi = C.paired_diff_ci(p["graph"], p["decorrelated"], rng=RNG)
    say(f"**Toàn cục:** AUC(graph) − AUC(decorrelated) = {fmt_ci(mu, lo, hi)}  "
        f"→ **{verdict(lo, hi, 'pos')}**\n")
    if "permuted" in p.columns:
        m2, l2, h2 = C.paired_diff_ci(p["graph"], p["permuted"], rng=RNG)
        say(f"AUC(graph) − AUC(permuted) = {fmt_ci(m2, l2, h2)}  "
            "→ graph vs permuted tách *căn chỉnh* khỏi *phổ*: nếu ≈ 0 thì cái "
            "quan trọng là PHỔ của G; nếu > 0 thì là SỰ CĂN CHỈNH giữa tương quan "
            "và profile.\n")

    say("**Theo từng mức d/m** (kiểm xem hiệu ứng có mạnh lên trong chế độ tỉ lệ):\n")
    say("```")
    say(f"{'d/m':>8} {'ΔAUC (graph − decorrelated)':>36}  {'phán quyết':>14}")
    for dm, gg in p.groupby("d_over_m"):
        mu, lo, hi = C.paired_diff_ci(gg["graph"], gg["decorrelated"], rng=RNG)
        say(f"{dm:>8.3f} {fmt_ci(mu, lo, hi):>36}  {verdict(lo, hi, 'pos'):>14}")
    say("```\n")

    # D/n là trục quyết định công suất: tương quan hàng ~ D/n
    if "D_over_n" in df.columns and df["D_over_n"].nunique() > 1:
        say("**Theo D/n — trục quyết định công suất phát hiện.**  Tương quan hàng "
            "do PP^T sinh ra có độ lớn ~ D/n; ở chế độ thưa nó ~ 0 và G2 mất hết "
            "công suất DÙ cơ chế có thật:\n")
        rc = (df.groupby("D_over_n")["row_corr_true"].mean()
              if "row_corr_true" in df.columns else None)
        p2 = df.pivot_table(index=["D_over_n", "lam", "d_over_m", "replica"],
                            columns="design", values="auc").reset_index()
        say("```")
        say(f"{'D/n':>8} {'tương quan hàng':>17} "
            f"{'ΔAUC (graph − decorr)':>32}  {'phán quyết':>14}")
        for dn, gg in p2.groupby("D_over_n"):
            mu, lo, hi = C.paired_diff_ci(gg["graph"], gg["decorrelated"], rng=RNG)
            rv = f"{rc.loc[dn]:.4f}" if rc is not None and dn in rc.index else "—"
            say(f"{dn:>8.4f} {rv:>17} {fmt_ci(mu, lo, hi):>32}  "
                f"{verdict(lo, hi, 'pos'):>14}")
        say("```\n")
        say("> Đọc bảng này TRƯỚC khi kết luận NO-GO: nếu ΔAUC ~ 0 ở D/n nhỏ "
            "nhưng > 0 ở D/n lớn, thì cơ chế CÓ THẬT và câu hỏi đúng là "
            "*nó có đáng kể ở chế độ thưa của đồ thị thực hay không* — một kết "
            "luận rất khác với 'PP^T không phải cơ chế'.\n")

    say("> **NO-GO nếu** CI chứa 0 trên toàn bộ lưới **kể cả ở D/n lớn nhất**: "
        "PP^T không phải cơ chế ⇒ rút Trụ B, chuyển headline sang Định lý E "
        "(bất khả nhận dạng).\n")


def do_g3(df):
    say("\n## G3 — q_v có phải thống kê đủ không?\n")

    if "auc_qv_raw_ARTIFACT" in df.columns:
        v = df["auc_qv_raw_ARTIFACT"].mean()
        say(f"**Chẩn đoán artifact:** q_v THÔ (không khớp kích thước tập điều kiện) "
            f"cho AUC = **{v:.4f}**.\n")
        say("> Con số này gần 1.0 là hiển nhiên và 100% artifact: với v ∈ T thì "
            "q_v = 0 chính xác. Đây là bằng chứng rằng việc khớp kích thước tập "
            "điều kiện là BẮT BUỘC. Mọi kết quả q_v dưới đây dùng bản đã khớp.\n")

    say("**AUC của bốn attacker lồng nhau** (cross-fit 5-fold, mức graph replica):\n")
    cols = ["auc_A0_loss", "auc_A1_dorseuil", "auc_A2_profile", "auc_A3_graphcorr"]
    idx = ["lam", "d_over_m"] + (["m_over_n"] if "m_over_n" in df.columns else [])
    t = df.groupby(idx)[cols].mean().round(4)
    say("```\n" + t.to_string() + "\n```\n")

    say("**Mức tăng biên của từng lớp feature:**\n")
    say("```")
    say(f"{'bước':<34}{'ΔAUC [CI 95%]':>34}  {'phán quyết':>14}")
    for col, name in [("gain_A1_over_A0_auc", "A1 − A0  (thêm leverage)"),
                      ("gain_A2_over_A1_auc", "A2 − A1  (thêm profile Ψ)"),
                      ("gain_A3_over_A2_auc", "A3 − A2  (thêm q_v, ||g_vT||)")]:
        if col not in df.columns:
            continue
        mu, lo, hi = C.replica_ci(df[col].values, rng=RNG)
        say(f"{name:<34}{fmt_ci(mu, lo, hi):>34}  {verdict(lo, hi, 'pos'):>14}")
    say("```\n")

    if "gain_A3_over_A2_ll" in df.columns:
        mu, lo, hi = C.replica_ci(df["gain_A3_over_A2_ll"].values, rng=RNG)
        say(f"Cùng bước A3 − A2 đo bằng held-out log-likelihood: "
            f"{fmt_ci(mu, lo, hi)} → **{verdict(lo, hi, 'pos')}**\n")

    if "m_over_n" in df.columns and df["m_over_n"].nunique() > 1:
        say("**q_v chỉ có biên độ khi tập train phủ đủ đồ thị:**\n")
        t = df.groupby("m_over_n")[["qv_over_V", "gain_A3_over_A2_auc"]].mean().round(4)
        say("```\n" + t.to_string() + "\n```\n")

    say("> **GO** nếu A3 − A2 dương và CI không chứa 0 ⇒ q_v là thống kê "
        "graph-specific thật ⇒ Định lý B/C có đích rõ.\n"
        "> **NO-GO** nếu A3 ≈ A2 ⇒ q_v là scaffolding ⇒ đừng đầu tư Định lý C; "
        "đề xuất §8.2 của bản phản biện không đứng vững về mặt thực nghiệm.\n")


# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/verification")
    ap.add_argument("--out", default="VERIFICATION_REPORT.md")
    a = ap.parse_args()

    say("# Báo cáo kiểm chứng — Route 1 v4")
    say(f"\n*Thư mục kết quả: `{a.results}`*\n")
    say("Mọi CI là percentile bootstrap ở mức **graph replica**.\n")
    say("---")

    jobs = [("T3", "leverage_law.csv", do_t3),
            ("G0", "regime_sweep.csv", do_g0),
            ("G1", "metric_estimand.csv", do_g1),
            ("G2", "correlation_mechanism.csv", do_g2),
            ("G3", "sufficient_stat.csv", do_g3)]
    found = 0
    for gate, fname, fn in jobs:
        df = load(a.results, gate, fname)
        if df is None or not len(df):
            say(f"\n## {gate} — *chưa có kết quả* (`{gate}/{fname}`)\n")
            continue
        found += 1
        try:
            fn(df)
        except Exception as e:  # một gate hỏng không được chặn các gate khác
            say(f"\n**Lỗi khi phân tích {gate}: {type(e).__name__}: {e}**\n")

    say("\n---\n")
    say("## Việc cần làm sau khi đọc\n")
    say("Dán toàn bộ file này vào hội thoại. Ba phán quyết quyết định hướng đi:\n")
    say("1. **G0.A/G0.C** → giữ hay rút Định lý 9, và có chuyển sang chế độ "
        "tỉ lệ `d/m → ψ` hay không.")
    say("2. **G2** → giữ hay rút Trụ B (PP^T là cơ chế hay không).")
    say("3. **G3** → có làm Định lý B/C quanh `q_v` hay không.\n")

    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"\n>>> Đã ghi {a.out}  ({found}/5 gate có dữ liệu)")


if __name__ == "__main__":
    main()
