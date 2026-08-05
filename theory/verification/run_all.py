"""
run_all.py — chạy toàn bộ T3 + G0..G3 rồi phân tích, một lệnh.

    python run_all.py --preset smoke     # ~5 phút, kiểm code chạy được
    python run_all.py --preset full      # vài giờ, dữ liệu để kết luận

Mỗi gate chạy trong tiến trình riêng, nên một gate hỏng không làm mất các gate
khác. Có thể chạy lại từng gate riêng lẻ và gọi analyze.py sau.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

# Lặp lại (không import common) để run_all không phụ thuộc numpy: nếu thiếu
# dependency, người dùng phải thấy thông báo rõ ràng chứ không phải ImportError
# ở dòng đầu tiên.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def child_env() -> dict:
    """
    Môi trường cho tiến trình con, ép UTF-8.

    Khi stdout của con bị pipe, Python chọn encoding theo locale (cp1252 trên
    Windows tiếng Việt/Tây Âu) và mọi print tiếng Việt sẽ ném UnicodeEncodeError.
    PYTHONIOENCODING + PYTHONUTF8 + cờ -X utf8 là ba lớp phòng vệ độc lập.
    """
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env

# thứ tự cố ý: T3 rẻ nhất chạy trước để bắt lỗi sớm; G0 là gate quyết định.
GATES = [
    ("T3", "t3_leverage_law.py", []),
    ("G1", "g1_metric_estimand.py", []),
    ("G2", "g2_correlation.py", []),
    ("G3", "g3_sufficient_stat.py", []),
    ("G0", "g0_regime.py", []),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="full", choices=["smoke", "full"])
    ap.add_argument("--out", default="results/verification")
    ap.add_argument("--no-torch", action="store_true")
    ap.add_argument("--only", default="", help="ví dụ: G0,G2")
    ap.add_argument("--resume", action="store_true",
                    help="bỏ qua các cell đã có trong CSV, chạy tiếp phần còn thiếu")
    ap.add_argument("--capture", action="store_true",
                    help="gom output rồi in một lần (mất tiến độ trực tiếp)")
    ap.add_argument("--skip-analyze", action="store_true")
    a = ap.parse_args()

    only = {s.strip().upper() for s in a.only.split(",") if s.strip()}
    os.makedirs(a.out, exist_ok=True)
    log_path = os.path.join(a.out, "run_log.txt")
    t0 = time.time()
    status = {}

    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n===== run_all {time.strftime('%Y-%m-%d %H:%M:%S')} "
                  f"preset={a.preset} =====\n")
        for name, script, extra in GATES:
            if only and name not in only:
                continue
            cmd = [sys.executable, "-X", "utf8", os.path.join(HERE, script),
                   "--preset", a.preset, "--out", a.out] + extra
            if name == "G0" and a.no_torch:
                cmd.append("--no-torch")
            if a.resume:
                cmd.append("--resume")
            print(f"\n{'='*70}\n>>> {name}: {' '.join(cmd[1:])}\n{'='*70}", flush=True)
            log.write(f"\n--- {name} ---\n{' '.join(cmd)}\n")
            log.flush()
            t = time.time()

            if a.capture:
                # chế độ cũ: gom hết rồi in một lần. Chỉ dùng khi cần log sạch —
                # với gate dài thì màn hình im lặng hàng giờ, không phân biệt được
                # với treo máy.
                r = subprocess.run(cmd, cwd=HERE, capture_output=True,
                                   encoding="utf-8", errors="replace",
                                   env=child_env())
                log.write((r.stdout or "") + "\n" + (r.stderr or "") + "\n")
                print((r.stdout or "")[-3000:])
                rc, err = r.returncode, (r.stderr or "")[-3000:]
            else:
                # MẶC ĐỊNH: kế thừa stdout/stderr của cha. tqdm cập nhật tại chỗ,
                # traceback hiện ngay. Không thể pipe-and-stream tqdm sạch sẽ được,
                # nên kế thừa là lựa chọn đúng; gate nào lỗi sẽ tự ghi error.txt.
                rc = subprocess.run(cmd, cwd=HERE, env=child_env()).returncode
                err = ""
                ef = os.path.join(a.out, name, "error.txt")
                if rc != 0 and os.path.exists(ef):
                    err = open(ef, encoding="utf-8", errors="replace").read()[-3000:]
                    log.write(err + "\n")

            if rc != 0:
                print(f"!!! {name} LỖI (mã {rc}):\n{err}")
                status[name] = f"LỖI ({rc})"
            else:
                status[name] = f"ok, {(time.time()-t)/60:.1f} phút"

    print(f"\n{'='*70}\nTỔNG KẾT sau {(time.time()-t0)/60:.1f} phút")
    for k, v in status.items():
        print(f"  {k:<4} {v}")
    print(f"  log đầy đủ: {log_path}")

    if not a.skip_analyze:
        print(f"\n{'='*70}\n>>> analyze\n{'='*70}", flush=True)
        subprocess.run([sys.executable, "-X", "utf8",
                        os.path.join(HERE, "analyze.py"),
                        "--results", a.out,
                        "--out", os.path.join(a.out, "VERIFICATION_REPORT.md")],
                       cwd=HERE, env=child_env())
        print(f"\n>>> GỬI FILE NÀY: {os.path.join(a.out, 'VERIFICATION_REPORT.md')}")


if __name__ == "__main__":
    main()
