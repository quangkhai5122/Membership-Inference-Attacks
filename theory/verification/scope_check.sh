#!/usr/bin/env bash
# Xác định bản phản biện 2026-07-30 đã audit file nào trong chuỗi report.
# Các cụm từ dưới đây là những thứ phản biện §4 phê phán là "của v3_complete".
cd "$(dirname "$0")/.."
for f in Route1_CSBM_Distributional_report.md \
         Route1_CSBM_Distributional_report_v2.md \
         Route1_CSBM_Distributional_report_v3_complete.md \
         Route1_CSBM_Distributional_report_v3.md; do
  [ -f "$f" ] || continue
  printf '\n##### %s\n' "$f"
  printf '  2kappa/(1+gamma^2) : %s\n' "$(grep -c '2\\kappa' "$f")"
  printf '  delta_nbr / C_nbr  : %s\n' "$(grep -c 'delta_{\\mathrm{nbr}}\|delta_{\\rm nbr}\|C_{\\mathrm{nbr}}' "$f")"
  printf '  "ba che do"        : %s\n' "$(grep -ci 'ba chế độ' "$f")"
  printf '  U-shape / chu U    : %s\n' "$(grep -c 'chữ U\|U-shape\|hình U' "$f")"
  printf '  phase diagram      : %s\n' "$(grep -ci 'phase.diagram' "$f")"
done
echo
echo "Ky vong: cac cum tu chi xuat hien o v1/v2, KHONG o v3_complete."
