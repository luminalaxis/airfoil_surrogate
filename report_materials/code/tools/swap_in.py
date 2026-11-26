"""재해석 폴더에서 수렴(converged)한 케이스를 runs/ 로 옮겨 넣고, 원래 케이스 폴더는 runs_old_osc/ 에 보관.
재해석 폴더에 collect를 먼저 돌려 summary.csv가 있어야 함. 이미 바꿔 넣은 케이스는 건너뜀.
사용: python tools/swap_in.py rerun_A   → 옮긴 케이스 이름을 rerun_A/swapped.txt 에 덧붙임"""
import csv, shutil, sys
from pathlib import Path

src_root = Path(sys.argv[1])
done = [r["case"] for r in csv.DictReader(open(src_root / "summary.csv", encoding="utf-8-sig"))
        if r["state"] == "done" and r["conv_state"] == "converged"]
moved = []
for n in done:
    shape = n.split("_Re")[0]
    src, dst, bak = src_root / shape / n, Path("runs") / shape / n, Path("runs_old_osc") / shape / n
    if not src.exists():
        continue  # 이미 옮김
    if dst.exists():
        if bak.exists():
            shutil.rmtree(dst)
        else:
            bak.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(dst), str(bak))
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    moved.append(n)
with open(src_root / "swapped.txt", "ab") as f:
    f.write("".join(m + "\n" for m in moved).encode())
print(f"{src_root}: converged {len(done)}, 이번에 옮김 {len(moved)} (원본은 runs_old_osc/)")
