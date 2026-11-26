"""재해석 대상: 두꺼운 익형(두께 > 9%)의 oscillating 케이스 이름을 출력 (LF 줄바꿈).
사용: python tools/osc_list.py runs/dataset/dataset.csv [--shapes names.txt] [--exclude list.txt] > out.txt
  --shapes  이 형상들만 (한 줄에 하나)      --exclude  이 케이스들은 빼기 (이미 스텝 0.01로 실패한 케이스 등)"""
import argparse, csv, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("--shapes")
ap.add_argument("--exclude")
ap.add_argument("--max-thickness-excluded", type=float, default=0.09)
a = ap.parse_args()
ds = Path(a.dataset)
thick = {r["shape"]: float(r["thickness"]) for r in csv.DictReader(open(ds.parent / "airfoils.csv", encoding="utf-8-sig"))}
shapes = set(Path(a.shapes).read_text().split()) if a.shapes else None
skip = set(Path(a.exclude).read_text().split()) if a.exclude else set()
names = [r["case"] for r in csv.DictReader(open(ds, encoding="utf-8-sig"))
         if r["conv_state"] == "oscillating" and thick.get(r["shape"], 0) > a.max_thickness_excluded
         and (shapes is None or r["shape"] in shapes) and r["case"] not in skip]
sys.stdout.buffer.write(("\n".join(names) + "\n").encode() if names else b"")
