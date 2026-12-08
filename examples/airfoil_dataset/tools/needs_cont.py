"""rerun 폴더에서 수렴 못 한(oscillating) 케이스 중 결과(result.cas.h5)가 저장된 것의 이름을 출력.
판정은 패키지의 수렴 판정(convergence.classify)과 project.toml [convergence] 설정을 그대로 쓴다.
사용: python tools/needs_cont.py rerun_dt001 rerun_rest.txt | tr -d '\r' > rerun_cont.txt
(Windows에서는 출력이 CRLF라 \r을 지우지 않으면 $(cat ...)로 넘긴 케이스 이름이 맞지 않음)"""
import json, sys, tomllib
from pathlib import Path
from airfoil_surrogate.convergence import ConvergenceConfig, classify, coefficient_history, solver_log_info
from airfoil_surrogate.config import find_config

def rows(path: Path):
    lines = [l.split() for l in path.read_text().splitlines()[3:] if l.strip()]
    return [[float(v) for v in l] for l in lines]

if __name__ == "__main__":
    root, names = Path(sys.argv[1]), Path(sys.argv[2]).read_text().split()
    conv = ConvergenceConfig.from_dict(tomllib.loads(find_config("project.toml").read_text(encoding="utf-8")).get("convergence"))
    for name in names:
        d = root / name.split("_Re")[0] / name
        st = d / "status.json"
        if not (st.exists() and (d / "result.cas.h5").exists()):
            continue
        status = json.loads(st.read_text(encoding="utf-8"))
        hist = coefficient_history(["iteration", "cx", "cy", "yplus-avg", "yplus-max"], rows(d / "coef-rfile.out"),
                                   float(name.rsplit("_a", 1)[1]))
        if classify(hist, conv, status, solver_log_info(d / "solver.log", d / "transcript.txt"))["conv_state"] == "oscillating":
            print(name)
