"""보고서 그림 1·2: python report_materials/make_figures.py → report_materials/figures/fig1_pipeline.png, fig2_parity.png
(그림 3·4는 afs edge-cases가 만든 사례 그림을 그대로 씀)"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9})
HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
PRED = HERE.parent / "examples/airfoil_dataset/runs/ml/main_base/predictions.csv"

# 순서도 기호: terminal(시작·끝) / data(입출력) / process(처리) / decision(판단) / predefined(미리 정의된 처리)
STEPS = [  # (기호, 제목, 설명)
    ("terminal", "시작", ""),
    ("data", "형상 좌표", "NACA 4자리\n+ UIUC 633개"),
    ("process", "메시 생성", "gmsh, 원형 50c\n" r"$y^+ \approx 1$"),
    ("process", "CFD 해석", "Fluent 2D, SST\nα 12개, 7,596건"),
    ("decision", "수렴?", ""),
    ("process", "입력·분할", "CST 16 + α\n형상 단위 분할"),
    ("predefined", "모델 학습", "얇은 익형 이론\nLightGBM, MLP"),
    ("process", "조건별 평가", "MAE, 95% CI\n90% 구간 보정"),
    ("data", "결과", "metrics.csv\npredictions.csv"),
    ("terminal", "끝", ""),
]
FILL = {"terminal": "#E4DFEC", "data": "#E2EFDA", "process": "#DCE6F1", "decision": "#FFF2CC", "predefined": "#FCE4D6"}


def _symbol(ax, kind, cx, cy, w, h):
    from matplotlib.patches import Polygon, Rectangle
    kw = {"fc": FILL[kind], "ec": "#333333", "lw": 0.9}
    x0, y0 = cx - w / 2, cy - h / 2
    if kind == "terminal":
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={h / 2}", **kw))
    elif kind == "data":
        k = 0.12
        ax.add_patch(Polygon([(x0 + k, y0 + h), (x0 + w, y0 + h), (x0 + w - k, y0), (x0, y0)], **kw))
    elif kind == "decision":
        ax.add_patch(Polygon([(cx, y0 + h), (x0 + w, cy), (cx, y0), (x0, cy)], **kw))
    else:
        ax.add_patch(Rectangle((x0, y0), w, h, **kw))
        if kind == "predefined":
            for x in (x0 + 0.07, x0 + w - 0.07):
                ax.plot([x, x], [y0, y0 + h], color="#333333", lw=0.9)


def pipeline(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 2.6))
    gap, cy, h = 0.18, 0.0, 0.7
    widths = {"terminal": 0.62, "decision": 0.8, "data": 1.5, "predefined": 1.45}
    x, centers = 0.0, []
    for kind, title, text in STEPS:
        w = widths.get(kind, 1.35)
        cx = x + w / 2
        hh = 0.42 if kind == "terminal" else (0.7 if kind == "decision" else h)
        _symbol(ax, kind, cx, cy, w, hh)
        if text:
            ax.text(cx, cy + 0.15, title, ha="center", va="center", fontsize=9.5, weight="bold")
            ax.text(cx, cy - 0.13, text, ha="center", va="center", fontsize=7.5, linespacing=1.25)
        else:
            ax.text(cx, cy, title, ha="center", va="center", fontsize=9, weight="bold")
        if centers:
            ax.annotate("", xy=(x, cy), xytext=(x - gap, cy), arrowprops={"arrowstyle": "-|>", "color": "#333333", "lw": 0.9})
        centers.append((kind, title, cx, w))
        x += w + gap
    # 판단 기호의 분기: 예 → 오른쪽, 아니오 → 아래 (학습·평가 제외)
    _, _, dx, dw = next(c for c in centers if c[0] == "decision")
    ax.text(dx + dw / 2 + gap / 2, cy + 0.06, "예", fontsize=8, ha="center", va="bottom")
    ax.annotate("", xy=(dx, cy - 0.78), xytext=(dx, cy - 0.35), arrowprops={"arrowstyle": "-|>", "color": "#333333", "lw": 0.9})
    ax.text(dx + 0.06, cy - 0.56, "아니오", fontsize=8, ha="left", va="center")
    _symbol(ax, "process", dx, cy - 0.98, 2.8, 0.4)
    ax.text(dx, cy - 0.98, "학습·평가에서 제외 (진동 2,327건)", ha="center", va="center", fontsize=7.5)
    ax.set_xlim(-0.05, x - gap + 0.05)
    ax.set_ylim(-1.25, 0.45)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def parity(path: Path) -> None:
    rows = [r for r in csv.DictReader(PRED.open(encoding="utf-8-sig"))
            if r["eval_split"] in ("test", "test_ood") and r["conv_state"] == "converged" and r["mlp_cl"]]  # 표 6과 같은 평가 케이스
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    for ax, t, label in zip(axes, ("cl", "log10_cd"), ("CL", "log10 CD")):
        for split, color, name in (("test", "#2E5496", "test (같은 분포)"), ("test_ood", "#C00000", "test_ood (처음 보는 고캠버)")):
            sel = [r for r in rows if r["eval_split"] == split]
            ax.scatter([float(r[t]) for r in sel], [float(r["mlp_" + t]) for r in sel],
                       s=8, alpha=0.6, color=color, label=f"{name}, n={len(sel)}", edgecolors="none")
        vals = [float(r[k]) for r in rows for k in (t, "mlp_" + t)]
        lo, hi = min(vals), max(vals)
        ax.plot([lo, hi], [lo, hi], color="#555555", lw=0.8)
        ax.set(xlabel=f"CFD {label}", ylabel=f"MLP 예측 {label}", aspect="equal")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    pipeline(OUT / "fig1_pipeline.png")
    parity(OUT / "fig2_parity.png")
    print(OUT)
