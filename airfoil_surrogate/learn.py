"""회귀 모델 학습·평가 (afs train).

입력: 형상 계수(cst16 = 면당 8개 × 2, 또는 cst8 = 면당 4개 × 2) + 받음각 aoa [deg] + log10(Re)
목표: cl, log10_cd

모델
  baseline : 얇은 익형 이론 CL = 2π(α − α0) (α0는 형상의 캠버선으로 계산), log10 CD = 학습 데이터 평균
  lgbm     : LightGBM. 목표별로 평균 모델 + 분위 회귀(5%, 95%) 모델 → 90% 예측 구간
  mlp      : PyTorch 다층 퍼셉트론. 시드만 다른 n_seeds개 앙상블, 평균 = 예측, 표준편차 × 1.645 → 90% 예측 구간
  기본은 기획서대로 분위 회귀·앙상블 구간을 그대로 쓴다. 추가 분석으로 --conformal global이면 검증 세트로
  구간 폭을 보정하고, regime이면 예측 CL 곡선으로 정한 유동 구간별로 배수를 따로 구한다 (run.json의 conformal_factors)

평가 (runs/ml/<이름>/metrics.csv)
  분할(val, test, test_ood)마다 조건별 표본 수와 MAE(cl), MAE(log10_cd), 90% 예측 구간 폭·실제 포함률.
  MAE와 포함률에는 형상 단위 부트스트랩 95% 신뢰구간(*_lo95, *_hi95)을 붙인다.
    all          학습에 쓰는 수렴 상태(train_states)의 전체 케이스
    attached     CL 최대 받음각 − near_stall_window보다 작은 받음각 (부착 유동)
    near_stall   형상·Re별 CL 최대 받음각 ± near_stall_window
    post_stall   CL 최대 받음각 + near_stall_window보다 큰 받음각 (실속 후 박리 유동)
                 (셋 다 CFD 정답의 CL 최대 받음각으로 정해지므로 평가 조건으로만 쓰고 모델 입력에는 넣지 않음)
    state=<상태> 수렴 상태별 (converged / oscillating). diverged(발산)는 학습·평가에서 빼고 건수(n)만 보고
"""

from __future__ import annotations

import json
import math
import os
import zlib
from dataclasses import asdict, dataclass, field
from statistics import NormalDist

import numpy as np

from .config import ConfigError, ProjectConfig
from .dataset import GEOM_COLUMNS, MLConfig, dataset_dir, load_dataset, mark_near_stall

TARGETS = ("cl", "log10_cd")
MODEL_NAMES = ("baseline", "lgbm", "mlp")
PI_LEVEL = 0.90                                       # 예측 구간 (기획서: 90% 구간의 실제 포함률 보고)
PI_TAG = f"{round(PI_LEVEL * 100)}"                   # 열 이름 width90_*, cover90_*
Z_PI = NormalDist().inv_cdf(0.5 + PI_LEVEL / 2)       # 1.645: 앙상블 표준편차 → 90% 구간
QUANTILES = ((1 - PI_LEVEL) / 2, (1 + PI_LEVEL) / 2)  # LightGBM 분위 회귀 5%, 95%
N_BOOT = 2000                                         # 형상 단위 부트스트랩 반복 수 (95% 신뢰구간)
EVAL_SPLITS = ("val", "test", "test_ood")
DIVERGED = "diverged"
ML_DIR = "ml"
# predictions.csv에 함께 남기는 데이터셋 열 (경계 사례 분석용). yplus* 열도 함께 남긴다.
CARRY_COLUMNS = ("conv_cl_std", "conv_cd_std", "conv_state_tsst", "cl_tsst", "log10_cd_tsst",
                 "d_cl_tsst", "d_log10_cd_tsst")


@dataclass
class TrainOptions:
    models: list = field(default_factory=lambda: ["baseline", "lgbm", "mlp"])
    features: str = "cst16"           # cst16 / cst8
    hidden: list = field(default_factory=lambda: [64, 64])
    n_seeds: int = 5
    seed_offset: int = 0              # MLP 시드 = seed_offset .. seed_offset + n_seeds − 1 (시드 민감도 확인용)
    epochs: int = 2000
    patience: int = 100
    lr: float = 1e-3
    batch_size: int = 256
    stall_weight: float = 1.0         # 실속 부근 학습 케이스 가중치 (개선 실험)
    noise_scale: float = 0.0          # >0이면 가중치 × 1/(1 + conv_cl_std/noise_scale): 진동 폭이 큰 라벨을 덜 믿음 (개선 실험)
    ood_train_fraction: float = 0.0   # test_ood 형상 중 이 비율을 학습에 추가 (개선 실험)
    conformal: str = "none"           # 예측 구간 보정 (추가 분석): none(기획서 그대로) / global / regime
    residual: bool = False            # 얇은 익형 이론 CL과의 차이를 학습, 입력에 α − α0 추가 (개선 실험)
    geom: bool = False                # 형상 물리량(두께·캠버와 그 위치, 뒷전 두께, α0)을 입력에 추가 (개선 실험)
    refit: bool = False               # MLP: 조기 종료로 정한 에폭 수로 train+val 전체에 다시 학습 (최종 모델용).
                                      # 이때 val 지표는 학습 데이터 점수라 의미 없음. conformal 배수는 재학습 전 모델로 구함
    name: str | None = None


def feature_columns(rows: list[dict], features: str) -> list[str]:
    shape = [k for k in rows[0] if k.startswith(f"{features}_") and k[len(features) + 1] in "ul"
             and k[len(features) + 2:].isdigit()]
    if not shape:
        raise ConfigError(f"데이터셋에 {features}_* 열이 없습니다. [ml] cst_orders를 확인하고 dataset을 다시 만드세요.")
    # Re가 하나뿐이면 log10_re는 상수라 입력에서 뺀다 (CST 16 + α = 17개)
    return shape + ["aoa"] + (["log10_re"] if len({r["log10_re"] for r in rows}) > 1 else [])


def _matrix(rows: list[dict], cols: list[str]) -> np.ndarray:
    return np.array([[r[c] for c in cols] for r in rows], dtype=float)


# ---------------------------------------------------------------- 모델

class Baseline:
    name = "baseline"

    def fit(self, train: list[dict], val: list[dict], cols: list[str], weights: np.ndarray) -> None:
        self.cd = float(np.mean([r["log10_cd"] for r in train]))

    def predict(self, rows: list[dict]) -> dict:
        a = np.radians([r["aoa"] - r["alpha0_thin_deg"] for r in rows])
        return {"cl": 2 * np.pi * a, "log10_cd": np.full(len(rows), self.cd)}


class LGBMModel:
    name = "lgbm"
    params = dict(learning_rate=0.03, num_leaves=31, min_data_in_leaf=10, bagging_fraction=0.8,
                  bagging_freq=1, feature_fraction=0.9, seed=0, verbosity=-1)
    max_rounds = 3000

    def fit(self, train, val, cols, weights) -> None:
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise ConfigError("lightgbm이 없습니다: pip install -e \".[ml]\"") from exc
        self.cols = cols
        x, xv = _matrix(train, cols), _matrix(val, cols)
        self.models = {}
        for t in TARGETS:
            y, yv = np.array([r[t] for r in train]), np.array([r[t] for r in val])
            for kind, extra in (("mean", {"objective": "regression"}),
                                ("lo", {"objective": "quantile", "alpha": QUANTILES[0]}),
                                ("hi", {"objective": "quantile", "alpha": QUANTILES[1]})):
                dtrain = lgb.Dataset(x, y, weight=weights, free_raw_data=False)
                dval = lgb.Dataset(xv, yv, reference=dtrain)
                self.models[(t, kind)] = lgb.train(
                    {**self.params, **extra}, dtrain, num_boost_round=self.max_rounds, valid_sets=[dval],
                    callbacks=[lgb.early_stopping(100, verbose=False)])

    def predict(self, rows):
        x = _matrix(rows, self.cols)
        out = {}
        for t in TARGETS:
            pred = {k: self.models[(t, k)].predict(x, num_iteration=self.models[(t, k)].best_iteration)
                    for k in ("mean", "lo", "hi")}
            out[t] = pred["mean"]
            out[f"{t}_lo"], out[f"{t}_hi"] = np.minimum(pred["lo"], pred["hi"]), np.maximum(pred["lo"], pred["hi"])
        return out


class MLPEnsemble:
    name = "mlp"

    def __init__(self, opts: TrainOptions):
        self.opts = opts

    def fit(self, train, val, cols, weights) -> None:
        try:
            import torch
        except ImportError as exc:
            raise ConfigError("PyTorch가 없습니다: pip install -e \".[ml]\"") from exc
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        self.cols = cols
        x, xv = _matrix(train, cols), _matrix(val, cols)
        y = np.array([[r[t] for t in TARGETS] for r in train])
        yv = np.array([[r[t] for t in TARGETS] for r in val])
        self.xm, self.xs = x.mean(0), x.std(0) + 1e-12
        self.ym, self.ys = y.mean(0), y.std(0) + 1e-12
        tx = torch.tensor((x - self.xm) / self.xs, dtype=torch.float32)
        ty = torch.tensor((y - self.ym) / self.ys, dtype=torch.float32)
        tw = torch.tensor(weights / weights.mean(), dtype=torch.float32)
        vx = torch.tensor((xv - self.xm) / self.xs, dtype=torch.float32)
        vy = torch.tensor((yv - self.ym) / self.ys, dtype=torch.float32)
        self.nets, self.history = [], []
        for seed in range(self.opts.seed_offset, self.opts.seed_offset + self.opts.n_seeds):
            net, best = self._train_one(torch, seed, tx, ty, tw, vx, vy)
            self.nets.append(net)
            self.history.append(best)

    def refit(self, rows, weights) -> None:
        """train+val 전체로 시드마다 조기 종료 때의 최적 에폭 수만큼 다시 학습한다 (정규화 통계는 그대로)."""
        import torch

        x, y = _matrix(rows, self.cols), np.array([[r[t] for t in TARGETS] for r in rows])
        tx = torch.tensor((x - self.xm) / self.xs, dtype=torch.float32)
        ty = torch.tensor((y - self.ym) / self.ys, dtype=torch.float32)
        tw = torch.tensor(weights / weights.mean(), dtype=torch.float32)
        self.nets = [self._train_one(torch, h["seed"], tx, ty, tw, None, None, fixed_epochs=h["best_epoch"])[0]
                     for h in self.history]

    def _net(self, torch, n_in: int):
        layers, width = [], n_in
        for h in self.opts.hidden:
            layers += [torch.nn.Linear(width, h), torch.nn.SiLU()]
            width = h
        layers.append(torch.nn.Linear(width, len(TARGETS)))
        return torch.nn.Sequential(*layers)

    def _train_one(self, torch, seed, tx, ty, tw, vx, vy, fixed_epochs: int | None = None):
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed)
        net = self._net(torch, tx.shape[1])
        opt = torch.optim.Adam(net.parameters(), lr=self.opts.lr, weight_decay=1e-5)
        best, best_state, wait, best_epoch = math.inf, None, 0, 0
        n = len(tx)
        for epoch in range(fixed_epochs or self.opts.epochs):
            net.train()
            perm = torch.randperm(n, generator=gen)
            for i in range(0, n, self.opts.batch_size):
                idx = perm[i:i + self.opts.batch_size]
                loss = ((net(tx[idx]) - ty[idx]) ** 2).mean(1).mul(tw[idx]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            if fixed_epochs:
                continue
            net.eval()
            with torch.no_grad():
                v = float(((net(vx) - vy) ** 2).mean()) if len(vx) else float(loss)
            if v < best - 1e-6:
                best, wait, best_epoch = v, 0, epoch + 1
                best_state = {k: t.clone() for k, t in net.state_dict().items()}
            else:
                wait += 1
                if wait >= self.opts.patience:
                    break
        net.eval()
        if fixed_epochs:
            return net, {"seed": seed, "epochs": fixed_epochs}
        net.load_state_dict(best_state)
        return net, {"seed": seed, "val_loss": best, "epochs": epoch + 1, "best_epoch": best_epoch}

    def predict(self, rows):
        import torch

        x = torch.tensor((_matrix(rows, self.cols) - self.xm) / self.xs, dtype=torch.float32)
        with torch.no_grad():
            preds = np.stack([net(x).numpy() * self.ys + self.ym for net in self.nets])
        mean, std = preds.mean(0), preds.std(0)
        out = {}
        for k, t in enumerate(TARGETS):
            out[t] = mean[:, k]
            out[f"{t}_lo"], out[f"{t}_hi"] = mean[:, k] - Z_PI * std[:, k], mean[:, k] + Z_PI * std[:, k]
        return out


def thin_airfoil_cl(rows: list[dict]) -> np.ndarray:
    return 2 * np.pi * np.radians([r["aoa"] - r["alpha0_thin_deg"] for r in rows])


class Residual:
    """얇은 익형 이론 CL = 2π(α − α0)과의 차이만 학습한다 (개선 실험: 처음 보는 캠버로의 외삽).

    캠버에 따른 CL 이동은 α0가 설명하므로, 모델은 캠버 범위 밖에서도 크게 변하지 않는 보정분만 배운다.
    """

    def __init__(self, inner):
        self.inner, self.name = inner, inner.name

    @staticmethod
    def _shift(rows):
        return [dict(r, cl=r["cl"] - b) for r, b in zip(rows, thin_airfoil_cl(rows))]

    def fit(self, train, val, cols, weights) -> None:
        self.inner.fit(self._shift(train), self._shift(val), cols, weights)
        self.history = getattr(self.inner, "history", None)

    def refit(self, rows, weights) -> None:
        self.inner.refit(self._shift(rows), weights)

    def predict(self, rows):
        out, b = self.inner.predict(rows), thin_airfoil_cl(rows)
        for k in ("cl", "cl_lo", "cl_hi"):
            if k in out:
                out[k] = out[k] + b
        return out


# ---------------------------------------------------------------- 예측 구간 보정

def conformal_factors(rows: list[dict], preds: dict[str, np.ndarray]) -> dict[str, float]:
    """검증 세트로 예측 구간 폭의 보정 배수를 구한다 (split conformal, 정규화 점수).

    점수 s = |y − 구간 중심| / 구간 반폭. 배수 q = s의 ⌈(n+1)·0.9⌉/n 분위수이고, 구간을 중심 ± q·반폭으로
    바꾸면 검증 세트와 같은 분포의 케이스에서 포함률이 90% 이상이 된다. MLP 앙상블 표준편차(모델 간
    불일치만 반영)와 LightGBM 분위 회귀 모두 원래 구간이 좁게 나와 필요하다.
    """
    out = {}
    n = len(rows)
    level = min(1.0, math.ceil((n + 1) * PI_LEVEL) / n)
    for t in TARGETS:
        y = np.array([r[t] for r in rows])
        lo, hi = preds[f"{t}_lo"], preds[f"{t}_hi"]
        half = np.maximum((hi - lo) / 2, 1e-12)
        out[t] = float(np.quantile(np.abs(y - (hi + lo) / 2) / half, level, method="higher"))
    return out


def apply_conformal(preds: dict[str, np.ndarray], factors: dict[str, float]) -> dict[str, np.ndarray]:
    out = dict(preds)
    for t, q in factors.items():
        mid, half = (preds[f"{t}_hi"] + preds[f"{t}_lo"]) / 2, (preds[f"{t}_hi"] - preds[f"{t}_lo"]) / 2
        out[f"{t}_lo"], out[f"{t}_hi"] = mid - q * half, mid + q * half
    return out


MIN_REGIME_N = 10   # 90% 분위수가 최댓값(배수 = 최대 점수)이 되지 않는 최소 표본 수. 이보다 적으면 전체 배수를 쓴다


def predicted_regimes(rows: list[dict], cl: np.ndarray, window: float) -> np.ndarray:
    """모델이 예측한 CL 곡선의 최대 받음각으로 정한 유동 구간 (attached / near_stall / post_stall).

    CFD 정답의 구간(flow_regime)은 새 형상에서는 알 수 없으므로, 보정 그룹은 같은 규칙을 예측 CL에 적용해 정한다.
    """
    tmp = [{"shape": r["shape"], "reynolds": r["reynolds"], "aoa": r["aoa"], "cl": float(c), "conv_state": "p"}
           for r, c in zip(rows, cl)]
    mark_near_stall(tmp, window, {"p"})
    return np.array([flow_regime(t) for t in tmp])


def regime_conformal_factors(rows: list[dict], preds: dict[str, np.ndarray], window: float) -> dict[str, dict]:
    """유동 구간(예측 기준)별 conformal 배수 (Mondrian conformal). "all"은 표본이 부족한 구간의 대체값."""
    reg = predicted_regimes(rows, preds["cl"], window)
    out = {"all": conformal_factors(rows, preds)}
    for g in np.unique(reg):
        m = reg == g
        if m.sum() >= MIN_REGIME_N:
            out[str(g)] = conformal_factors([r for r, k in zip(rows, m) if k], {k: v[m] for k, v in preds.items()})
    return out


def apply_regime_conformal(rows: list[dict], preds: dict[str, np.ndarray], factors: dict[str, dict],
                           window: float) -> dict[str, np.ndarray]:
    reg = predicted_regimes(rows, preds["cl"], window)
    out = {k: v.copy() for k, v in preds.items()}
    for g in np.unique(reg):
        m = reg == g
        for k, v in apply_conformal({k: v[m] for k, v in preds.items()}, factors.get(str(g), factors["all"])).items():
            out[k][m] = v
    return out


# ---------------------------------------------------------------- 평가

class ShapeBootstrap:
    """형상 단위 부트스트랩: 형상을 복원 추출하고, 뽑힌 형상의 케이스 전체로 평균을 다시 계산한다.

    같은 형상의 받음각·Re 케이스는 서로 독립이 아니므로 케이스가 아니라 형상을 재표집한다.
    재표집은 (seed, key, 형상 집합)으로만 정해지므로 같은 분할·조건이면 모델·실행이 달라도 같은
    재표집을 쓴다. 두 모델의 오차 차이에 쓰면 짝지은(paired) 비교가 된다.
    """

    def __init__(self, shapes, key: str, seed: int = 0, n_boot: int = N_BOOT):
        names, self.index = np.unique(np.asarray(shapes, dtype=str), return_inverse=True)
        self.n_shapes = len(names)
        rng = np.random.default_rng([seed, zlib.crc32(key.encode("utf-8"))])
        self.weights = rng.multinomial(self.n_shapes, np.full(self.n_shapes, 1 / self.n_shapes), size=n_boot)
        self.counts = self.weights @ np.bincount(self.index, minlength=self.n_shapes)

    def samples(self, values) -> np.ndarray:
        """재표집마다의 평균 (n_boot개)."""
        sums = np.bincount(self.index, weights=np.asarray(values, float), minlength=self.n_shapes)
        return self.weights @ sums / self.counts

    def mean_ci(self, name: str, values) -> dict:
        point = float(np.mean(values))
        lo, hi = np.percentile(self.samples(values), [2.5, 97.5])
        # 형상이 1개면 모든 재표집이 같아 합산 순서 차이(마지막 자리)만 남으므로 점추정을 포함하도록 맞춘다
        return {name: point, f"{name}_lo95": min(float(lo), point), f"{name}_hi95": max(float(hi), point)}


def flow_regime(row: dict) -> str:
    """CFD CL 최대 받음각 기준 유동 구간: attached / near_stall / post_stall."""
    if row["near_stall"]:
        return "near_stall"
    if row.get("aoa_clmax") is not None and row["aoa"] > row["aoa_clmax"]:
        return "post_stall"
    return "attached"


def conditions(row: dict, train_states: set[str]) -> list[str]:
    out = [f"state={row['conv_state']}"]
    if row["conv_state"] in train_states:
        out += ["all", flow_regime(row)]
    return out


def evaluate(rows: list[dict], preds: dict[str, np.ndarray], model: str, train_states: set[str],
             seed: int = 0) -> list[dict]:
    groups: dict[tuple, list[int]] = {}
    for i, r in enumerate(rows):
        for cond in conditions(r, train_states):
            groups.setdefault((r["eval_split"], cond), []).append(i)
    metrics = []
    for (split, cond), idx in sorted(groups.items()):
        boot = ShapeBootstrap([rows[i]["shape"] for i in idx], f"{split}|{cond}", seed)
        entry = {"model": model, "split": split, "condition": cond, "n": len(idx), "n_shapes": boot.n_shapes}
        for t in TARGETS:
            y = np.array([rows[i][t] for i in idx])
            p = preds[t][idx]
            entry.update(boot.mean_ci(f"mae_{t}", np.abs(p - y)))
            if f"{t}_lo" in preds:
                lo, hi = preds[f"{t}_lo"][idx], preds[f"{t}_hi"][idx]
                entry[f"width{PI_TAG}_{t}"] = float(np.mean(hi - lo))
                entry.update(boot.mean_ci(f"cover{PI_TAG}_{t}", (y >= lo) & (y <= hi)))
        metrics.append(entry)
    return metrics


def count_only(rows: list[dict], model: str) -> list[dict]:
    """발산 케이스: 정답을 믿을 수 없어 학습·평가에서 빼고 분할별 건수만 보고한다 (기획서 라벨 규칙)."""
    out = []
    for split in EVAL_SPLITS:
        sub = [r for r in rows if r["eval_split"] == split]
        if sub:
            out.append({"model": model, "split": split, "condition": f"state={DIVERGED}",
                        "n": len(sub), "n_shapes": len({r["shape"] for r in sub})})
    return out


def _split_rows(rows: list[dict], ml: MLConfig, opts: TrainOptions) -> dict[str, list[dict]]:
    usable = set(ml.train_states)
    labeled = [r for r in rows if r.get("cl") is not None and r.get("log10_cd") is not None]
    ood_shapes = sorted({r["shape"] for r in labeled if r["split"] == "test_ood"})
    moved: set[str] = set()
    if opts.ood_train_fraction > 0 and ood_shapes:
        rng = np.random.default_rng(ml.seed)
        k = int(round(opts.ood_train_fraction * len(ood_shapes)))
        moved = set(rng.choice(ood_shapes, size=k, replace=False).tolist())
    for r in rows:
        r["eval_split"] = "train" if r["shape"] in moved else r["split"]
    # 발산은 건수만 보고 (train_states에 diverged를 직접 넣었으면 다른 상태처럼 학습·평가)
    count_diverged = DIVERGED not in usable
    scored = [r for r in labeled if not (count_diverged and r["conv_state"] == DIVERGED)]
    return {
        "train": [r for r in scored if r["eval_split"] == "train" and r["conv_state"] in usable],
        "val": [r for r in scored if r["eval_split"] == "val" and r["conv_state"] in usable],
        "eval": [r for r in scored if r["eval_split"] in EVAL_SPLITS],
        "diverged": [r for r in rows if count_diverged and r["conv_state"] == DIVERGED
                     and r["eval_split"] in EVAL_SPLITS],
        "moved": sorted(moved),
    }


def _weights(rows: list[dict], opts: TrainOptions) -> np.ndarray:
    w = np.array([opts.stall_weight if r["near_stall"] else 1.0 for r in rows])
    if opts.noise_scale > 0:
        w = w / (1 + np.array([float(r.get("conv_cl_std") or 0) for r in rows]) / opts.noise_scale)
    return w


def train(cfg: ProjectConfig, opts: TrainOptions) -> dict:
    ml = MLConfig.from_dict(cfg.ml)
    rows = load_dataset(dataset_dir(cfg) / "dataset.csv")
    if not rows:
        raise ConfigError("데이터셋이 비어 있습니다 (완료된 케이스가 없음).")
    cols = feature_columns(rows, opts.features)
    if opts.residual:
        for r in rows:
            r["aoa_eff"] = r["aoa"] - r["alpha0_thin_deg"]
        cols = cols + ["aoa_eff"]
    if opts.geom:
        missing = [c for c in GEOM_COLUMNS if c not in rows[0]]
        if missing:
            raise ConfigError(f"데이터셋에 {', '.join(missing)} 열이 없습니다. afs dataset을 다시 실행하세요.")
        cols = cols + list(GEOM_COLUMNS)
    parts = _split_rows(rows, ml, opts)
    train_rows, val_rows, eval_rows = parts["train"], parts["val"], parts["eval"]
    if not train_rows or not val_rows:
        raise ConfigError(f"학습/검증 케이스가 부족합니다 (train {len(train_rows)}, val {len(val_rows)}).")
    weights = _weights(train_rows, opts)

    name = opts.name or f"{opts.features}_h{'x'.join(map(str, opts.hidden))}"
    out_dir = cfg.output_dir / ML_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    usable = set(ml.train_states)

    makers = {"baseline": Baseline, "lgbm": LGBMModel, "mlp": lambda: MLPEnsemble(opts)}
    unknown = set(opts.models) - set(makers)
    if unknown:
        raise ConfigError(f"알 수 없는 모델: {', '.join(sorted(unknown))} ({', '.join(MODEL_NAMES)})")
    metrics, predictions, extra = [], {}, {}
    for m in opts.models:
        model = makers[m]()
        if opts.residual and m != "baseline":
            model = Residual(model)
        model.fit(train_rows, val_rows, cols, weights)
        # ponytail: 검증 세트는 조기 종료에도 쓰여 보정이 약간 낙관적일 수 있음. 엄밀히 하려면 보정용 분할을 따로 둘 것
        vp = model.predict(val_rows)   # conformal 배수는 재학습 전 모델(val을 보지 않은 모델)로 구한다
        if opts.refit and hasattr(model, "refit"):
            model.refit(train_rows + val_rows, _weights(train_rows + val_rows, opts))
        preds = model.predict(eval_rows)
        if f"{TARGETS[0]}_lo" in preds and opts.conformal != "none":
            if opts.conformal == "regime":
                factors = regime_conformal_factors(val_rows, vp, ml.near_stall_window)
                preds = apply_regime_conformal(eval_rows, preds, factors, ml.near_stall_window)
            else:
                factors = conformal_factors(val_rows, vp)
                preds = apply_conformal(preds, factors)
            extra.setdefault("conformal_factors", {})[m] = factors
        predictions[m] = preds
        entries = evaluate(eval_rows, preds, m, usable, ml.seed) + count_only(parts["diverged"], m)
        metrics += sorted(entries, key=lambda e: (EVAL_SPLITS.index(e["split"]), e["condition"]))
        if m == "mlp":
            extra["mlp_members"] = model.history

    from .dataset import _write_csv
    _write_csv(out_dir / "metrics.csv", metrics)
    carry = [k for k in rows[0] if k in CARRY_COLUMNS or k.startswith("yplus")]
    pred_rows = []
    for i, r in enumerate(eval_rows):
        row = {k: r[k] for k in ("case", "shape", "family", "eval_split", "aoa", "reynolds",
                                 "conv_state", "near_stall", "aoa_clmax", "cl", "log10_cd")}
        row.update({k: r.get(k) for k in carry})
        for m, p in predictions.items():
            for key, arr in p.items():
                row[f"{m}_{key}"] = float(arr[i])
        pred_rows.append(row)
    _write_csv(out_dir / "predictions.csv", pred_rows)
    (out_dir / "run.json").write_text(json.dumps({
        "options": asdict(opts), "features": cols, "targets": list(TARGETS),
        "n_train": len(train_rows), "n_val": len(val_rows),
        "n_train_shapes": len({r["shape"] for r in train_rows}),
        "pi_level": PI_LEVEL, "n_boot": N_BOOT, "n_diverged_excluded": len(parts["diverged"]),
        "ood_shapes_moved_to_train": parts["moved"], **extra,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    diverged = {s: sum(1 for r in parts["diverged"] if r["eval_split"] == s) for s in EVAL_SPLITS}
    return {"dir": out_dir, "metrics": metrics, "n_train": len(train_rows), "n_val": len(val_rows),
            "features": cols, "moved": parts["moved"], "diverged": diverged}


# ---------------------------------------------------------------- 실행 간 앙상블

def _ensemble_preds(members: list[dict], idx: list[int]) -> dict[str, np.ndarray]:
    """멤버 예측의 평균. 구간은 멤버 구간 끝점의 평균 (각 멤버의 보정을 그대로 물려받음)."""
    return {k: np.mean([members[i][k] for i in idx], axis=0) for k in members[idx[0]]}


def _val_score(rows: list[dict], preds: dict, val_mask: np.ndarray) -> float:
    """선택 기준: 검증 세트 MAE(CL) + MAE(log10 CD)."""
    return float(sum(np.mean(np.abs(preds[t][val_mask] - np.array([r[t] for r in rows])[val_mask])) for t in TARGETS))


def ensemble(cfg: ProjectConfig, runs: list[str], model: str = "mlp", select: bool = False,
             name: str | None = None) -> dict:
    """여러 학습 결과(runs/ml/<이름>/predictions.csv)의 예측을 평균해 평가한다 (afs ensemble).

    select면 검증 세트 점수로 앞으로 선택(greedy forward selection)한다: 빈 집합에서 시작해 검증 점수를
    가장 많이 낮추는 실행을 하나씩 더하고, 더 나아지지 않으면 멈춘다. test·test_ood는 선택에 쓰지 않는다.
    --refit으로 만든 실행은 val이 학습 데이터라 선택에 넣으면 안 된다.
    """
    ml = MLConfig.from_dict(cfg.ml)
    rows = load_dataset(dataset_dir(cfg) / "dataset.csv")
    by_case = {r["case"]: r for r in rows}
    preds_csv = []
    for run in runs:
        path = cfg.output_dir / ML_DIR / run / "predictions.csv"
        if not path.is_file():
            raise ConfigError(f"결과가 없습니다: {path}")
        info = json.loads((path.parent / "run.json").read_text(encoding="utf-8"))
        if select and info["options"].get("refit"):
            raise ConfigError(f"{run}은 --refit 실행이라 val로 고를 수 없습니다.")
        if info.get("ood_shapes_moved_to_train"):
            raise ConfigError(f"{run}은 test_ood 일부를 학습에 썼습니다. 같은 평가 케이스가 아니라 섞을 수 없습니다.")
        import csv
        with path.open(encoding="utf-8-sig", newline="") as f:
            preds_csv.append({r["case"]: r for r in csv.DictReader(f)})
    cases = [c for c in preds_csv[0] if all(c in p for p in preds_csv) and c in by_case]
    eval_rows = [dict(by_case[c], eval_split=by_case[c]["split"]) for c in cases]
    keys = [k[len(model) + 1:] for k in next(iter(preds_csv[0].values())) if k.startswith(f"{model}_")]
    if not keys:
        raise ConfigError(f"predictions.csv에 {model}_* 열이 없습니다.")
    members = [{k: np.array([float(p[c][f"{model}_{k}"]) for c in cases]) for k in keys} for p in preds_csv]

    usable = set(ml.train_states)
    val_mask = np.array([r["split"] == "val" and r["conv_state"] in usable for r in eval_rows])
    scores = {run: _val_score(eval_rows, m, val_mask) for run, m in zip(runs, members)}
    chosen = list(range(len(runs)))
    if select:
        chosen, best = [], math.inf
        while True:
            cand = [(_val_score(eval_rows, _ensemble_preds(members, chosen + [i]), val_mask), i)
                    for i in range(len(runs)) if i not in chosen]
            if not cand or min(cand)[0] >= best - 1e-6:
                break
            best, pick = min(cand)
            chosen.append(pick)
    preds = _ensemble_preds(members, chosen)
    picked = [runs[i] for i in chosen]
    metrics = evaluate([r for r in eval_rows if r["conv_state"] in usable],
                       {k: v[[r["conv_state"] in usable for r in eval_rows]] for k, v in preds.items()},
                       "ensemble", usable, ml.seed)

    out_dir = cfg.output_dir / ML_DIR / (name or "ensemble")
    out_dir.mkdir(parents=True, exist_ok=True)
    from .dataset import _write_csv
    _write_csv(out_dir / "metrics.csv", metrics)
    _write_csv(out_dir / "predictions.csv", [
        {**{k: r[k] for k in ("case", "shape", "family", "eval_split", "aoa", "reynolds", "conv_state",
                              "near_stall", "aoa_clmax", "cl", "log10_cd")},
         **{f"ensemble_{k}": float(v[i]) for k, v in preds.items()}} for i, r in enumerate(eval_rows)])
    (out_dir / "run.json").write_text(json.dumps({
        "ensemble_of": picked, "candidates": runs, "model": model, "select": select,
        "val_score_each": scores, "val_score": _val_score(eval_rows, preds, val_mask),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"dir": out_dir, "metrics": metrics, "chosen": picked, "scores": scores,
            "val_score": _val_score(eval_rows, preds, val_mask)}
