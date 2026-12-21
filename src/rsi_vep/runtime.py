"""Harness 确定性执行器：把结构化配置编译为可拟合的循证判读器。

协议
----
    rt = HarnessRuntime(harness).fit(train_df, y_train)
    proba = rt.predict_proba(eval_df)      # 致病概率
    pred  = rt.predict(eval_df)            # 二值判读（0=benign, 1=pathogenic）

设计要点
--------
* 全流程固定 random_state=0，同一配置在同一数据划分上结果完全可复现；
* fit 只在传入的 train_df 上统计中位数/分位数/标准化参数与阈值；
* eval_df 只提供证据列，永远不会把标签传给 harness。
"""
from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")


def _safe_std(x: np.ndarray) -> np.ndarray:
    sd = np.std(x, axis=0)
    return np.where(sd > 1e-12, sd, 1.0)


class HarnessRuntime:
    def __init__(self, harness: dict[str, Any]):
        self.h = harness
        self.evidence: list[str] = list(harness["evidence"])
        # 兼容外部直接传入未归一化配置
        self.model_type: str = harness["model"]["type"]
        self.params: dict[str, Any] = dict(harness["model"]["params"])
        self.threshold: float = float(harness["decision"]["threshold"])

    # ------------------------------------------------------------------ #
    # 特征构建
    # ------------------------------------------------------------------ #
    def _fit_preprocessor(self, raw: np.ndarray) -> None:
        pp = self.h["preprocess"]
        self.raw_median = np.nanmedian(raw, axis=0)
        self.raw_median = np.where(np.isnan(self.raw_median), 0.0, self.raw_median)
        X0 = np.where(np.isnan(raw), self.raw_median, raw)
        # 派生特征使用的 z 标准化参数
        self.z_mean = X0.mean(axis=0)
        self.z_std = _safe_std(X0)
        # 经验分布（用于 rank_mean）
        self.sorted_cols = [np.sort(X0[:, j]) for j in range(X0.shape[1])]

        self.qt = None
        self.scaler = None
        self.clip_bounds = None
        if pp["rank_transform"]:
            n_q = min(1000, X0.shape[0])
            self.qt = QuantileTransformer(
                n_quantiles=n_q, output_distribution="normal", subsample=100000, random_state=0
            )
            self.qt.fit(X0)
        else:
            Xt = X0
            if pp["clip"] is not None:
                lo_q, hi_q = pp["clip"]
                self.clip_bounds = np.quantile(Xt, [lo_q, hi_q], axis=0)
                Xt = np.clip(Xt, self.clip_bounds[0], self.clip_bounds[1])
            if pp["standardize"]:
                self.scaler = StandardScaler()
                self.scaler.fit(Xt)
        self._X0_train = X0

    def _transform(self, raw: np.ndarray) -> np.ndarray:
        X0 = np.where(np.isnan(raw), self.raw_median, raw)
        pp = self.h["preprocess"]
        if pp["rank_transform"]:
            Xt = self.qt.transform(X0)
        else:
            Xt = X0
            if pp["clip"] is not None:
                Xt = np.clip(Xt, self.clip_bounds[0], self.clip_bounds[1])
            if pp["standardize"]:
                Xt = self.scaler.transform(Xt)
        return Xt

    def _derived(self, raw: np.ndarray) -> np.ndarray:
        if not self.h.get("derived"):
            return np.zeros((raw.shape[0], 0))
        X0 = np.where(np.isnan(raw), self.raw_median, raw)
        z = (X0 - self.z_mean) / self.z_std
        feats: list[np.ndarray] = []
        for name in self.h["derived"]:
            if name == "z_max":
                feats.append(z.max(axis=1, keepdims=True))
            elif name == "z_mean":
                feats.append(z.mean(axis=1, keepdims=True))
            elif name == "z_min":
                feats.append(z.min(axis=1, keepdims=True))
            elif name == "z_top3":
                k = min(3, z.shape[1])
                feats.append(np.sort(z, axis=1)[:, -k:].mean(axis=1, keepdims=True))
            elif name == "z_bottom3":
                k = min(3, z.shape[1])
                feats.append(np.sort(z, axis=1)[:, :k].mean(axis=1, keepdims=True))
            elif name == "z_std":
                feats.append(z.std(axis=1, keepdims=True))
            elif name == "vote_pos_1":
                feats.append((z > 1.0).sum(axis=1, keepdims=True).astype(float))
            elif name == "vote_pos_2":
                feats.append((z > 2.0).sum(axis=1, keepdims=True).astype(float))
            elif name == "vote_neg_1":
                feats.append((z < -1.0).sum(axis=1, keepdims=True).astype(float))
            elif name == "rank_mean":
                ranks = []
                for j in range(X0.shape[1]):
                    col = self.sorted_cols[j]
                    r = np.searchsorted(col, X0[:, j], side="right") / len(col)
                    ranks.append(r)
                feats.append(np.mean(ranks, axis=0)[:, None])
            else:  # pragma: no cover
                raise ValueError(f"未知 derived 特征 {name}")
        return np.hstack(feats)

    def _design_matrix(self, raw: np.ndarray) -> np.ndarray:
        Xt = self._transform(raw)
        D = self._derived(raw)
        if D.shape[1] > 0:
            return np.hstack([Xt, D])
        return Xt

    # ------------------------------------------------------------------ #
    # 模型构建
    # ------------------------------------------------------------------ #
    def _make_estimator(self, kind: str, X_fitted_dim: int) -> Any:
        cw = self.h["decision"]["class_weight"]
        p = self.params
        if kind == "logistic":
            return LogisticRegression(C=float(p.get("C", 1.0)), max_iter=3000, class_weight=cw)
        if kind == "tree":
            return DecisionTreeClassifier(
                max_depth=int(p.get("max_depth", 5)),
                min_samples_leaf=int(p.get("min_samples_leaf", 20)),
                class_weight=cw,
                random_state=0,
            )
        if kind == "gradient_boosting":
            kwargs: dict[str, Any] = dict(
                max_iter=int(p.get("max_iter", 200)),
                learning_rate=float(p.get("learning_rate", 0.08)),
                max_depth=int(p.get("max_depth", 4)),
                min_samples_leaf=int(p.get("min_samples_leaf", 40)),
                l2_regularization=float(p.get("l2_regularization", 0.0)),
                random_state=0,
                early_stopping=False,
            )
            try:
                return HistGradientBoostingClassifier(class_weight=cw, **kwargs)
            except TypeError:  # 旧版 sklearn 无 class_weight
                return HistGradientBoostingClassifier(**kwargs)
        if kind == "random_forest":
            return RandomForestClassifier(
                n_estimators=int(p.get("n_estimators", 200)),
                max_depth=int(p.get("max_depth", 10)),
                min_samples_leaf=int(p.get("min_samples_leaf", 5)),
                class_weight=cw,
                random_state=0,
                n_jobs=-1,
            )
        if kind == "mlp":
            return MLPClassifier(
                hidden_layer_sizes=tuple(int(x) for x in p.get("hidden", [64, 32])),
                alpha=float(p.get("alpha", 1e-3)),
                max_iter=int(p.get("max_iter", 200)),
                early_stopping=True,
                n_iter_no_change=15,
                random_state=0,
            )
        raise ValueError(f"未知子模型 {kind}")

    def _build_model(self, dim: int) -> Any:
        p = self.params
        if self.model_type in ("logistic", "tree", "gradient_boosting", "random_forest", "mlp"):
            return self._make_estimator(self.model_type, dim)
        if self.model_type == "ensemble":
            return _EnsembleEstimator(
                member_a=p["member_a"],
                member_b=p["member_b"],
                weight_a=float(p.get("weight_a", 0.5)),
                C=float(p.get("C", 1.0)),
                max_iter=int(p.get("max_iter", 200)),
                learning_rate=float(p.get("learning_rate", 0.08)),
                max_depth=int(p.get("max_depth", 4)),
                cw=self.h["decision"]["class_weight"],
            )
        raise ValueError(f"模型 {self.model_type} 不需要构建 sklearn estimator")

    # ------------------------------------------------------------------ #
    # 拟合与预测
    # ------------------------------------------------------------------ #
    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "HarnessRuntime":
        t0 = time.time()
        raw = df[self.evidence].to_numpy(dtype=float)
        y = np.asarray(y).astype(int)
        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            raise ValueError("训练标签必须包含两类")

        if self.model_type == "single_threshold":
            self.raw_median = np.nanmedian(raw, axis=0) if raw.size else np.zeros(len(self.evidence))
            self.raw_median = np.where(np.isnan(self.raw_median), 0.0, self.raw_median)
            p_self = self._single_proba(raw)
            self.threshold = self._resolve_threshold(p_self, y)
        elif self.model_type == "weighted_sum":
            self._fit_preprocessor(raw)
            X = self._transform(raw)
            w = self.params["weights"]
            coef = np.array([float(w.get(name, 0.0)) for name in self.evidence])
            logits = X @ coef + float(self.params.get("intercept", 0.0))
            p_self = expit(logits)
            self.threshold = self._resolve_threshold(p_self, y)
        else:
            self._fit_preprocessor(raw)
            X = self._design_matrix(raw)
            self._calibrator = None
            self._use_calibrator = bool(self.h["decision"]["calibrate"])
            if self._use_calibrator:
                from sklearn.isotonic import IsotonicRegression
                from sklearn.model_selection import StratifiedKFold

                oof = np.zeros(len(y), dtype=float)
                skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
                for tr_idx, va_idx in skf.split(X, y):
                    est = self._build_model(X.shape[1])
                    est.fit(X[tr_idx], y[tr_idx])
                    oof[va_idx] = est.predict_proba(X[va_idx])[:, 1]
                self._calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(oof, y)
            self.model_ = self._build_model(X.shape[1])
            self.model_.fit(X, y)
            p_self = self._apply_calibration(self.model_.predict_proba(X)[:, 1])
            self.threshold = self._resolve_threshold(p_self, y)
        self.fit_seconds_ = round(time.time() - t0, 3)
        return self

    def _apply_calibration(self, proba: np.ndarray) -> np.ndarray:
        if getattr(self, "_use_calibrator", False) and getattr(self, "_calibrator", None) is not None:
            return np.clip(self._calibrator.predict(proba), 0.002, 0.998)
        return proba

    def _single_proba(self, raw: np.ndarray) -> np.ndarray:
        p = self.params
        j = self.evidence.index(p["score"])
        x = np.where(np.isnan(raw[:, j]), self.raw_median[j], raw[:, j])
        margin = p["direction"] * (x - float(p["value"]))
        return expit(2.0 * margin)

    def _resolve_threshold(self, p_train: np.ndarray, y_train: np.ndarray) -> float:
        fixed = float(self.h["decision"]["threshold"])
        if self.h["decision"]["threshold_mode"] != "tune":
            return fixed
        grid = np.unique(
            np.concatenate(
                [
                    np.linspace(0.05, 0.95, 91),
                    np.quantile(p_train, np.linspace(0.05, 0.95, 91)),
                ]
            )
        )
        best_t, best_f = fixed, -1.0
        for t in grid:
            pred = (p_train >= t).astype(int)
            f = f1_score(y_train, pred, average="macro")
            if f > best_f + 1e-12 or (abs(f - best_f) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)):
                best_t, best_f = float(t), float(f)
        return round(best_t, 4)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        raw = df[self.evidence].to_numpy(dtype=float)
        if self.model_type == "single_threshold":
            return self._single_proba(raw)
        if self.model_type == "weighted_sum":
            X = self._transform(raw)
            coef = np.array([float(self.params["weights"].get(name, 0.0)) for name in self.evidence])
            return expit(X @ coef + float(self.params.get("intercept", 0.0)))
        X = self._design_matrix(raw)
        return self._apply_calibration(self.model_.predict_proba(X)[:, 1])

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df) >= self.threshold).astype(int)


class _EnsembleEstimator(BaseEstimator):
    """两成员软投票集成（自包含、可被 sklearn.clone 克隆）。"""

    def __init__(
        self,
        member_a: str = "logistic",
        member_b: str = "gradient_boosting",
        weight_a: float = 0.5,
        C: float = 1.0,
        max_iter: int = 200,
        learning_rate: float = 0.08,
        max_depth: int = 4,
        cw: str | None = None,
    ):
        self.member_a = member_a
        self.member_b = member_b
        self.weight_a = weight_a
        self.C = C
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.cw = cw

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {
            "member_a": self.member_a,
            "member_b": self.member_b,
            "weight_a": self.weight_a,
            "C": self.C,
            "max_iter": self.max_iter,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "cw": self.cw,
        }

    def set_params(self, **kwargs: Any) -> "_EnsembleEstimator":
        for k, v in kwargs.items():
            setattr(self, k, v)
        return self

    def _build_member(self, kind: str) -> Any:
        if kind == "logistic":
            return LogisticRegression(C=float(self.C), max_iter=3000, class_weight=self.cw)
        if kind == "random_forest":
            return RandomForestClassifier(
                n_estimators=200, max_depth=10, min_samples_leaf=5, class_weight=self.cw,
                random_state=0, n_jobs=-1,
            )
        if kind == "gradient_boosting":
            kwargs: dict[str, Any] = dict(
                max_iter=int(self.max_iter), learning_rate=float(self.learning_rate),
                max_depth=int(self.max_depth), min_samples_leaf=40, l2_regularization=0.0,
                random_state=0, early_stopping=False,
            )
            try:
                return HistGradientBoostingClassifier(class_weight=self.cw, **kwargs)
            except TypeError:
                return HistGradientBoostingClassifier(**kwargs)
        raise ValueError(f"未知集成成员 {kind}")

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_EnsembleEstimator":
        self.est_a_ = self._build_member(self.member_a)
        self.est_b_ = self._build_member(self.member_b)
        self.classes_ = np.unique(y)
        self.n_features_in_ = int(X.shape[1])
        self.est_a_.fit(X, y)
        self.est_b_.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        pa = self.est_a_.predict_proba(X)[:, 1]
        pb = self.est_b_.predict_proba(X)[:, 1]
        p = self.weight_a * pa + (1.0 - self.weight_a) * pb
        return np.column_stack([1.0 - p, p])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def run_harness(
    harness: dict[str, Any],
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    eval_df: pd.DataFrame,
) -> dict[str, Any]:
    """拟合并预测，返回概率与元信息；异常时返回 error 字段。"""
    t0 = time.time()
    try:
        rt = HarnessRuntime(harness).fit(train_df, y_train)
        proba = rt.predict_proba(eval_df)
        pred = (proba >= rt.threshold).astype(int)
        return {
            "proba": proba,
            "pred": pred,
            "threshold": float(rt.threshold),
            "fit_seconds": float(rt.fit_seconds_),
            "total_seconds": round(time.time() - t0, 3),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "proba": None,
            "pred": None,
            "threshold": None,
            "fit_seconds": None,
            "total_seconds": round(time.time() - t0, 3),
            "error": f"{type(exc).__name__}: {exc}",
        }
