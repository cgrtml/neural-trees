"""
Equal-size audits of interpretable models.

The protocol of the equal-size audit, as a tool:

* `size` counts a fitted model in the unit that makes families comparable:
  nonzero decision weights for oblique trees, linear models and networks,
  splits for axis-aligned trees and tree sums (one weight each), and score
  cells for additive models. A soft tree with 16 oblique gates is not a
  16-split model; `size` says how many weights those gates hold.
* `reading_cost` measures what one prediction touches: the number of trees,
  the deepest tree, and the split tests a row passes through.
* `paired` and `holm` are the paired statistics of the audit: mean difference
  over cells, a bootstrap interval, wins and losses, a Wilcoxon signed-rank
  test and Holm's step-down adjustment.
* `Audit` runs a whole comparison. Models are compared at the same budget on
  selection rows as often as one likes; the hypotheses, the models and the
  cell names are then frozen into a lock file with a hash, and the test rows
  are scored once. A second test run, or a run whose plan differs from the
  frozen one, raises `AuditLockError`.

The lock file is a record, not a security boundary: anyone can delete it. Its
use is to make the order of events (plan, then test) checkable afterwards,
and to stop an accidental second look at the test rows.

Example
-------
>>> from sklearn.tree import DecisionTreeClassifier
>>> from neural_trees.audit import Audit, Cell
>>> audit = Audit("audit.lock.json")                        # doctest: +SKIP
>>> audit.add("cart", lambda k, seed: DecisionTreeClassifier(
...     max_leaf_nodes=k + 1, random_state=seed), budgets=[16, 64])  # doctest: +SKIP
>>> audit.hypothesis("H1", "cart@64", "cart@16", metric="accuracy")   # doctest: +SKIP
>>> audit.select(cells)                                    # doctest: +SKIP
>>> audit.freeze(cells=[c.name for c in cells])            # doctest: +SKIP
>>> report = audit.test(cells)                             # doctest: +SKIP
>>> print(report.to_markdown())                            # doctest: +SKIP
"""

from __future__ import annotations

import datetime
import hashlib
import json
import pathlib
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = [
    "Audit",
    "AuditLockError",
    "Cell",
    "Hypothesis",
    "PairedResult",
    "Report",
    "Size",
    "holm",
    "paired",
    "reading_cost",
    "register_size",
    "size",
]

UNITS = ("weights", "splits", "cells")


# --------------------------------------------------------------------------- size


@dataclass(frozen=True)
class Size:
    """A model's size in the unit of its family.

    ``unit`` is ``"weights"`` (nonzero decision weights), ``"splits"``
    (axis-aligned splits, each one weight, so comparable with ``"weights"``)
    or ``"cells"`` (score cells of an additive model, not comparable with
    the other two). ``detail`` holds the parts the value was summed from.
    """

    unit: str
    value: int
    detail: Dict[str, Any] = field(default_factory=dict)

    def comparable_with(self, other: Size) -> bool:
        """Whether the two sizes share a unit (weights and splits do)."""
        flat = {"weights": "w", "splits": "w", "cells": "c"}
        return flat[self.unit] == flat[other.unit]


_REGISTRY: List[Tuple[Callable[[Any], bool], Callable[[Any], Size]]] = []


def register_size(match: Union[type, Callable[[Any], bool]], fn: Callable[[Any], Size]) -> None:
    """Teach `size` a model family.

    ``match`` is a class (instances and subclasses match) or a predicate on
    the fitted model; ``fn`` returns its `Size`. Registered rules are tried
    before the built-in ones, the most recent first.
    """
    predicate: Callable[[Any], bool]
    if isinstance(match, type):
        cls = match
        predicate = lambda m: isinstance(m, cls)  # noqa: E731
    else:
        predicate = match
    _REGISTRY.insert(0, (predicate, fn))


def _nonzero(a: Any, tol: float = 1e-8) -> int:
    return int((np.abs(np.asarray(a, dtype=np.float64)) > tol).sum())


def _sklearn_tree_splits(t: Any) -> int:
    return int(t.tree_.node_count - t.tree_.n_leaves)


def size(model: Any) -> Size:
    """Size of a fitted model in the unit of its family.

    Supported: the soft and hard trees of this library (nonzero gate weights
    over the active gates), `MultivariateDecisionTree` (nonzero hyperplane
    weights), `Distilled` and `DistilledForest` (their students),
    `DistilledFIGS` and imodels FIGS (splits), scikit-learn trees and tree
    ensembles (splits), linear models (nonzero coefficients), `MLPClassifier`
    and `MLPRegressor` (nonzero weights, biases not counted), XGBoost and
    LightGBM (splits) and interpret's EBM (score cells). Anything else raises
    `TypeError`; use `register_size` for it.
    """
    for predicate, fn in _REGISTRY:
        if predicate(model):
            return fn(model)

    # this library ---------------------------------------------------------
    if hasattr(model, "teacher_") and hasattr(model, "student_"):          # Distilled
        s = size(model.student_)
        return Size(s.unit, s.value, {"student": type(model.student_).__name__, **s.detail})
    if hasattr(model, "teacher_") and hasattr(model, "estimators_"):       # DistilledForest
        parts = [size(e) for e in model.estimators_]
        return Size(parts[0].unit, sum(p.value for p in parts), {"students": len(parts)})
    if hasattr(model, "figs_"):                                            # DistilledFIGS
        per = [int(f.complexity_) for f in model.figs_]
        return Size("splits", sum(per), {"per_class_model": per})
    if hasattr(model, "model_") and hasattr(model.model_, "gates") and hasattr(model.model_, "is_split"):
        W = model.model_.gates.weight.detach().cpu().numpy()               # SoftDecisionTree(Regressor)
        act = model.model_.is_split.detach().cpu().numpy().astype(bool)
        return Size("weights", _nonzero(W[act]), {"active_gates": int(act.sum())})
    if hasattr(model, "weights_") and hasattr(model, "is_split_"):         # NumpySoftTree, HardDecisionTree
        act = np.asarray(model.is_split_, dtype=bool)
        return Size("weights", _nonzero(np.asarray(model.weights_)[act]), {"active_gates": int(act.sum())})
    if hasattr(model, "get_split_weights") and hasattr(model, "root_"):    # MultivariateDecisionTree
        ws = model.get_split_weights()
        return Size("weights", sum(_nonzero(w) for w, _ in ws), {"active_gates": len(ws)})

    # other libraries, by duck type so none of them is imported here -------
    if hasattr(model, "trees_") and hasattr(model, "complexity_"):         # imodels FIGS
        return Size("splits", int(model.complexity_), {"trees": len(model.trees_)})
    if hasattr(model, "term_scores_"):                                     # interpret EBM
        per = [int(np.asarray(t).size) for t in model.term_scores_]
        return Size("cells", sum(per), {"terms": len(per)})
    if hasattr(model, "get_booster"):                                      # XGBoost
        df = model.get_booster().trees_to_dataframe()
        return Size("splits", int((df["Feature"] != "Leaf").sum()), {"trees": int(df["Tree"].nunique())})
    if hasattr(model, "booster_") and hasattr(model.booster_, "dump_model"):  # LightGBM
        info = model.booster_.dump_model()["tree_info"]
        return Size("splits", int(sum(t["num_leaves"] - 1 for t in info)), {"trees": len(info)})
    if hasattr(model, "tree_") and hasattr(model.tree_, "n_leaves"):       # sklearn tree
        return Size("splits", _sklearn_tree_splits(model), {"trees": 1})
    if hasattr(model, "estimators_"):                                      # sklearn tree ensembles
        trees = [t for t in np.asarray(model.estimators_, dtype=object).ravel() if hasattr(t, "tree_")]
        if trees:
            return Size("splits", sum(_sklearn_tree_splits(t) for t in trees), {"trees": len(trees)})
    if hasattr(model, "coefs_"):                                           # sklearn MLP
        return Size("weights", sum(_nonzero(c) for c in model.coefs_), {"layers": len(model.coefs_)})
    if hasattr(model, "coef_"):                                            # linear models
        return Size("weights", _nonzero(model.coef_), {})
    raise TypeError(f"size() does not know {type(model).__name__}; teach it with register_size()")


# --------------------------------------------------------------------------- reading cost


def _figs_cost(trees: Sequence[Any], X: np.ndarray) -> Tuple[int, int, np.ndarray]:
    tests = np.zeros(len(X))

    def walk(node: Any, idx: np.ndarray, depth: int) -> None:
        if len(idx) == 0:
            return
        if node.left is None and node.right is None:
            tests[idx] += depth
            return
        go_left = X[idx, node.feature] <= node.threshold
        for child, sub in ((node.left, idx[go_left]), (node.right, idx[~go_left])):
            if child is None:          # imodels then predicts with this node's value
                tests[sub] += depth + 1
            else:
                walk(child, sub, depth + 1)

    def deepest(node: Any) -> int:
        if node is None or (node.left is None and node.right is None):
            return 0
        return 1 + max(deepest(node.left), deepest(node.right))

    for t in trees:
        walk(t, np.arange(len(X)), 0)
    return len(trees), max((deepest(t) for t in trees), default=0), tests


def reading_cost(model: Any, X: Any) -> Dict[str, float]:
    """What a prediction touches: trees, deepest tree, split tests per row.

    ``tests_per_row`` is the mean, over the rows of ``X``, of the number of
    split tests a row passes through, summed over the trees of the model.
    Supported: imodels FIGS, `DistilledFIGS`, scikit-learn trees and tree
    ensembles. Other models raise `TypeError`.
    """
    X = np.asarray(X, dtype=np.float64)
    if hasattr(model, "figs_"):
        trees = [t for f in model.figs_ for t in f.trees_]
        n, d, tests = _figs_cost(trees, X)
    elif hasattr(model, "trees_") and hasattr(model, "complexity_"):
        n, d, tests = _figs_cost(model.trees_, X)
    else:
        if hasattr(model, "tree_") and hasattr(model.tree_, "n_leaves"):
            trees = [model]
        elif hasattr(model, "estimators_"):
            trees = [t for t in np.asarray(model.estimators_, dtype=object).ravel() if hasattr(t, "tree_")]
        else:
            trees = []
        if not trees:
            raise TypeError(f"reading_cost() does not know {type(model).__name__}")
        tests = np.zeros(len(X))
        for t in trees:
            path = t.decision_path(X.astype(np.float32))
            tests += np.asarray(path.sum(axis=1)).ravel() - 1      # nodes on the path minus the leaf
        n, d = len(trees), max(int(t.get_depth()) for t in trees)
    return {"trees": int(n), "deepest": int(d), "tests_per_row": float(tests.mean()) if len(tests) else 0.0}


# --------------------------------------------------------------------------- statistics


@dataclass(frozen=True)
class PairedResult:
    """Paired comparison over cells, first minus second."""

    mean: float
    lo: float
    hi: float
    wins: int
    losses: int
    n: int
    p: float


def paired(a: Sequence[float], b: Sequence[float], n_boot: int = 10_000, seed: int = 0,
           scale: float = 1.0) -> PairedResult:
    """Mean of ``a - b`` with a 95% bootstrap interval and a Wilcoxon test.

    ``scale`` multiplies the differences (100 turns accuracies into points).
    The p value is the two-sided Wilcoxon signed-rank test (1.0 when every
    difference is zero).
    """
    from scipy.stats import wilcoxon

    d = (np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) * scale
    if d.ndim != 1 or len(d) < 2:
        raise ValueError("paired() needs two equal-length sequences of at least two values")
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    return PairedResult(float(d.mean()), float(lo), float(hi), int((d > 0).sum()), int((d < 0).sum()), len(d), p)


def holm(p: Sequence[float]) -> np.ndarray:
    """Holm's step-down adjustment of a family of p values."""
    q = np.asarray(p, dtype=np.float64)
    order = np.argsort(q)
    adj = np.empty(len(q))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(q) - rank) * q[i]))
        adj[i] = running
    return adj


# --------------------------------------------------------------------------- audit


class AuditLockError(RuntimeError):
    """The test rows were already scored, or the plan differs from the frozen one."""


@dataclass
class Cell:
    """One table and seed: training rows, optional selection rows, test rows."""

    name: str
    X_train: Any
    y_train: Any
    X_test: Any
    y_test: Any
    X_sel: Any = None
    y_sel: Any = None
    seed: int = 0


@dataclass(frozen=True)
class Hypothesis:
    """``a`` minus ``b`` in ``metric`` is positive; models are ``"name@budget"``."""

    name: str
    a: str
    b: str
    metric: str = "accuracy"
    family: str = "main"
    alpha: float = 0.05


def _fingerprint(*arrays: Any) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a))
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _scores(model: Any, X: Any, y: Any) -> Dict[str, float]:
    from sklearn.metrics import roc_auc_score

    P = np.asarray(model.predict_proba(X), dtype=np.float64)
    y = np.asarray(y)
    classes = np.asarray(model.classes_)
    acc = float((classes[P.argmax(1)] == y).mean())
    if P.shape[1] == 2:
        auc = float(roc_auc_score(y == classes[1], P[:, 1]))
    else:
        P = P / np.where(P.sum(1, keepdims=True) > 0, P.sum(1, keepdims=True), 1.0)
        auc = float(roc_auc_score(y, P, multi_class="ovr", labels=classes))
    return {"accuracy": acc, "auc": auc}


@dataclass
class Report:
    """Records of a run and, for a test run, the hypothesis results."""

    stage: str
    records: List[Dict[str, Any]]
    results: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def table(self) -> List[Dict[str, Any]]:
        """Mean metric and size per model and budget over the cells."""
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for r in self.records:
            groups.setdefault(r["model"], []).append(r)
        rows = []
        for key, rs in groups.items():
            rows.append({"model": key, "cells": len(rs), "size": float(np.mean([r["size"] for r in rs])),
                         "unit": rs[0]["unit"], "accuracy": float(np.mean([r["accuracy"] for r in rs])),
                         "auc": float(np.mean([r["auc"] for r in rs]))})
        return rows

    def to_markdown(self) -> str:
        lines = [f"## {self.stage} rows", "", "| model | cells | size | unit | accuracy | AUC |", "|---|---|---|---|---|---|"]
        for r in self.table():
            lines.append(f"| {r['model']} | {r['cells']} | {r['size']:.0f} | {r['unit']} | "
                         f"{r['accuracy'] * 100:.2f} | {r['auc'] * 100:.2f} |")
        if self.results:
            lines += ["", "| hypothesis | difference | mean | 95% interval | w/l | p | Holm p | holds |",
                      "|---|---|---|---|---|---|---|---|"]
            for h in self.results:
                lines.append(f"| {h['name']} | {h['a']} - {h['b']} ({h['metric']}) | {h['mean']:+.2f} | "
                             f"[{h['lo']:+.2f}, {h['hi']:+.2f}] | {h['wins']}/{h['losses']} | {h['p']:.2g} | "
                             f"{h['p_holm']:.2g} | {'yes' if h['holds'] else 'no'} |")
        if self.warnings:
            lines += [""] + [f"- {w}" for w in self.warnings]
        return "\n".join(lines) + "\n"


class Audit:
    """Equal-size comparison with selection rows and a one-time test.

    Parameters
    ----------
    path : str or Path
        The lock file. `freeze` writes the plan there; `test` refuses to run
        when the file already records a test, and records the results in it.
    size_tolerance : float, default=0.1
        A hypothesis compares two models at their budgets. When their realized
        sizes differ by more than this fraction (FIGS, for one, can stop
        before its budget), the report says so.
    """

    METRICS = ("accuracy", "auc")

    def __init__(self, path: Union[str, pathlib.Path], size_tolerance: float = 0.1):
        self.path = pathlib.Path(path)
        self.size_tolerance = float(size_tolerance)
        self._models: Dict[str, Tuple[Callable[[int, int], Any], List[int]]] = {}
        self._hypotheses: List[Hypothesis] = []

    # plan ------------------------------------------------------------------
    def add(self, name: str, factory: Callable[[int, int], Any], budgets: Sequence[int]) -> Audit:
        """A model family: ``factory(budget, seed)`` returns an unfitted estimator."""
        if "@" in name:
            raise ValueError("model names cannot contain '@'")
        if name in self._models:
            raise ValueError(f"model {name!r} is already added")
        budgets = [int(b) for b in budgets]
        if not budgets or any(b < 1 for b in budgets):
            raise ValueError("budgets must be positive integers")
        self._models[name] = (factory, budgets)
        return self

    def hypothesis(self, name: str, a: str, b: str, metric: str = "accuracy", family: str = "main",
                   alpha: float = 0.05) -> Audit:
        """``a - b > 0`` in ``metric``; ``a`` and ``b`` are ``"model@budget"`` labels."""
        if metric not in self.METRICS:
            raise ValueError(f"metric must be one of {self.METRICS}")
        for label in (a, b):
            m, _, k = label.partition("@")
            if m not in self._models or not k.isdigit() or int(k) not in self._models[m][1]:
                raise ValueError(f"{label!r} is not an added model@budget")
        if any(h.name == name for h in self._hypotheses):
            raise ValueError(f"hypothesis {name!r} is already defined")
        self._hypotheses.append(Hypothesis(name, a, b, metric, family, float(alpha)))
        return self

    def plan(self, cells: Sequence[str] = ()) -> Dict[str, Any]:
        """The plan as frozen: models, budgets, hypotheses, metrics and cell names."""
        models = {n: {"factory": getattr(f, "__qualname__", repr(f)), "budgets": b}
                  for n, (f, b) in sorted(self._models.items())}
        return {"models": models, "hypotheses": [asdict(h) for h in self._hypotheses],
                "metrics": list(self.METRICS), "size_tolerance": self.size_tolerance, "cells": list(cells)}

    @staticmethod
    def _hash(plan: Dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()

    def _lock(self) -> Optional[Dict[str, Any]]:
        if not self.path.exists():
            return None
        lock: Dict[str, Any] = json.loads(self.path.read_text())
        return lock

    # runs ------------------------------------------------------------------
    def _run(self, cells: Sequence[Cell], stage: str) -> Report:
        records = []
        for c in cells:
            Xe, ye = (c.X_sel, c.y_sel) if stage == "selection" else (c.X_test, c.y_test)
            if Xe is None or ye is None:
                raise ValueError(f"cell {c.name!r} has no {stage} rows")
            for name, (factory, budgets) in self._models.items():
                for k in budgets:
                    m = factory(k, c.seed).fit(c.X_train, c.y_train)
                    s = size(m)
                    try:
                        cost: Optional[Dict[str, float]] = reading_cost(m, Xe)
                    except TypeError:
                        cost = None
                    records.append({"cell": c.name, "seed": c.seed, "model": f"{name}@{k}", "budget": k,
                                    "unit": s.unit, "size": s.value, **_scores(m, Xe, ye),
                                    "reading_cost": cost})
        return Report(stage, records)

    def select(self, cells: Sequence[Cell]) -> Report:
        """Fit on the training rows and score the selection rows; any number of times."""
        return self._run(cells, "selection")

    def freeze(self, cells: Sequence[str], note: str = "") -> str:
        """Write the plan and its hash to the lock file; returns the hash.

        Freezing again with the same plan is a no-op; with a different plan,
        or after the test, it raises `AuditLockError`.
        """
        if not self._hypotheses:
            raise ValueError("freeze() needs at least one hypothesis")
        plan = self.plan(cells)
        digest = self._hash(plan)
        lock = self._lock()
        if lock is not None:
            if lock["sha256"] != digest:
                raise AuditLockError(f"{self.path} holds a different plan (frozen {lock['frozen']})")
            return digest
        now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        self.path.write_text(json.dumps({"frozen": now, "note": note, "sha256": digest, "plan": plan,
                                         "tested": None}, indent=1))
        return digest

    def test(self, cells: Sequence[Cell]) -> Report:
        """Score the test rows once, against the frozen plan, and record the result."""
        lock = self._lock()
        if lock is None:
            raise AuditLockError("freeze() the plan before the test")
        if lock["tested"] is not None:
            raise AuditLockError(f"the test rows were already scored ({lock['tested']}); {self.path} holds the result")
        names = [c.name for c in cells]
        if self._hash(self.plan(names)) != lock["sha256"]:
            raise AuditLockError("the models, hypotheses or cells differ from the frozen plan")
        report = self._run(cells, "test")
        self._evaluate(report)
        lock["tested"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        lock["test_data"] = {c.name: _fingerprint(c.X_test, c.y_test) for c in cells}
        lock["records"], lock["results"], lock["warnings"] = report.records, report.results, report.warnings
        self.path.write_text(json.dumps(lock, indent=1))
        return report

    def report(self) -> Report:
        """The recorded test result, read back from the lock file."""
        lock = self._lock()
        if lock is None or lock["tested"] is None:
            raise AuditLockError("no test has been recorded")
        return Report("test", lock["records"], lock["results"], lock["warnings"])

    def _evaluate(self, report: Report) -> None:
        by = {(r["cell"], r["model"]): r for r in report.records}
        cells = list(dict.fromkeys(r["cell"] for r in report.records))
        raw = []
        for h in self._hypotheses:
            a = [by[(c, h.a)] for c in cells]
            b = [by[(c, h.b)] for c in cells]
            res = paired([x[h.metric] for x in a], [x[h.metric] for x in b], scale=100.0)
            sa, sb = float(np.mean([x["size"] for x in a])), float(np.mean([x["size"] for x in b]))
            raw.append((h, res, sa, sb))
            ua, ub = a[0]["unit"], b[0]["unit"]
            if not Size(ua, 0).comparable_with(Size(ub, 0)):
                report.warnings.append(f"{h.name}: {h.a} is counted in {ua} and {h.b} in {ub}; the sizes are not comparable")
            for label, s, unit in ((h.a, sa, ua), (h.b, sb, ub)):
                k = int(label.split("@")[1])
                if unit == "splits" and s < (1 - self.size_tolerance) * k:
                    msg = f"{label}: mean size {s:.0f} splits is below its budget {k} (the fit stopped early)"
                    if msg not in report.warnings:
                        report.warnings.append(msg)
        for fam in dict.fromkeys(item[0].family for item in raw):
            members = [item for item in raw if item[0].family == fam]
            adj = holm([item[1].p for item in members])
            for (h, r, sa, sb), q in zip(members, adj):
                report.results.append({**asdict(h), **asdict(r), "size_a": sa, "size_b": sb, "p_holm": float(q),
                                       "holds": bool(q < h.alpha and r.mean > 0)})
