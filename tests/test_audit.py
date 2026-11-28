"""neural_trees.audit: size units, reading cost, paired statistics, the test lock."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from neural_trees import audit as audit_module
from neural_trees.audit import (
    Audit,
    AuditLockError,
    Cell,
    Size,
    holm,
    paired,
    reading_cost,
    register_size,
    size,
)


@pytest.fixture(scope="module")
def binary():
    X, y = load_breast_cancer(return_X_y=True)
    return train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)


# --------------------------------------------------------------------------- size


def test_sklearn_tree_and_ensembles_count_splits(binary):
    Xtr, _, ytr, _ = binary
    t = DecisionTreeClassifier(max_leaf_nodes=9, random_state=0).fit(Xtr, ytr)
    s = size(t)
    assert s == Size("splits", 8, {"trees": 1})
    rf = RandomForestClassifier(n_estimators=3, max_leaf_nodes=5, random_state=0).fit(Xtr, ytr)
    assert size(rf).value == sum(e.tree_.node_count - e.tree_.n_leaves for e in rf.estimators_)
    assert size(rf).detail["trees"] == 3
    gb = GradientBoostingClassifier(n_estimators=4, max_depth=2, random_state=0).fit(Xtr, ytr)
    assert size(gb).unit == "splits" and size(gb).detail["trees"] == 4


def test_linear_and_network_count_nonzero_weights(binary):
    Xtr, _, ytr, _ = binary
    lr = LogisticRegression(penalty="l1", C=0.01, solver="liblinear").fit(Xtr, ytr)
    assert size(lr) == Size("weights", int((lr.coef_ != 0).sum()), {})
    assert size(lr).value < Xtr.shape[1]
    mlp = MLPClassifier(hidden_layer_sizes=(5,), max_iter=50, random_state=0).fit(Xtr, ytr)
    assert size(mlp).value == Xtr.shape[1] * 5 + 5 * 1      # biases are not counted


def test_soft_tree_counts_gate_weights_not_splits(binary):
    pytest.importorskip("torch")
    from neural_trees import SoftDecisionTree

    Xtr, _, ytr, _ = binary
    m = SoftDecisionTree(depth=2, max_epochs=2, random_state=0).fit(Xtr, ytr)
    s = size(m)
    assert s.unit == "weights" and s.detail["active_gates"] == 3
    assert s.value > s.detail["active_gates"]               # an oblique gate weighs many inputs
    h = m.to_hard_tree()
    assert size(h).unit == "weights" and size(h).value == s.value


def test_multivariate_tree_and_distilled_students(binary):
    from neural_trees import DistilledTree, MultivariateDecisionTree

    Xtr, _, ytr, _ = binary
    m = MultivariateDecisionTree(max_depth=2).fit(Xtr, ytr)
    assert size(m).unit == "weights" and size(m).detail["active_gates"] == len(m.get_split_weights())
    d = SimpleNamespace(teacher_=object(), student_=DecisionTreeClassifier(max_leaf_nodes=4).fit(Xtr, ytr))
    assert size(d).value == 3 and size(d).detail["student"] == "DecisionTreeClassifier"
    forest = SimpleNamespace(teacher_=object(), estimators_=[d.student_, d.student_])
    assert size(forest) == Size("splits", 6, {"students": 2})
    assert DistilledTree is not None


def _stub_node(feature=None, threshold=0.0, left=None, right=None):
    return SimpleNamespace(feature=feature, threshold=threshold, left=left, right=right)


def test_duck_typed_families_without_importing_them():
    figs = SimpleNamespace(trees_=[_stub_node()], complexity_=7)
    assert size(figs) == Size("splits", 7, {"trees": 1})
    dfigs = SimpleNamespace(figs_=[SimpleNamespace(complexity_=4), SimpleNamespace(complexity_=5)])
    assert size(dfigs) == Size("splits", 9, {"per_class_model": [4, 5]})
    ebm = SimpleNamespace(term_scores_=[np.zeros(10), np.zeros((4, 3))])
    assert size(ebm) == Size("cells", 22, {"terms": 2})

    class DF:
        def __init__(self, feats, trees):
            self.d = {"Feature": np.array(feats), "Tree": np.array(trees)}

        def __getitem__(self, k):
            import pandas as pd
            return pd.Series(self.d[k])

    xgb = SimpleNamespace(get_booster=lambda: SimpleNamespace(
        trees_to_dataframe=lambda: DF(["f0", "Leaf", "Leaf", "f1", "Leaf", "Leaf"], [0, 0, 0, 1, 1, 1])))
    assert size(xgb) == Size("splits", 2, {"trees": 2})
    lgb = SimpleNamespace(booster_=SimpleNamespace(dump_model=lambda: {"tree_info": [{"num_leaves": 4}, {"num_leaves": 2}]}))
    assert size(lgb) == Size("splits", 4, {"trees": 2})
    numpy_tree = SimpleNamespace(weights_=np.array([[1.0, 0.0], [0.5, 0.5]]), is_split_=np.array([True, False]))
    assert size(numpy_tree) == Size("weights", 1, {"active_gates": 1})


def test_real_xgboost(binary):
    # LightGBM is covered by the stub above only: next to torch in one process it
    # segfaults on macOS (two OpenMP runtimes), which says nothing about size().
    Xtr, _, ytr, _ = binary
    xgb = pytest.importorskip("xgboost")
    m = xgb.XGBClassifier(n_estimators=3, max_depth=2, verbosity=0).fit(Xtr, ytr)
    df = m.get_booster().trees_to_dataframe()
    assert size(m).value == int((df.Feature != "Leaf").sum())


def test_register_size_and_unknown_models():
    class Mine:
        pass

    with pytest.raises(TypeError, match="register_size"):
        size(Mine())
    register_size(Mine, lambda m: Size("weights", 42))
    assert size(Mine()).value == 42
    register_size(lambda m: getattr(m, "special", False), lambda m: Size("cells", 1))
    assert size(SimpleNamespace(special=True)).unit == "cells"
    audit_module._REGISTRY.clear()
    assert Size("weights", 1).comparable_with(Size("splits", 3))
    assert not Size("cells", 1).comparable_with(Size("splits", 3))


# --------------------------------------------------------------------------- reading cost


def test_reading_cost_of_sklearn_trees_matches_decision_path(binary):
    Xtr, Xte, ytr, _ = binary
    t = DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xtr, ytr)
    leaves = t.apply(Xte.astype(np.float32))
    depth = np.zeros(t.tree_.node_count, int)
    for n in range(t.tree_.node_count):
        for c in (t.tree_.children_left[n], t.tree_.children_right[n]):
            if c != -1:
                depth[c] = depth[n] + 1
    c = reading_cost(t, Xte)
    assert c["trees"] == 1 and c["deepest"] == t.get_depth()
    assert c["tests_per_row"] == pytest.approx(depth[leaves].mean())
    rf = RandomForestClassifier(n_estimators=2, max_depth=2, random_state=0).fit(Xtr, ytr)
    assert reading_cost(rf, Xte)["trees"] == 2
    with pytest.raises(TypeError):
        reading_cost(LogisticRegression().fit(Xtr, ytr), Xte)


def test_reading_cost_of_tree_sums():
    # x0 <= 0 -> leaf ; else x1 <= 0 -> leaf, right child missing (imodels predicts with the node)
    t1 = _stub_node(0, 0.0, _stub_node(), _stub_node(1, 0.0, _stub_node(), None))
    t2 = _stub_node()
    X = np.array([[-1.0, 0.0], [1.0, -1.0], [1.0, 1.0]])
    figs = SimpleNamespace(trees_=[t1, t2], complexity_=2)
    c = reading_cost(figs, X)
    assert c == {"trees": 2, "deepest": 2, "tests_per_row": pytest.approx((1 + 2 + 2) / 3)}
    dfigs = SimpleNamespace(figs_=[SimpleNamespace(trees_=[t1]), SimpleNamespace(trees_=[t1])])
    assert reading_cost(dfigs, X)["tests_per_row"] == pytest.approx(2 * 5 / 3)


def test_reading_cost_of_real_figs(binary):
    pytest.importorskip("imodels")
    from imodels import FIGSClassifier

    from neural_trees import DistilledFIGS

    Xtr, Xte, ytr, _ = binary
    m = FIGSClassifier(max_rules=8, random_state=0).fit(Xtr, ytr)
    c = reading_cost(m, Xte)
    assert c["trees"] == len(m.trees_) and 1 <= c["tests_per_row"] <= 8
    d = DistilledFIGS(max_rules=8, random_state=0).fit(Xtr, ytr)
    assert size(d).value == d.complexity_ and reading_cost(d, Xte)["trees"] >= 1


# --------------------------------------------------------------------------- statistics


def test_paired_and_holm():
    a = np.array([0.80, 0.82, 0.78, 0.90, 0.85])
    b = np.array([0.79, 0.80, 0.79, 0.86, 0.84])
    r = paired(a, b, scale=100)
    assert r.mean == pytest.approx(1.4) and (r.wins, r.losses, r.n) == (4, 1, 5)
    assert r.lo <= r.mean <= r.hi and 0 < r.p <= 1
    assert paired([1, 2], [1, 2]).p == 1.0
    with pytest.raises(ValueError):
        paired([1.0], [0.0])
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.allclose(holm([0.5, 0.9]), [1.0, 1.0])


# --------------------------------------------------------------------------- audit


def _cells(n=3):
    X, y = load_breast_cancer(return_X_y=True)
    out = []
    for s in range(n):
        Xa, Xte, ya, yte = train_test_split(X, y, test_size=0.3, random_state=s, stratify=y)
        Xtr, Xs, ytr, ys = train_test_split(Xa, ya, test_size=0.3, random_state=s, stratify=ya)
        out.append(Cell(f"bc-{s}", Xtr, ytr, Xte, yte, Xs, ys, seed=s))
    return out


def _make(path):
    def cart(k, seed):
        return DecisionTreeClassifier(max_leaf_nodes=k + 1, random_state=seed)

    def lasso(k, seed):
        return LogisticRegression(penalty="l1", C=k / 100, solver="liblinear", random_state=seed)

    a = Audit(path)
    a.add("cart", cart, budgets=[2, 64]).add("lasso", lasso, budgets=[4])
    a.hypothesis("H1", "cart@64", "cart@2", metric="auc").hypothesis("H2", "lasso@4", "cart@2", family="other")
    return a


def test_audit_selection_freeze_test_and_lock(tmp_path):
    cells = _cells()
    path = tmp_path / "lock.json"
    a = _make(path)
    with pytest.raises(AuditLockError, match="freeze"):
        a.test(cells)
    sel = a.select(cells)
    assert sel.stage == "selection" and len(sel.records) == 3 * 3
    assert {r["model"] for r in sel.records} == {"cart@2", "cart@64", "lasso@4"}
    assert a.select(cells).records == sel.records              # selection may be repeated
    digest = a.freeze([c.name for c in cells], note="plan")
    assert a.freeze([c.name for c in cells]) == digest          # same plan: no-op
    rep = a.test(cells)
    assert [h["name"] for h in rep.results] == ["H1", "H2"]
    h1 = rep.results[0]
    assert h1["holds"] in (True, False) and h1["p_holm"] >= h1["p"] - 1e-12
    assert h1["size_a"] > h1["size_b"]
    assert any("below its budget" in w for w in rep.warnings)   # cart@64 on 280 rows stops early
    with pytest.raises(AuditLockError, match="already scored"):
        a.test(cells)
    lock = json.loads(path.read_text())
    assert lock["sha256"] == digest and set(lock["test_data"]) == {c.name for c in cells}
    again = _make(path).report()
    assert again.results == rep.results and again.records == rep.records
    md = again.to_markdown()
    assert "| H1 |" in md and "cart@64" in md and md.startswith("## test rows")
    with pytest.raises(AuditLockError, match="different plan"):
        _make(path).hypothesis("H3", "cart@64", "lasso@4").freeze([c.name for c in cells])


def test_audit_refuses_a_changed_plan_or_other_cells(tmp_path):
    cells = _cells()
    a = _make(tmp_path / "l.json")
    a.freeze([c.name for c in cells])
    with pytest.raises(AuditLockError, match="differ"):
        a.test(cells[:2])
    b = _make(tmp_path / "l.json")
    b.hypothesis("H3", "cart@64", "lasso@4")
    with pytest.raises(AuditLockError, match="differ"):
        b.test(cells)
    with pytest.raises(AuditLockError, match="no test"):
        a.report()


def test_audit_argument_checks(tmp_path):
    a = Audit(tmp_path / "x.json")
    with pytest.raises(ValueError):
        a.add("a@b", DecisionTreeClassifier, [1])
    a.add("t", lambda k, s: DecisionTreeClassifier(max_leaf_nodes=k + 1), [2])
    with pytest.raises(ValueError):
        a.add("t", DecisionTreeClassifier, [1])
    with pytest.raises(ValueError):
        a.add("u", DecisionTreeClassifier, [0])
    with pytest.raises(ValueError):
        a.hypothesis("H", "t@2", "t@3")
    with pytest.raises(ValueError):
        a.hypothesis("H", "t@2", "t@2", metric="f1")
    with pytest.raises(ValueError, match="hypothesis"):
        a.freeze(["c"])
    a.hypothesis("H", "t@2", "t@2")
    with pytest.raises(ValueError):
        a.hypothesis("H", "t@2", "t@2")
    c = _cells(1)[0]
    c.X_sel = None
    with pytest.raises(ValueError, match="selection rows"):
        a.select([c])


def test_audit_multiclass_and_unit_warning(tmp_path):
    X, y = load_iris(return_X_y=True)
    names = np.array(["a", "b", "c"])[y]
    cells = []
    for s in range(2):
        Xtr, Xte, ytr, yte = train_test_split(X, names, test_size=0.4, random_state=s, stratify=names)
        cells.append(Cell(f"iris-{s}", Xtr, ytr, Xte, yte, seed=s))
    a = Audit(tmp_path / "m.json")
    a.add("cart", lambda k, s: DecisionTreeClassifier(max_leaf_nodes=k + 1, random_state=s), [2, 4])
    a.add("ebm", lambda k, s: _CellModel(), [1])
    a.hypothesis("H", "cart@4", "ebm@1", metric="auc")
    a.freeze([c.name for c in cells])
    rep = a.test(cells)
    assert 0.5 < rep.records[0]["auc"] <= 1 and rep.records[0]["reading_cost"]["trees"] == 1
    assert any("not comparable" in w for w in rep.warnings)
    assert rep.table()[0]["cells"] == 2


class _CellModel:
    """A stand-in additive model, sized in score cells."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.term_scores_ = [np.zeros(4)] * X.shape[1]
        self.p_ = np.array([(y == c).mean() for c in self.classes_])
        return self

    def predict_proba(self, X):
        return np.tile(self.p_, (len(X), 1)) + np.linspace(0, 1e-3, len(X))[:, None] * np.eye(len(self.p_))[0]
