"""A featurize or umap run that raises or is interrupted must not be memoized."""

import gc

import pandas as pd
import pytest
from unittest import mock

import graphistry
from graphistry.feature_utils import FastEncoder
from graphistry.umap_utils import UMAPMixin
from graphistry.utils.lazy_import import lazy_import_has_min_dependancy, lazy_umap_import
from graphistry.utils.plottable_memoize import check_set_memoize, forget_memoize

has_min_dependancy, _ = lazy_import_has_min_dependancy()
has_umap, _, _ = lazy_umap_import()

needs_featurize = pytest.mark.skipif(not has_min_dependancy, reason="requires minimal feature dependencies")
needs_umap = pytest.mark.skipif(not (has_min_dependancy and has_umap), reason="requires umap feature dependencies")


def _nodes_graph(seed: float):
    ndf = pd.DataFrame({
        "id": list(range(20)),
        "a": [(i * seed) % 7 for i in range(20)],
        "b": [(i * i * seed) % 11 for i in range(20)],
    })
    return graphistry.nodes(ndf, "id")


def _edges_graph(seed: float):
    edf = pd.DataFrame({
        "src": list(range(20)),
        "dst": [(i + 1) % 20 for i in range(20)],
        "w": [(i * seed) % 7 for i in range(20)],
        "v": [(i * i * seed) % 11 for i in range(20)],
    })
    return graphistry.edges(edf, "src", "dst")


def test_forget_memoize_drops_only_the_given_graph():
    g_failed = _nodes_graph(0.5)
    g_other = _nodes_graph(1.5)
    g_failed._feat_param_to_g.clear()
    assert check_set_memoize(g_failed, {"k": "failed"}, "_feat_param_to_g", "test") is False
    assert check_set_memoize(g_other, {"k": "other"}, "_feat_param_to_g", "test") is False

    forget_memoize(g_failed, g_failed._feat_param_to_g)

    assert check_set_memoize(g_other, {"k": "other"}, "_feat_param_to_g", "test") is g_other
    g_retry = _nodes_graph(0.5)
    assert check_set_memoize(g_retry, {"k": "failed"}, "_feat_param_to_g", "test") is False


def test_entry_set_again_after_forget_survives_garbage_collection():
    g_failed = _nodes_graph(2.5)
    g_retry = _nodes_graph(2.5)
    metadata = {"k": "set-forget-set"}
    assert check_set_memoize(g_failed, metadata, "_feat_param_to_g", "test") is False
    forget_memoize(g_failed, g_failed._feat_param_to_g)
    assert check_set_memoize(g_retry, metadata, "_feat_param_to_g", "test") is False

    gc.collect()

    assert check_set_memoize(_nodes_graph(2.5), metadata, "_feat_param_to_g", "test") is g_retry


@needs_featurize
@pytest.mark.parametrize("exn,seed", [(RuntimeError, 3.5), (KeyboardInterrupt, 3.75)])
def test_failed_node_featurize_is_not_memoized(exn, seed):
    g = _nodes_graph(seed)
    with mock.patch.object(FastEncoder, "fit", side_effect=exn("stopped")):
        with pytest.raises(exn):
            g.featurize(kind="nodes", X=["a", "b"])

    g2 = g.featurize(kind="nodes", X=["a", "b"])

    assert g2._node_features is not None
    assert g2._node_features.shape[0] == 20
    assert g2._node_encoder is not None


@needs_featurize
@pytest.mark.parametrize("exn,seed", [(RuntimeError, 4.5), (KeyboardInterrupt, 4.75)])
def test_failed_edge_featurize_is_not_memoized(exn, seed):
    g = _edges_graph(seed)
    with mock.patch.object(FastEncoder, "fit", side_effect=exn("stopped")):
        with pytest.raises(exn):
            g.featurize(kind="edges", X=["w", "v"])

    g2 = g.featurize(kind="edges", X=["w", "v"])

    assert g2._edge_features is not None
    assert g2._edge_features.shape[0] == 20
    assert g2._edge_encoder is not None


@needs_featurize
def test_node_featurize_after_a_failed_run_is_memoized():
    g = _nodes_graph(5.5)
    with mock.patch.object(FastEncoder, "fit", side_effect=RuntimeError("stopped")):
        with pytest.raises(RuntimeError):
            g.featurize(kind="nodes", X=["a", "b"])
    g2 = g.featurize(kind="nodes", X=["a", "b"])
    assert g2._node_features is not None
    gc.collect()

    with mock.patch.object(FastEncoder, "fit", side_effect=AssertionError("expected a memoized result")):
        g3 = g.featurize(kind="nodes", X=["a", "b"])

    assert g3._node_features is g2._node_features


@needs_umap
@pytest.mark.parametrize("exn,seed", [(RuntimeError, 6.5), (KeyboardInterrupt, 6.75)])
def test_failed_umap_is_not_memoized(exn, seed):
    g = _nodes_graph(seed)
    with mock.patch.object(UMAPMixin, "_umap_fit_transform", side_effect=exn("stopped")):
        with pytest.raises(exn):
            g.umap(kind="nodes", X=["a", "b"], n_neighbors=3, engine="umap_learn")

    g2 = g.umap(kind="nodes", X=["a", "b"], n_neighbors=3, engine="umap_learn")

    assert g2._node_embedding is not None
    assert g2._node_embedding.shape[0] == 20
