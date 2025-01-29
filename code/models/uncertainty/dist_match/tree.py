import math
import pickle
from enum import Enum
from functools import cached_property, partial
from multiprocessing import Pool, cpu_count
from typing import Callable, Any, Optional, List, Sequence

from tqdm import tqdm

import numpy as np

from sklearn_quantile import RandomForestQuantileRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.metrics import mutual_info_score

from statsmodels.stats.weightstats import DescrStatsW


MatcherFnType = Callable[[np.ndarray, np.ndarray], np.ndarray | bool | float]


class Node:
    def __init__(
        self,
        split_value: Any | None = None,
        values: Any | None = None,
        left: Optional["Node"] = None,
        right: Optional["Node"] = None,
        parent: Optional["Node"] = None,
    ):
        self.split_value = split_value

        self.values = values
        self.left = left
        self.right = right
        self.parent = parent

    def get_all_parents(self) -> List["Node"]:
        node = self
        parents = []
        while node is not None and node.parent is not None:
            parent = node.parent
            parents.append(parent)
            node = parent
        return parents


class DistMatchTree:
    def __init__(
        self,
        matcher: MatcherFnType,
        feature_dim: int,
        quantiles: np.ndarray,
        weigher: MatcherFnType | None = None,
        match_mask: np.ndarray | None = None,
        verbose: bool = False,
        min_samples_per_tree: int = -1,
        n_recent_kept: int | None = None,
        batch_size: int | None = None,
    ):
        self.matcher = matcher
        self.feature_dim = feature_dim
        self.quantiles = quantiles
        self.weigher = weigher
        self.match_mask = match_mask
        self.verbose = verbose
        self.min_samples_per_tree = min_samples_per_tree
        self.batch_size = batch_size
        self.n_recent_kept = n_recent_kept

        self.root = None

    def compare(
        self,
        sample1: np.ndarray,
        sample2: np.ndarray,
        matcher: MatcherFnType | None = None,
    ) -> np.ndarray:
        matcher = matcher if matcher is not None else self.matcher
        return matcher(sample1, sample2)

    def compare_batched(
        self,
        x: np.ndarray,
        data: np.ndarray,
        matcher: MatcherFnType | None = None,
    ):
        n_samples = len(data)
        n_batches = math.ceil(n_samples / self.batch_size)
        result = []

        for i in range(n_batches):
            start = i * self.batch_size
            end = min((i + 1) * self.batch_size, n_samples)
            sample1 = np.tile(x, (end - start, *([1] * x.ndim)))
            sample2 = data[start:end]
            result.append(self.compare(sample1, sample2, matcher))

        return np.concatenate(result)

    def compare_to_many(
        self,
        x: np.ndarray,
        data: np.ndarray,
        match_mask: np.ndarray | None = None,
        matcher: MatcherFnType | None = None,
    ) -> np.ndarray:
        if match_mask is None:
            match_mask = np.empty(len(data))
            match_mask[...] = np.nan

        nan_ids = np.argwhere(np.isnan(match_mask)).ravel()

        if self.batch_size is None:
            for idx in nan_ids:
                match_mask[idx] = self.compare(x, data[idx], matcher)
        elif len(nan_ids) > 0:
            match_mask[nan_ids] = self.compare_batched(x, data[nan_ids], matcher)

        return match_mask

    def _greedy_search(
        self, x: np.ndarray, subset_ids: np.ndarray, match_mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        subset = x[subset_ids]
        n_items = len(subset)

        max_split = 0
        node_id, node_r_ids, node_l_ids = None, None, None
        p_bar = enumerate(subset)
        if self.verbose:
            p_bar = tqdm(p_bar, total=n_items)

        for idx, datum in p_bar:
            datum_mask = match_mask[idx, :]
            datum_mask = np.where(~np.isnan(datum_mask), match_mask[:, idx], datum_mask)

            r_mask = self.compare_to_many(
                datum, subset, datum_mask, self.matcher
            ).astype(bool)

            r_ids = subset_ids[r_mask]
            l_ids = subset_ids[~r_mask]
            # new_split = max(len(r_ids), len(l_ids))
            new_split = len(r_ids)
            if not (
                new_split > self.min_samples_per_tree
                and (n_items - new_split) > self.min_samples_per_tree
            ):
                continue

            if new_split > max_split:
                max_split = new_split
                node_id = subset_ids[idx]
                # Do not include selected node id
                r_ids = np.setdiff1d(r_ids, np.array([subset_ids[idx]]))
                node_r_ids = r_ids
                node_l_ids = l_ids

            match_mask[idx, :] = r_mask
            match_mask[:, idx] = r_mask

            if self.verbose:
                p_bar.set_description(f"Max Split: {max_split}")

        return node_id, node_r_ids, node_l_ids, match_mask

    def fit(self, x: np.ndarray, y: np.ndarray, preserve_match_mask: bool = False):
        self.invalidate_cached_properties()

        n_items = len(x)
        assert n_items == len(y)

        self.root = Node()

        q = [(self.root, np.arange(0, len(x)))]
        n_dims = x.shape[self.feature_dim]

        if not preserve_match_mask:
            # Initialize match mask
            self.match_mask = np.empty((n_dims, n_items, n_items))
            self.match_mask[...] = np.nan

        if self.verbose:
            print(
                f"Ratio of missing predictions: {np.isnan(self.match_mask).sum() / np.prod(self.match_mask.shape)}",
            )

        while len(q) != 0:
            cur_node, subset_ids = q.pop()
            dim = np.random.randint(0, n_dims)

            features = np.take(x, dim, axis=self.feature_dim)
            match_mask = self.match_mask[dim][np.ix_(subset_ids, subset_ids)]

            node_id, node_r_ids, node_l_ids, match_mask = self._greedy_search(
                features, subset_ids, match_mask
            )

            self.match_mask[np.ix_([dim], subset_ids, subset_ids)] = match_mask[
                None, ...
            ]

            if node_l_ids is None or len(node_l_ids) == 0:
                parent_ids = np.array(
                    [parent.split_value[2] for parent in cur_node.get_all_parents()]
                )
                val_ids = np.concatenate([subset_ids, parent_ids]).astype(int)

                cur_node.split_value = cur_node.right = cur_node.left = None
                cur_node.values = x[val_ids], y[val_ids], val_ids
                continue

            cur_node.split_value = (features[node_id], dim, node_id)
            cur_node.left = Node(parent=cur_node)
            cur_node.right = Node(parent=cur_node)
            q.append((cur_node.left, node_l_ids))
            q.append((cur_node.right, node_r_ids))

    def _quantile_method(self, values: np.ndarray, weights: np.ndarray):
        wq = DescrStatsW(data=values, weights=weights)
        quantiles = wq.quantile(probs=self.quantiles, return_pandas=False)
        # quantiles = np.quantile(values, self.quantiles, interpolation="linear")
        return quantiles

    def _choose_tighthest_quantiles(self, quantiles: np.ndarray):
        n_split = len(quantiles) // 2
        low_quantiles, high_quantiles = quantiles[:n_split], quantiles[n_split:]
        width = (high_quantiles - low_quantiles).flatten()
        min_width_id = np.argmin(width)
        return np.array([low_quantiles[min_width_id], high_quantiles[min_width_id]])

    def _compute_quantiles(self, values: np.ndarray, weights: np.ndarray) -> np.ndarray:
        quantiles = self._quantile_method(values, weights)
        return self._choose_tighthest_quantiles(quantiles)

    def _compute_qrf_quantiles(self, xs: np.ndarray, ys: np.ndarray, x: np.ndarray):
        quantiles = (
            RandomForestQuantileRegressor(
                n_estimators=10,
                max_depth=2,
                criterion="squared_error",
                q=self.quantiles,
            )
            .fit(xs, ys)
            .predict(x)
            .squeeze()
        )
        # quantiles = np.array([
        #     QuantileRegressor(quantile=quantile).fit(xs, ys).predict(x)
        #     for quantile in self.quantiles[1:-1]
        # ]).squeeze()

        return self._choose_tighthest_quantiles(quantiles)

    def predict_single(
        self, x: np.ndarray, weight_mask: np.ndarray | None = None
    ) -> tuple[Node, np.ndarray]:
        node = self.root
        for _ in range(self.depth):
            if node.split_value is None:
                break
            node_val, dim, _ = node.split_value
            features = np.take(x, dim, axis=self.feature_dim)
            node = node.right if self.compare(features, node_val) else node.left

        xs, ys, ids = node.values

        weights = np.ones(len(ys))
        if self.weigher is not None:
            weights = weight_mask[ids] if weight_mask is not None else None
            if weight_mask is None or np.isnan(weight_mask).any():
                weights = self.compare_to_many(
                    x, xs, match_mask=weight_mask, matcher=self.weigher
                )

            weights = (weights - weights.mean()) / weights.std()
            weights = (weights - weights.min()) / (weights.max() - weights.min())

        # quantiles = self._compute_quantiles(ys.squeeze(), weights.squeeze())
        n_samples = xs.shape[0]
        quantiles = self._compute_qrf_quantiles(
            xs.reshape(n_samples, -1), ys.reshape(n_samples), x.reshape(1, -1)
        )

        return node, quantiles, weights

    def predict(
        self, x: np.ndarray, weight_mask: np.ndarray | None = None
    ) -> List[Node]:
        return np.stack(
            [
                self.predict_single(
                    datum, weight_mask[idx, :] if weight_mask is not None else None
                )[1]
                for idx, datum in enumerate(x)
            ]
        )

    def predict_single_with_update(
        self,
        x: np.ndarray,
        y: np.ndarray,
        test_id: int,
        weight_mask: np.ndarray | None = None,
    ) -> Node:
        node, values, _ = self.predict_single(x, weight_mask)

        ids_to_keep = np.argsort(node.values[2])
        if self.n_recent_kept is not None:
            ids_to_keep = ids_to_keep[-self.n_recent_kept :]

        xs, ys, ids = node.values
        xs = np.concatenate((xs[ids_to_keep], x[None, ...]))
        ys = np.concatenate((ys[ids_to_keep], y[None, ...]))
        ids = np.concatenate((ids[ids_to_keep], [test_id]))
        node.values = xs, ys, ids

        return values

    def predict_with_update(
        self,
        x: np.ndarray,
        y: np.ndarray,
        test_ids: np.ndarray,
        weight_mask: np.ndarray | None = None,
    ) -> List[Node]:
        return np.stack(
            [
                self.predict_single_with_update(
                    xi,
                    yi,
                    test_id,
                    weight_mask[idx, :] if weight_mask is not None else None,
                )
                for idx, (xi, yi, test_id) in enumerate(zip(x, y, test_ids))
            ]
        )

    def reset_updates(self, idx: int):
        for node in self.leaf_nodes:
            xs, ys, ids = node.values
            train_map = ids < idx
            node.values = xs[train_map], ys[train_map], ids[train_map]

    def __getstate__(self):
        state = self.__dict__.copy()
        del state["match_mask"]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.match_mask = None

    def invalidate_cached_properties(self):
        if hasattr(self, "depth"):
            del self.depth
        if hasattr(self, "leaf_nodes"):
            del self.leaf_nodes

    @cached_property
    def leaf_nodes(self):
        nodes = []
        if self.root is None:
            return nodes

        q = [self.root]
        while len(q) > 0:
            node = q.pop()
            if node.split_value is None:
                nodes.append(node)
                continue

            q.append(node.right)
            q.append(node.left)

        return nodes

    @cached_property
    def depth(self):
        if self.root is None:
            return 0

        max_depth = 0
        q = [(self.root, 0)]
        while len(q) > 0:
            node, depth = q.pop()
            if depth > max_depth:
                max_depth = depth

            if node.right is not None:
                q.append((node.right, depth + 1))

            if node.left is not None:
                q.append((node.left, depth + 1))
        return max_depth


class DistMatchQRF:
    def __init__(
        self,
        n_trees: int,
        matcher: MatcherFnType,
        alpha: float = 0.1,
        feature_dim: int = -1,
        weigher: MatcherFnType | None = None,
        match_mask: np.ndarray | None = None,
        bagging_ratio: float = 0.8,
        n_quantile_bins: int = 5,
        verbose: bool = False,
        batch_size: int | None = None,
    ):
        self.feature_dim = feature_dim
        self.verbose = verbose
        self._alpha = alpha
        self._n_quantile_bins = n_quantile_bins

        self.trees: List[DistMatchTree] = [
            DistMatchTree(
                matcher=matcher,
                quantiles=self._get_quantiles(),
                feature_dim=self.feature_dim,
                weigher=weigher,
                match_mask=match_mask,
                verbose=verbose,
                batch_size=batch_size,
            )
            for _ in range(n_trees)
        ]
        self.bagging_ratio = bagging_ratio
        self.match_mask = match_mask

    def _get_quantiles(self):
        high_quantiles = np.linspace(
            start=0, stop=self._alpha, num=self._n_quantile_bins
        )
        return np.concatenate([high_quantiles, 1 - self._alpha + high_quantiles])

    def set_alpha(self, alpha: float, n_quantile_bins: int):
        self._alpha = alpha
        self._n_quantile_bins = n_quantile_bins
        for tree in self.trees:
            tree.quantiles = self._get_quantiles()

    def reset_updates(self, idx: int):
        for tree in self.trees:
            tree.reset_updates(idx)

    def fit_one_tree(self, tree: DistMatchTree, x: np.ndarray, y: np.ndarray):
        n_dims = x.shape[self.feature_dim]
        n_samples = len(x)

        all_dims = range(n_dims)
        all_ids = np.asarray(range(n_samples))
        quantile = int(n_samples * self.bagging_ratio)

        ids = np.random.choice(all_ids, quantile).astype(int)

        mask_ids = np.ix_(all_dims, ids, ids)
        tree.match_mask = self.match_mask[mask_ids]
        tree.fit(x[ids], y[ids], preserve_match_mask=True)

        return tree, mask_ids

    def fit(self, x: np.ndarray, y: np.ndarray, preserve_match_mask: bool = False):
        n_dims = x.shape[self.feature_dim]
        n_samples = len(x)

        if not preserve_match_mask or self.match_mask is None:
            self.match_mask = np.empty((n_dims, n_samples, n_samples))
            self.match_mask[...] = np.nan

        tree_fn = partial(self.fit_one_tree, x=x, y=y)
        # pool = Pool(len(self.trees))
        # tree_data = pool.map(tree_fn, self.trees)

        # for idx, (tree, mask_ids) in enumerate(tree_data):
        #     self.match_mask[mask_ids] = tree.match_mask
        #     self.trees[idx] = tree

        for tree_id, tree in enumerate(self.trees):
            print(f"Fitting Tree #{tree_id + 1} ...")
            tree, tree_mask_ids = tree_fn(tree)
            self.match_mask[tree_mask_ids] = tree.match_mask
            self.trees[tree_id] = tree

    def predict_from_trees(
        self,
        *args: np.ndarray,
        tree_method: str = "predict",
        weight_mask: np.ndarray | None = None,
    ) -> List[np.ndarray]:
        trees = tqdm(self.trees) if self.verbose else self.trees
        values = np.stack(
            [
                getattr(tree, tree_method)(*args, weight_mask=weight_mask)
                for tree in trees
            ]
        )  # (n_trees, n_samples, 2)

        mean_values = values.mean(axis=0)
        # max_values = values.max(axis=0)
        # min_values = values.min(axis=0)
        # abs_min_values = np.take_along_axis(
        #     values, np.argmin(abs(values), axis=0, keepdims=True), axis=0
        # )[0]

        return mean_values

        n_trees = len(self.trees)

        widths = abs(values[:, None, ..., 1] - values[None, ..., 0])
        widths = widths.reshape(-1, *list(widths.shape)[2:])
        quantile = int(self._alpha * (len(widths) + 1))
        tree_ids = np.argsort(widths, axis=0)[quantile][None, ...]

        high_values = np.take_along_axis(values[..., 1], tree_ids // n_trees, axis=0)
        low_values = np.take_along_axis(values[..., 0], tree_ids % n_trees, axis=0)

        return np.stack((low_values, high_values), axis=-1)[0]

    def predict(
        self, x: np.ndarray, weight_mask: np.ndarray | None = None
    ) -> np.ndarray:
        all_values = self.predict_from_trees(
            x, tree_method="predict", weight_mask=weight_mask
        )
        return all_values

    def predict_with_update(
        self,
        x: np.ndarray,
        y: np.ndarray,
        test_ids: Sequence,
        weight_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        all_values = self.predict_from_trees(
            x, y, test_ids, tree_method="predict_with_update", weight_mask=weight_mask
        )
        return all_values

    def __getstate__(self):
        state = self.__dict__.copy()
        del state["match_mask"]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.match_mask = None

    def save(self, filename: str):
        with open(filename, "wb") as file:
            pickle.dump(self, file)

    @classmethod
    def load(cls, filename: str) -> "DistMatchQRF":
        with open(filename, "rb") as file:
            return pickle.load(file)

    def load_trees(self, filename: str):
        qrf = DistMatchQRF.load(filename)
        n_trees = len(self.trees)
        assert len(qrf.trees) == n_trees
        for i in range(n_trees):
            self.trees[i].invalidate_cached_properties()
            self.trees[i].root = qrf.trees[i].root
