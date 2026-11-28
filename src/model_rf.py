from collections import deque
import numpy as np


# Implementasi mandiri Random Forest dengan pembangunan pohon iteratif berbasis antrean
class RandomForest:
    def __init__(
        self,
        n_estimators=20,
        max_depth=10,
        max_features=6,
        criterion="Entropy",
        num_classes=10,
        random_seed=42,
    ):
        if int(n_estimators) < 1:
            raise ValueError("n_estimators harus >= 1.")
        if int(max_depth) < 1:
            raise ValueError("max_depth harus >= 1.")
        if int(max_features) < 1:
            raise ValueError("max_features harus >= 1.")
        if int(num_classes) < 2:
            raise ValueError("num_classes harus >= 2.")

        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.max_features = int(max_features)
        self.criterion = str(criterion)
        self.num_classes = int(num_classes)
        self.random_seed = int(random_seed)
        self.trees = []
        self.num_features = None
        self._percentiles = [100.0 * k / 11.0 for k in range(1, 11)]

    # Hitung Entropy Shannon pada himpunan label kelas (hanya untuk p > 0)
    def _entropy(self, y_subset):
        n = len(y_subset)
        if n == 0:
            return 0.0
        counts = np.bincount(y_subset, minlength=self.num_classes)
        probs = counts[counts > 0] / n
        return float(-np.sum(probs * np.log2(probs)))

    # Tentukan kelas mayoritas simpul daun dengan tie-break otomatis ke indeks terkecil
    def _majority_label(self, y_subset):
        counts = np.bincount(y_subset, minlength=self.num_classes)
        return int(np.argmax(counts))

    # Pelatihan ensemble pohon keputusan secara iteratif memakai collections.deque
    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64)
        if X_arr.ndim != 2 or X_arr.shape[0] == 0:
            raise ValueError("Masukan X untuk fit harus berupa matriks 2D tidak kosong.")
        if not np.all(np.isfinite(X_arr)):
            raise ValueError("Masukan X untuk fit mengandung nilai NaN atau Inf.")
        if y_arr.ndim != 1 or y_arr.shape[0] != X_arr.shape[0]:
            raise ValueError("Panjang label y harus sama dengan jumlah baris X.")
        if np.any(y_arr < 0) or np.any(y_arr >= self.num_classes):
            raise ValueError(f"Nilai label y harus berada pada rentang [0, {self.num_classes - 1}].")

        n, d = X_arr.shape
        self.num_features = d
        self.trees = []
        k_feat = min(self.max_features, d)

        # Bangun setiap pohon dengan seed deterministik dan sampel bootstrap independen
        for t in range(self.n_estimators):
            tree_rng = np.random.default_rng(self.random_seed + t * 10007)
            boot_idx = tree_rng.choice(n, size=n, replace=True)
            root = {}
            queue = deque([(root, boot_idx, 1)])

            # Proses simpul secara BFS hingga antrean kosong tanpa rekursi
            while queue:
                node, node_idx, depth = queue.popleft()
                y_node = y_arr[node_idx]
                n_node = len(node_idx)
                parent_entropy = self._entropy(y_node)

                # Bentuk simpul daun jika sudah murni atau mencapai batas max_depth
                if parent_entropy <= 1e-12 or depth >= self.max_depth:
                    node.update(
                        {
                            "is_leaf": True,
                            "leaf_label": self._majority_label(y_node),
                            "feature_idx": None,
                            "threshold": None,
                            "left": None,
                            "right": None,
                        }
                    )
                    continue

                # Pilih acak max_features fitur dan cari ambang persentil dengan Information Gain tertinggi
                feat_indices = tree_rng.choice(d, size=k_feat, replace=False)
                best_ig = 0.0
                best_feat = None
                best_thresh = None
                best_left_mask = None

                for feat_idx in feat_indices:
                    col_vals = X_arr[node_idx, feat_idx]
                    candidates = np.unique(
                        np.percentile(col_vals, self._percentiles, method="linear")
                    )
                    for thresh in candidates:
                        left_mask = col_vals <= thresh
                        n_left = int(np.sum(left_mask))
                        n_right = n_node - n_left
                        if n_left == 0 or n_right == 0:
                            continue
                        ig = parent_entropy - (
                            (n_left / n_node) * self._entropy(y_node[left_mask])
                            + (n_right / n_node) * self._entropy(y_node[~left_mask])
                        )
                        if ig > best_ig:
                            best_ig = ig
                            best_feat = int(feat_idx)
                            best_thresh = float(thresh)
                            best_left_mask = left_mask

                # Bentuk simpul daun jika tidak ada pemecahan yang memberi Information Gain positif
                if best_ig <= 0.0 or best_feat is None:
                    node.update(
                        {
                            "is_leaf": True,
                            "leaf_label": self._majority_label(y_node),
                            "feature_idx": None,
                            "threshold": None,
                            "left": None,
                            "right": None,
                        }
                    )
                    continue

                # Bentuk simpul internal dan masukkan kedua anak ke antrean dengan kedalaman depth + 1
                left_node = {}
                right_node = {}
                node.update(
                    {
                        "is_leaf": False,
                        "leaf_label": None,
                        "feature_idx": best_feat,
                        "threshold": best_thresh,
                        "left": left_node,
                        "right": right_node,
                    }
                )
                queue.append((left_node, node_idx[best_left_mask], depth + 1))
                queue.append((right_node, node_idx[~best_left_mask], depth + 1))

            self.trees.append(root)

        return self

    # Telusuri satu pohon keputusan secara iteratif hingga mencapai simpul daun
    def _predict_single_tree(self, tree, x_row):
        node = tree
        while not node["is_leaf"]:
            if x_row[node["feature_idx"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return int(node["leaf_label"])

    # Hitung persentase proporsi suara seluruh pohon untuk masukan 1D atau 2D
    def predict_scores_percent(self, X):
        if not self.trees:
            raise ValueError("Model RandomForest belum dilatih.")
        X_arr = np.asarray(X, dtype=np.float64)
        if not np.all(np.isfinite(X_arr)):
            raise ValueError("Masukan X untuk inferensi mengandung nilai NaN atau Inf.")

        n_trees = float(len(self.trees))
        if X_arr.ndim == 1:
            if self.num_features is not None and X_arr.shape[0] != self.num_features:
                raise ValueError(
                    f"Dimensi fitur ({X_arr.shape[0]}) tidak cocok dengan model ({self.num_features})."
                )
            votes = np.zeros(self.num_classes, dtype=np.float64)
            for tree in self.trees:
                votes[self._predict_single_tree(tree, X_arr)] += 1.0
            return (votes / n_trees * 100.0).astype(np.float64)

        if X_arr.ndim == 2:
            if self.num_features is not None and X_arr.shape[1] != self.num_features:
                raise ValueError(
                    f"Jumlah fitur ({X_arr.shape[1]}) tidak cocok dengan model ({self.num_features})."
                )
            n = X_arr.shape[0]
            votes = np.zeros((n, self.num_classes), dtype=np.float64)
            for i in range(n):
                x_row = X_arr[i]
                for tree in self.trees:
                    votes[i, self._predict_single_tree(tree, x_row)] += 1.0
            return (votes / n_trees * 100.0).astype(np.float64)

        raise ValueError("Masukan X harus berupa array 1D atau 2D.")

    # Prediksi indeks kelas genre berdasarkan argmax proporsi suara pohon
    def predict(self, X):
        scores = self.predict_scores_percent(X)
        if scores.ndim == 1:
            return int(np.argmax(scores))
        return np.argmax(scores, axis=1).astype(np.int64)

    # Serialisasi daftar pohon ke struktur list JSON untuk kunci rf_trees di model.json
    def to_list(self):
        if not self.trees:
            raise ValueError("Model RandomForest belum dilatih sehingga tidak dapat diserialisasi.")
        return self.trees

    # Muat ulang RandomForest dari list pohon hasil json.loads
    @classmethod
    def from_list(
        cls,
        trees,
        max_depth=10,
        max_features=6,
        criterion="Entropy",
        num_classes=10,
        num_features=None,
        random_seed=42,
    ):
        if not isinstance(trees, list) or len(trees) == 0:
            raise ValueError("Daftar pohon rf_trees kosong atau tidak valid.")
        model = cls(
            n_estimators=len(trees),
            max_depth=max_depth,
            max_features=max_features,
            criterion=criterion,
            num_classes=num_classes,
            random_seed=random_seed,
        )
        model.trees = trees
        model.num_features = num_features
        return model
