import numpy as np


# Pembagian data latih dan data uji secara terstratifikasi (KF-02)
def stratified_train_test_split(y, test_ratio=0.20, random_seed=42):
    y_arr = np.asarray(y)
    rng = np.random.default_rng(random_seed)
    train_parts = []
    test_parts = []

    # Acak indeks tiap kelas lalu ambil tepat round(test_ratio * n_kelas) sebagai data uji
    for cls in np.unique(y_arr):
        class_indices = np.where(y_arr == cls)[0]
        shuffled = rng.permutation(class_indices)
        n_test = int(round(test_ratio * len(class_indices)))
        test_parts.append(shuffled[:n_test])
        train_parts.append(shuffled[n_test:])

    train_idx = rng.permutation(np.concatenate(train_parts)).astype(np.int64)
    test_idx = rng.permutation(np.concatenate(test_parts)).astype(np.int64)
    return train_idx, test_idx


# Pembagian data latih menjadi n_splits lipatan terstratifikasi untuk CV (KF-03)
def stratified_kfold_split(y, n_splits=5, random_seed=42):
    y_arr = np.asarray(y)
    rng = np.random.default_rng(random_seed)
    fold_buckets = [[] for _ in range(n_splits)]

    # Distribusikan indeks acak tiap kelas secara merata ke seluruh lipatan
    for cls in np.unique(y_arr):
        class_indices = np.where(y_arr == cls)[0]
        shuffled_idx = rng.permutation(class_indices)
        splits = np.array_split(shuffled_idx, n_splits)
        for fold_i in range(n_splits):
            fold_buckets[fold_i].append(splits[fold_i])

    # Susun pasangan (train_idx, val_idx) untuk setiap lipatan validasi
    folds = []
    for fold_i in range(n_splits):
        val_idx = np.concatenate(fold_buckets[fold_i]).astype(np.int64)
        train_list = [
            np.concatenate(fold_buckets[j]) for j in range(n_splits) if j != fold_i
        ]
        train_idx = np.concatenate(train_list).astype(np.int64)
        folds.append((train_idx, val_idx))
    return folds


# Standarisasi Z-Score mandiri khusus fitur SVM dengan proteksi pembagian nol
class ZScoreScaler:
    def __init__(self, mu=None, sigma=None):
        self.mu = None if mu is None else np.asarray(mu, dtype=np.float64)
        self.sigma = None if sigma is None else np.asarray(sigma, dtype=np.float64)

    # Hitung rata-rata dan simpangan baku populasi dari data latih
    def fit(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[0] == 0:
            raise ValueError("Masukan fit harus berupa matriks 2D tidak kosong.")
        self.mu = np.mean(X_arr, axis=0).astype(np.float64)
        sigma = np.std(X_arr, axis=0, ddof=0).astype(np.float64)
        self.sigma = np.where(sigma == 0.0, 1.0, sigma).astype(np.float64)
        return self

    # Terapkan transformasi Z-Score untuk matriks 2D atau vektor tunggal 1D
    def transform(self, X):
        if self.mu is None or self.sigma is None:
            raise ValueError("ZScoreScaler belum di-fit sebelum memanggil transform.")
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            if X_arr.shape[0] != self.mu.shape[0]:
                raise ValueError(
                    f"Dimensi vektor ({X_arr.shape[0]}) tidak cocok dengan scaler ({self.mu.shape[0]})."
                )
            return ((X_arr - self.mu) / self.sigma).astype(np.float64)
        if X_arr.ndim == 2:
            if X_arr.shape[1] != self.mu.shape[0]:
                raise ValueError(
                    f"Jumlah fitur ({X_arr.shape[1]}) tidak cocok dengan scaler ({self.mu.shape[0]})."
                )
            return ((X_arr - self.mu) / self.sigma).astype(np.float64)
        raise ValueError("Masukan transform harus berupa array 1D atau 2D.")

    # Gabungan fit dan transform pada data latih
    def fit_transform(self, X):
        return self.fit(X).transform(X)

    # Serialisasi parameter mu dan sigma ke format dictionary untuk model.json
    def to_dict(self):
        if self.mu is None or self.sigma is None:
            raise ValueError("ZScoreScaler belum di-fit sehingga tidak dapat diserialisasi.")
        return {
            "mu": self.mu.tolist(),
            "sigma": self.sigma.tolist(),
        }

    # Muat ulang ZScoreScaler dari dictionary model.json
    @classmethod
    def from_dict(cls, data):
        mu = np.asarray(data["mu"], dtype=np.float64)
        sigma = np.asarray(data["sigma"], dtype=np.float64)
        if mu.ndim != 1 or sigma.ndim != 1 or mu.shape[0] != sigma.shape[0]:
            raise ValueError("Parameter mu dan sigma tidak valid.")
        sigma = np.where(sigma == 0.0, 1.0, sigma).astype(np.float64)
        return cls(mu=mu, sigma=sigma)


# Pembentukan Confusion Matrix dengan baris = label aktual dan kolom = label prediksi (KF-04)
def compute_confusion_matrix(y_true, y_pred, num_classes=10):
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError("Panjang y_true dan y_pred harus sama.")
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true_arr, y_pred_arr), 1)
    return cm


# Perhitungan Accuracy, Macro Precision, Macro Recall, Macro F1-Score, dan metrik per kelas (KF-04)
def evaluate_predictions(y_true, y_pred, num_classes=10):
    cm = compute_confusion_matrix(y_true, y_pred, num_classes=num_classes)
    total = int(np.sum(cm))
    accuracy = float(np.trace(cm) / total) if total > 0 else 0.0

    per_class_precision = np.zeros(num_classes, dtype=np.float64)
    per_class_recall = np.zeros(num_classes, dtype=np.float64)
    per_class_f1 = np.zeros(num_classes, dtype=np.float64)

    # Hitung metrik per kelas dengan proteksi pembagian nol
    for k in range(num_classes):
        tp = float(cm[k, k])
        fp = float(np.sum(cm[:, k]) - tp)
        fn = float(np.sum(cm[k, :]) - tp)
        precision_k = tp / (tp + fp) if (tp + fp) > 0.0 else 0.0
        recall_k = tp / (tp + fn) if (tp + fn) > 0.0 else 0.0
        f1_k = (
            (2.0 * precision_k * recall_k) / (precision_k + recall_k)
            if (precision_k + recall_k) > 0.0
            else 0.0
        )
        per_class_precision[k] = precision_k
        per_class_recall[k] = recall_k
        per_class_f1[k] = f1_k

    return {
        "accuracy": accuracy,
        "macro_precision": float(np.mean(per_class_precision)),
        "macro_recall": float(np.mean(per_class_recall)),
        "macro_f1": float(np.mean(per_class_f1)),
        "per_class_precision": per_class_precision.tolist(),
        "per_class_recall": per_class_recall.tolist(),
        "per_class_f1": per_class_f1.tolist(),
        "confusion_matrix": cm,
    }
