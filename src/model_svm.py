import numpy as np


# Implementasi mandiri Support Vector Machine Linear multikelas One-vs-Rest dengan optimasi SGD
class LinearSVM:
    def __init__(self, C=1.0, eta=0.01, epochs=300, num_classes=10, random_seed=42):
        self.C = float(C)
        self.eta = float(eta)
        self.epochs = int(epochs)
        self.num_classes = int(num_classes)
        self.random_seed = int(random_seed)
        self.weights = None
        self.biases = None

    # Pelatihan 10 model biner OvR menggunakan SGD selama epochs iterasi sesuai flowchart
    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64)
        if X_arr.ndim != 2 or X_arr.shape[0] == 0:
            raise ValueError("Masukan X untuk fit harus berupa matriks 2D tidak kosong.")
        if y_arr.ndim != 1 or y_arr.shape[0] != X_arr.shape[0]:
            raise ValueError("Panjang label y harus sama dengan jumlah baris X.")

        n, d = X_arr.shape
        W = np.zeros((self.num_classes, d), dtype=np.float64)
        b = np.zeros(self.num_classes, dtype=np.float64)

        # Bentuk matriks label biner OvR (+1.0 untuk kelas target, -1.0 untuk kelas lainnya)
        Y_bin = np.full((n, self.num_classes), -1.0, dtype=np.float64)
        Y_bin[np.arange(n), y_arr] = 1.0

        rng = np.random.default_rng(self.random_seed)
        decay = 1.0 - self.eta
        eta_C = self.eta * self.C

        # Iterasi pelatihan SGD dengan pembaruan terlampir per sampel untuk seluruh kelas
        for _ in range(self.epochs):
            indices = rng.permutation(n)
            for i in indices:
                x_i = X_arr[i]
                y_bin = Y_bin[i]
                margins = y_bin * (W @ x_i + b)
                W *= decay
                violated = margins < 1.0
                if np.any(violated):
                    step = eta_C * y_bin[violated]
                    W[violated] += np.outer(step, x_i)
                    b[violated] += step

        self.weights = W
        self.biases = b
        return self

    # Hitung skor keputusan linear f_k(x) = w_k . x + b_k untuk masukan 1D atau 2D
    def decision_function(self, X):
        if self.weights is None or self.biases is None:
            raise ValueError("Model LinearSVM belum dilatih.")
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            if X_arr.shape[0] != self.weights.shape[1]:
                raise ValueError(
                    f"Dimensi fitur ({X_arr.shape[0]}) tidak cocok dengan model ({self.weights.shape[1]})."
                )
            return (self.weights @ X_arr + self.biases).astype(np.float64)
        if X_arr.ndim == 2:
            if X_arr.shape[1] != self.weights.shape[1]:
                raise ValueError(
                    f"Jumlah fitur ({X_arr.shape[1]}) tidak cocok dengan model ({self.weights.shape[1]})."
                )
            return (X_arr @ self.weights.T + self.biases).astype(np.float64)
        raise ValueError("Masukan X harus berupa array 1D atau 2D.")

    # Konversi skor keputusan menjadi persentase keyakinan 0-100% menggunakan Softmax stabil
    def predict_scores_percent(self, X):
        scores = self.decision_function(X)
        shifted = scores - np.max(scores, axis=-1, keepdims=True)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
        return (probs * 100.0).astype(np.float64)

    # Prediksi indeks kelas genre berdasarkan argmax skor keputusan
    def predict(self, X):
        scores = self.decision_function(X)
        if scores.ndim == 1:
            return int(np.argmax(scores))
        return np.argmax(scores, axis=1).astype(np.int64)

    # Serialisasi bobot dan bias ke format dictionary untuk model.json
    def to_dict(self):
        if self.weights is None or self.biases is None:
            raise ValueError("Model LinearSVM belum dilatih sehingga tidak dapat diserialisasi.")
        return {
            "weights": self.weights.tolist(),
            "biases": self.biases.tolist(),
        }

    # Muat ulang LinearSVM dari dictionary parameter model.json
    @classmethod
    def from_dict(cls, data, C=1.0, eta=0.01, epochs=300, random_seed=42):
        weights = np.asarray(data["weights"], dtype=np.float64)
        biases = np.asarray(data["biases"], dtype=np.float64)
        if weights.ndim != 2 or biases.ndim != 1 or weights.shape[0] != biases.shape[0]:
            raise ValueError("Dimensi parameter weights dan biases tidak valid.")
        model = cls(
            C=C,
            eta=eta,
            epochs=epochs,
            num_classes=weights.shape[0],
            random_seed=random_seed,
        )
        model.weights = weights
        model.biases = biases
        return model
