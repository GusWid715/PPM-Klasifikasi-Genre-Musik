import argparse
import json
import os
import time
import matplotlib
import numpy as np
import pandas as pd

# Gunakan backend non-interaktif sebelum mengimpor pyplot agar tidak membuka jendela GUI
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.features import FEATURE_NAMES, GENRE_LABELS, extract_dataset_to_csv
from src.metrics import (
    ZScoreScaler,
    evaluate_predictions,
    stratified_kfold_split,
    stratified_train_test_split,
)
from src.model_rf import RandomForest
from src.model_svm import LinearSVM

# Konstanta baku path dan ruang pencarian Grid Search sesuai CONTEXT.md
RANDOM_SEED = 42
NUM_CLASSES = 10
SVM_EPOCHS = 300
RF_MAX_FEATURES = 6
RF_CRITERION = "Entropy"

DATASET_DIR = os.path.join("Data", "genres_original")
FEATURES_CSV = os.path.join("Data", "extracted_features.csv")
SKIPPED_LOG = os.path.join("results", "skipped_files.txt")
RESULTS_DIR = "results"
MODEL_JSON_PATH = "model.json"

SVM_GRID = [
    {"C": C, "eta": eta}
    for C in (0.1, 1.0, 10.0)
    for eta in (0.001, 0.01)
]
RF_GRID = [
    {"n_estimators": ne, "max_depth": md}
    for ne in (10, 20, 30)
    for md in (5, 10)
]
SCENARIOS = [
    ("S1", "SVM", 40, SVM_GRID),
    ("S2", "Random Forest", 40, RF_GRID),
    ("S3", "SVM", 42, SVM_GRID),
    ("S4", "Random Forest", 42, RF_GRID),
]


# Simpan gambar Confusion Matrix 10x10 beresolusi 300 DPI untuk laporan Bab IV
def save_confusion_matrix_plot(cm, scenario_id, model_type, num_features, accuracy, macro_f1, out_path):
    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(GENRE_LABELS))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(GENRE_LABELS, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(GENRE_LABELS, fontsize=9)
    ax.set_xlabel("Label Prediksi", fontsize=10)
    ax.set_ylabel("Label Aktual", fontsize=10)
    ax.set_title(
        f"Confusion Matrix {scenario_id} ({model_type}, {num_features} Fitur)\n"
        f"Accuracy = {accuracy * 100:.2f}% | Macro F1-Score = {macro_f1 * 100:.2f}%",
        fontsize=11,
        pad=12,
    )

    thresh = float(cm.max()) / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", color=color, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# Latih ulang model skenario tertentu pada seluruh data latih dan evaluasi pada data uji
def fit_and_evaluate_scenario(model_type, params, X_train, y_train, X_test, y_test):
    t0 = time.perf_counter()
    if model_type == "SVM":
        # Z-Score Tahap 2 (latih ulang) dan Tahap 3 (pengujian) khusus SVM
        scaler = ZScoreScaler()
        X_tr_ready = scaler.fit_transform(X_train)
        X_te_ready = scaler.transform(X_test)
        model = LinearSVM(
            C=params["C"],
            eta=params["eta"],
            epochs=SVM_EPOCHS,
            num_classes=NUM_CLASSES,
            random_seed=RANDOM_SEED,
        ).fit(X_tr_ready, y_train)
    else:
        # Random Forest menggunakan fitur skala asli tanpa standarisasi
        scaler = None
        X_te_ready = X_test
        model = RandomForest(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            max_features=RF_MAX_FEATURES,
            criterion=RF_CRITERION,
            num_classes=NUM_CLASSES,
            random_seed=RANDOM_SEED,
        ).fit(X_train, y_train)

    retrain_time = time.perf_counter() - t0
    y_pred = model.predict(X_te_ready)
    eval_res = evaluate_predictions(y_test, y_pred, num_classes=NUM_CLASSES)
    return model, scaler, y_pred, eval_res, retrain_time


# Susun payload kontrak model.json persis sesuai Bagian 6 CONTEXT.md
def build_model_payload(winner):
    model_type = winner["model_type"]
    params = winner["best_params_dict"]
    eval_res = winner["eval_res"]

    if model_type == "SVM":
        hyperparams = {
            "C": float(params["C"]),
            "eta": float(params["eta"]),
            "epochs": SVM_EPOCHS,
            "n_estimators": None,
            "max_depth": None,
            "max_features": None,
            "criterion": None,
        }
        scaler_dict = winner["scaler"].to_dict()
        svm_params = winner["model"].to_dict()
        rf_trees = None
    else:
        hyperparams = {
            "C": None,
            "eta": None,
            "epochs": None,
            "n_estimators": int(params["n_estimators"]),
            "max_depth": int(params["max_depth"]),
            "max_features": RF_MAX_FEATURES,
            "criterion": RF_CRITERION,
        }
        scaler_dict = None
        svm_params = None
        rf_trees = winner["model"].to_list()

    return {
        "selected_scenario": winner["scenario"],
        "model_type": model_type,
        "num_features": int(winner["num_features"]),
        "genre_labels": list(GENRE_LABELS),
        "hyperparameters": hyperparams,
        "test_metrics": {
            "accuracy": float(eval_res["accuracy"]),
            "macro_precision": float(eval_res["macro_precision"]),
            "macro_recall": float(eval_res["macro_recall"]),
            "macro_f1": float(eval_res["macro_f1"]),
        },
        "scaler": scaler_dict,
        "svm_params": svm_params,
        "rf_trees": rf_trees,
    }


# Muat ulang model dan scaler dari payload model.json untuk verifikasi inferensi
def load_model_from_payload(payload):
    model_type = payload["model_type"]
    hp = payload["hyperparameters"]
    num_features = int(payload["num_features"])
    if model_type == "SVM":
        scaler = ZScoreScaler.from_dict(payload["scaler"])
        model = LinearSVM.from_dict(
            payload["svm_params"],
            C=hp["C"],
            eta=hp["eta"],
            epochs=hp["epochs"],
            random_seed=RANDOM_SEED,
        )
        return model, scaler
    model = RandomForest.from_list(
        payload["rf_trees"],
        max_depth=hp["max_depth"],
        max_features=hp["max_features"],
        criterion=hp["criterion"],
        num_classes=len(payload["genre_labels"]),
        num_features=num_features,
        random_seed=RANDOM_SEED,
    )
    return model, None


# Verifikasi otomatis 7 poin Definition of Done (Bagian 7 CONTEXT.md)
def run_verification_checks(
    train_idx,
    test_idx,
    X_train_full,
    y_train,
    X_test_full,
    y_test,
    scenario_results,
    winner,
    total_time_sec,
):
    lines = []
    lines.append("=== TAHAP 6: RINGKASAN PELATIHAN & VERIFIKASI DEFINITION OF DONE ===")
    lines.append(f"Total waktu eksekusi pelatihan S1-S4 : {total_time_sec:.2f} detik")
    lines.append("")
    lines.append("--- Ringkasan Evaluasi 4 Skenario pada 200 Data Uji ---")
    for res in scenario_results:
        ev = res["eval_res"]
        mark = " <-- TERPILIH" if res["scenario"] == winner["scenario"] else ""
        lines.append(
            f"  {res['scenario']} | {res['model_type']:<13s} | {res['num_features']} fitur | "
            f"params={res['best_params_str']:<30s} | CV_F1={res['best_cv_f1']:.4f} | "
            f"Acc={ev['accuracy']:.4f} | mP={ev['macro_precision']:.4f} | "
            f"mR={ev['macro_recall']:.4f} | mF1={ev['macro_f1']:.4f}{mark}"
        )

    lines.append("")
    lines.append("--- Pemeriksaan Otomatis Definition of Done (7 Poin) ---")

    # Cek 1 (KF-01): Data/extracted_features.csv ada, 42 fitur numerik, 0 NaN, 0 Inf
    assert os.path.exists(FEATURES_CSV), "KF-01 GAGAL: Data/extracted_features.csv tidak ditemukan."
    df_csv = pd.read_csv(FEATURES_CSV)
    feat_matrix = df_csv[FEATURE_NAMES].to_numpy(dtype=np.float64)
    n_nan = int(np.isnan(feat_matrix).sum())
    n_inf = int(np.isinf(feat_matrix).sum())
    assert feat_matrix.shape[1] == 42 and n_nan == 0 and n_inf == 0, "KF-01 GAGAL: Fitur tidak valid."
    lines.append(f"[1] Cek KF-01 (CSV 42 fitur bersih) : PASSED (shape={df_csv.shape}, NaN={n_nan}, Inf={n_inf})")

    # Cek 2 (KF-02): Data uji tepat 200 (20 per genre) dan irisan indeks latih-uji = 0
    overlap = len(set(train_idx.tolist()) & set(test_idx.tolist()))
    test_counts = np.bincount(y_test, minlength=NUM_CLASSES)
    assert len(test_idx) == 200 and overlap == 0 and np.all(test_counts == 20), "KF-02 GAGAL: Split tidak valid."
    lines.append(f"[2] Cek KF-02 (Split 80:20)         : PASSED (train={len(train_idx)}, test={len(test_idx)}, irisan={overlap}, per_kelas={test_counts.tolist()})")

    # Cek 3 (KF-03 & KF-04): artefak CSV, JSON confusion matrix, dan 4 gambar PNG 300 DPI
    cv_df = pd.read_csv(os.path.join(RESULTS_DIR, "cv_tuning_results.csv"))
    summary_df = pd.read_csv(os.path.join(RESULTS_DIR, "test_evaluation_summary.csv"))
    per_class_df = pd.read_csv(os.path.join(RESULTS_DIR, "per_class_metrics.csv"))
    with open(os.path.join(RESULTS_DIR, "confusion_matrices.json"), "r", encoding="utf-8") as f:
        cm_json = json.load(f)
    assert len(cv_df) == 24, f"KF-03 GAGAL: cv_tuning_results.csv memiliki {len(cv_df)} baris (harus 24)."
    assert len(summary_df) == 4, f"KF-04 GAGAL: test_evaluation_summary.csv memiliki {len(summary_df)} baris (harus 4)."
    assert len(per_class_df) == 40, f"KF-04 GAGAL: per_class_metrics.csv memiliki {len(per_class_df)} baris (harus 40)."
    for sid in ("S1", "S2", "S3", "S4"):
        mat = np.asarray(cm_json[sid], dtype=np.int64)
        assert mat.shape == (10, 10) and int(np.sum(mat)) == 200, f"KF-04 GAGAL: CM {sid} tidak valid."
        png_path = os.path.join(RESULTS_DIR, f"cm_{sid}.png")
        assert os.path.exists(png_path) and os.path.getsize(png_path) > 0, f"KF-04 GAGAL: {png_path} kosong/hilang."
    lines.append("[3] Cek KF-03 & KF-04 (Artefak)     : PASSED (cv=24, summary=4, per_class=40, 4xCM 10x10 sum=200, 4xPNG >0B)")

    # Cek 4 (KF-05): model.json valid, skema kontrak lengkap, dan prediksi 200 data uji 100% identik
    assert os.path.exists(MODEL_JSON_PATH), "KF-05 GAGAL: model.json tidak ditemukan."
    model_size_kb = os.path.getsize(MODEL_JSON_PATH) / 1024.0
    with open(MODEL_JSON_PATH, "r", encoding="utf-8") as f:
        loaded_payload = json.load(f)
    required_keys = {
        "selected_scenario",
        "model_type",
        "num_features",
        "genre_labels",
        "hyperparameters",
        "test_metrics",
        "scaler",
        "svm_params",
        "rf_trees",
    }
    assert required_keys.issubset(loaded_payload.keys()), "KF-05 GAGAL: Kunci kontrak model.json tidak lengkap."
    nf = int(loaded_payload["num_features"])
    assert nf in (40, 42), "KF-05 GAGAL: num_features bukan 40 atau 42."
    if loaded_payload["model_type"] == "SVM":
        assert len(loaded_payload["scaler"]["mu"]) == nf
        assert len(loaded_payload["scaler"]["sigma"]) == nf
        assert len(loaded_payload["svm_params"]["weights"]) == 10
        assert len(loaded_payload["svm_params"]["weights"][0]) == nf
        assert loaded_payload["rf_trees"] is None
    else:
        assert loaded_payload["scaler"] is None
        assert loaded_payload["svm_params"] is None
        assert len(loaded_payload["rf_trees"]) == loaded_payload["hyperparameters"]["n_estimators"]

    reloaded_model, reloaded_scaler = load_model_from_payload(loaded_payload)
    X_te_win = X_test_full[:, :nf]
    X_te_ready = reloaded_scaler.transform(X_te_win) if reloaded_scaler is not None else X_te_win
    reloaded_preds = reloaded_model.predict(X_te_ready)
    assert np.array_equal(reloaded_preds, winner["y_pred"]), "KF-05 GAGAL: Prediksi reload tidak identik."
    lines.append(
        f"[4] Cek KF-05 (model.json)          : PASSED (skenario={loaded_payload['selected_scenario']}, "
        f"tipe={loaded_payload['model_type']}, num_features={nf}, ukuran={model_size_kb:.2f} KB, reload_identik=True)"
    )

    # Cek 5 (KF-13): inferensi 1 sampel dari model.json menghasilkan total skor 100% dan argmax cocok
    x_one = X_te_win[0]
    x_one_ready = reloaded_scaler.transform(x_one) if reloaded_scaler is not None else x_one
    scores_one = reloaded_model.predict_scores_percent(x_one_ready)
    pred_one = reloaded_model.predict(x_one_ready)
    sum_err = abs(float(np.sum(scores_one)) - 100.0)
    assert sum_err < 1e-4 and int(np.argmax(scores_one)) == int(pred_one), "KF-13 GAGAL: Skor inferensi tidak konsisten."
    lines.append(f"[5] Cek KF-13 (Inferensi 1 sampel)  : PASSED (sum_err={sum_err:.3e}, argmax==pred={int(pred_one)})")

    # Cek 6 (KN-02): pelatihan ulang skenario terpilih dengan seed=42 menghasilkan Macro F1 identik
    _, _, _, eval_run2, _ = fit_and_evaluate_scenario(
        winner["model_type"],
        winner["best_params_dict"],
        X_train_full[:, :nf],
        y_train,
        X_test_full[:, :nf],
        y_test,
    )
    f1_run1 = float(winner["eval_res"]["macro_f1"])
    f1_run2 = float(eval_run2["macro_f1"])
    f1_diff = abs(f1_run1 - f1_run2)
    assert f1_diff == 0.0, f"KN-02 GAGAL: Macro F1 berbeda ({f1_run1} vs {f1_run2})."
    lines.append(f"[6] Cek KN-02 (Reprodusibilitas)    : PASSED (f1_run1={f1_run1:.6f}, f1_run2={f1_run2:.6f}, diff={f1_diff:.3e})")

    # Cek 7 (KN-04): pindai seluruh file .py di root dan src/ untuk memastikan bebas impor sklearn
    forbidden_a = "import " + "sklearn"
    forbidden_b = "from " + "sklearn"
    scanned_files = []
    for fname in sorted(os.listdir(".")):
        if fname.endswith(".py") and os.path.isfile(fname):
            scanned_files.append(fname)
    src_dir = "src"
    if os.path.isdir(src_dir):
        for fname in sorted(os.listdir(src_dir)):
            if fname.endswith(".py"):
                scanned_files.append(os.path.join(src_dir, fname))
    violations = []
    for py_path in scanned_files:
        with open(py_path, "r", encoding="utf-8") as f:
            content = f.read()
        if forbidden_a in content or forbidden_b in content:
            violations.append(py_path)
    assert len(violations) == 0, f"KN-04 GAGAL: Ditemukan impor sklearn pada {violations}."
    lines.append(f"[7] Cek KN-04 (Bebas sklearn)       : PASSED (dipindai {len(scanned_files)} berkas .py: {scanned_files})")

    lines.append("")
    lines.append("STATUS KESELURUHAN TAHAP 6 (DEFINITION OF DONE): PASSED")

    report_text = "\n".join(lines) + "\n"
    report_path = os.path.join(RESULTS_DIR, "tahap6_train_check.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    print("\n" + report_text, flush=True)


# Orkestrasi penuh Fase Pelatihan & Pengujian Offline (KF-01 s.d. KF-05)
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    t_start = time.perf_counter()

    # Langkah 1: Ekstraksi fitur GTZAN bila diminta atau cache CSV belum tersedia (KF-01)
    if args.extract or not os.path.exists(FEATURES_CSV):
        print("[KF-01] Menjalankan ekstraksi fitur dataset GTZAN...", flush=True)
        n_valid, skipped = extract_dataset_to_csv(DATASET_DIR, FEATURES_CSV, SKIPPED_LOG)
        print(f"[KF-01] Ekstraksi selesai: {n_valid} valid, {len(skipped)} dilewati.", flush=True)
    else:
        print(f"[KF-01] Memuat cache fitur dari {FEATURES_CSV}.", flush=True)

    df = pd.read_csv(FEATURES_CSV)
    X_all = df[FEATURE_NAMES].to_numpy(dtype=np.float64)
    y_all = df["label_idx"].to_numpy(dtype=np.int64)

    # Langkah 2: Pembagian Stratified Split 80:20 dan 5-Fold CV sekali pakai (KF-02 & KF-03)
    train_idx, test_idx = stratified_train_test_split(y_all, test_ratio=0.20, random_seed=RANDOM_SEED)
    X_train_full, y_train = X_all[train_idx], y_all[train_idx]
    X_test_full, y_test = X_all[test_idx], y_all[test_idx]
    folds = stratified_kfold_split(y_train, n_splits=5, random_seed=RANDOM_SEED)
    print(f"[KF-02] Split selesai: train={len(train_idx)}, test={len(test_idx)}, folds={len(folds)}.", flush=True)

    cv_rows = []
    summary_rows = []
    per_class_rows = []
    cm_payload = {"genre_labels": list(GENRE_LABELS)}
    scenario_results = []

    # Langkah 3: Grid Search 5-Fold CV, latih ulang terbaik, dan uji pada S1 s.d. S4 (KF-03 & KF-04)
    for scenario_id, model_type, num_features, grid in SCENARIOS:
        print(f"\n[{scenario_id}] Mulai tuning {model_type} ({num_features} fitur)...", flush=True)
        X_tr = X_train_full[:, :num_features]
        X_te = X_test_full[:, :num_features]

        best_cv_f1 = -1.0
        best_idx_in_scenario = 0
        best_params = None
        scenario_cv_rows = []

        for combo_idx, params in enumerate(grid):
            t_cv = time.perf_counter()
            fold_f1s = []
            for f_tr, f_va in folds:
                if model_type == "SVM":
                    # Z-Score Tahap 1 (CV): fit hanya pada 4 fold latih untuk mencegah data leakage
                    fold_scaler = ZScoreScaler()
                    X_f_tr = fold_scaler.fit_transform(X_tr[f_tr])
                    X_f_va = fold_scaler.transform(X_tr[f_va])
                    fold_model = LinearSVM(
                        C=params["C"],
                        eta=params["eta"],
                        epochs=SVM_EPOCHS,
                        num_classes=NUM_CLASSES,
                        random_seed=RANDOM_SEED,
                    ).fit(X_f_tr, y_train[f_tr])
                    val_pred = fold_model.predict(X_f_va)
                else:
                    fold_model = RandomForest(
                        n_estimators=params["n_estimators"],
                        max_depth=params["max_depth"],
                        max_features=RF_MAX_FEATURES,
                        criterion=RF_CRITERION,
                        num_classes=NUM_CLASSES,
                        random_seed=RANDOM_SEED,
                    ).fit(X_tr[f_tr], y_train[f_tr])
                    val_pred = fold_model.predict(X_tr[f_va])

                fold_f1 = evaluate_predictions(y_train[f_va], val_pred, num_classes=NUM_CLASSES)["macro_f1"]
                fold_f1s.append(float(fold_f1))

            cv_time = time.perf_counter() - t_cv
            mean_cv = float(np.mean(fold_f1s))
            std_cv = float(np.std(fold_f1s, ddof=0))

            # Aturan tie-break ketat (>): jika seri, kombinasi lebih awal tetap terpilih
            if mean_cv > best_cv_f1:
                best_cv_f1 = mean_cv
                best_idx_in_scenario = combo_idx
                best_params = params

            row = {
                "scenario": scenario_id,
                "model_type": model_type,
                "num_features": num_features,
                "C": params.get("C", None),
                "eta": params.get("eta", None),
                "n_estimators": params.get("n_estimators", None),
                "max_depth": params.get("max_depth", None),
                "fold_1_f1": fold_f1s[0],
                "fold_2_f1": fold_f1s[1],
                "fold_3_f1": fold_f1s[2],
                "fold_4_f1": fold_f1s[3],
                "fold_5_f1": fold_f1s[4],
                "mean_cv_macro_f1": mean_cv,
                "std_cv_macro_f1": std_cv,
                "cv_time_sec": cv_time,
                "is_best_in_scenario": False,
            }
            scenario_cv_rows.append(row)
            print(
                f"  [{scenario_id}] {params} -> mean_cv_f1={mean_cv:.4f} (std={std_cv:.4f}) | {cv_time:.2f}s",
                flush=True,
            )

        scenario_cv_rows[best_idx_in_scenario]["is_best_in_scenario"] = True
        cv_rows.extend(scenario_cv_rows)

        # Latih ulang kombinasi terbaik pada 799 data latih dan evaluasi pada 200 data uji
        model, scaler, y_pred, eval_res, retrain_time = fit_and_evaluate_scenario(
            model_type, best_params, X_tr, y_train, X_te, y_test
        )
        if model_type == "SVM":
            params_str = f"C={best_params['C']}, eta={best_params['eta']}"
        else:
            params_str = f"n_estimators={best_params['n_estimators']}, max_depth={best_params['max_depth']}"

        print(
            f"  [{scenario_id}] Terbaik ({params_str}) -> Test Acc={eval_res['accuracy']:.4f}, "
            f"Macro F1={eval_res['macro_f1']:.4f} ({retrain_time:.2f}s)",
            flush=True,
        )

        # Simpan plot Confusion Matrix 300 DPI dan data matriks ke JSON
        cm = eval_res["confusion_matrix"]
        cm_payload[scenario_id] = cm.tolist()
        cm_png_path = os.path.join(RESULTS_DIR, f"cm_{scenario_id}.png")
        save_confusion_matrix_plot(
            cm,
            scenario_id,
            model_type,
            num_features,
            eval_res["accuracy"],
            eval_res["macro_f1"],
            cm_png_path,
        )

        # Catat metrik per kelas (10 genre) untuk skenario ini
        for k, genre in enumerate(GENRE_LABELS):
            per_class_rows.append(
                {
                    "scenario": scenario_id,
                    "model_type": model_type,
                    "num_features": num_features,
                    "label_idx": k,
                    "genre": genre,
                    "precision": eval_res["per_class_precision"][k],
                    "recall": eval_res["per_class_recall"][k],
                    "f1_score": eval_res["per_class_f1"][k],
                }
            )

        scenario_results.append(
            {
                "scenario": scenario_id,
                "model_type": model_type,
                "num_features": num_features,
                "best_params_dict": best_params,
                "best_params_str": params_str,
                "best_cv_f1": best_cv_f1,
                "model": model,
                "scaler": scaler,
                "y_pred": y_pred,
                "eval_res": eval_res,
                "retrain_time_sec": retrain_time,
            }
        )

    # Langkah 4: Pilih model terbaik berdasarkan Macro F1-Score tertinggi pada 200 data uji (KF-05)
    winner = scenario_results[0]
    for res in scenario_results[1:]:
        if res["eval_res"]["macro_f1"] > winner["eval_res"]["macro_f1"]:
            winner = res

    for res in scenario_results:
        ev = res["eval_res"]
        summary_rows.append(
            {
                "scenario": res["scenario"],
                "model_type": res["model_type"],
                "num_features": res["num_features"],
                "best_params": res["best_params_str"],
                "best_cv_macro_f1": res["best_cv_f1"],
                "accuracy": ev["accuracy"],
                "macro_precision": ev["macro_precision"],
                "macro_recall": ev["macro_recall"],
                "macro_f1": ev["macro_f1"],
                "retrain_time_sec": res["retrain_time_sec"],
                "is_selected": res["scenario"] == winner["scenario"],
            }
        )

    # Simpan seluruh tabel hasil dan Confusion Matrix ke folder results/
    pd.DataFrame(cv_rows).to_csv(os.path.join(RESULTS_DIR, "cv_tuning_results.csv"), index=False)
    pd.DataFrame(summary_rows).to_csv(os.path.join(RESULTS_DIR, "test_evaluation_summary.csv"), index=False)
    pd.DataFrame(per_class_rows).to_csv(os.path.join(RESULTS_DIR, "per_class_metrics.csv"), index=False)
    with open(os.path.join(RESULTS_DIR, "confusion_matrices.json"), "w", encoding="utf-8") as f:
        json.dump(cm_payload, f, indent=2)

    # Ekspor model terpilih ke model.json berformat ringkas di root direktori
    model_payload = build_model_payload(winner)
    with open(MODEL_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(model_payload, f, separators=(",", ":"))

    total_time_sec = time.perf_counter() - t_start

    # Langkah 5: Jalankan verifikasi otomatis 7 poin Definition of Done
    run_verification_checks(
        train_idx=train_idx,
        test_idx=test_idx,
        X_train_full=X_train_full,
        y_train=y_train,
        X_test_full=X_test_full,
        y_test=y_test,
        scenario_results=scenario_results,
        winner=winner,
        total_time_sec=total_time_sec,
    )


if __name__ == "__main__":
    main()
