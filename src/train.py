"""
train.py
========
Xây dựng, huấn luyện và so sánh hai mô hình:
  • ANN  — Mạng nơ-ron truyền thẳng (Feedforward Neural Network)
  • LSTM — Long Short-Term Memory (coi feature sequence như chuỗi thời gian)

Kết quả huấn luyện được lưu vào:
  models/ann_model.keras
  models/lstm_model.keras
  results/training_history.json
  results/comparison_report.txt
  results/plots/   (các biểu đồ)
"""

import os, json, time, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator
import seaborn as sns

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers, callbacks
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, f1_score, roc_auc_score)
from sklearn.preprocessing import label_binarize

# Sử lý mất cân bằng dữ liệu 
from sklearn.utils.class_weight import compute_class_weight


# Local
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import load_and_preprocess, load_processed, PROC_DIR

# ─── Đường dẫn ────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR   = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
PLOTS_DIR   = os.path.join(RESULTS_DIR, "plots")
for d in [MODEL_DIR, RESULTS_DIR, PLOTS_DIR]:
    os.makedirs(d, exist_ok=True)

# ─── Hằng số ──────────────────────────────────────────────────────────────────
NUM_CLASSES  = 3
CLASS_NAMES  = ["Fail\n(<10)", "Pass\n(10-14)", "Good\n(≥15)"]
EPOCHS       = 120
BATCH_SIZE   = 16
LR           = 1e-3
SEED         = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

# ─── Màu sắc & style ──────────────────────────────────────────────────────────
ANN_COLOR  = "#4F86C6"   # xanh dương
LSTM_COLOR = "#E05C5C"   # đỏ cam
BG_COLOR   = "#0D1117"
TEXT_COLOR = "#E6EDF3"
GRID_COLOR = "#21262D"

plt.rcParams.update({
    "figure.facecolor": BG_COLOR,
    "axes.facecolor":   BG_COLOR,
    "axes.edgecolor":   GRID_COLOR,
    "axes.labelcolor":  TEXT_COLOR,
    "xtick.color":      TEXT_COLOR,
    "ytick.color":      TEXT_COLOR,
    "text.color":       TEXT_COLOR,
    "grid.color":       GRID_COLOR,
    "legend.facecolor": "#161B22",
    "legend.edgecolor": GRID_COLOR,
    "font.family":      "monospace",
})


# ══════════════════════════════════════════════════════════════════════════════
# 1. KIẾN TRÚC MÔ HÌNH
# ══════════════════════════════════════════════════════════════════════════════

def build_ann(input_dim: int) -> keras.Model:
    """
    ANN: 3 lớp Dense + Dropout + BatchNorm
    Dense(128) → Dense(64) → Dense(32) → Softmax(3)
    """
    inp = keras.Input(shape=(input_dim,), name="input")
    x = layers.Dense(128, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4),
                     name="dense_1")(inp)
    x = layers.BatchNormalization(name="bn_1")(x)
    x = layers.Dropout(0.3, name="drop_1")(x)

    x = layers.Dense(64, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4),
                     name="dense_2")(x)
    x = layers.BatchNormalization(name="bn_2")(x)
    x = layers.Dropout(0.2, name="drop_2")(x)

    x = layers.Dense(32, activation="relu", name="dense_3")(x)
    x = layers.Dropout(0.1, name="drop_3")(x)

    out = layers.Dense(NUM_CLASSES, activation="softmax", name="output")(x)
    model = keras.Model(inp, out, name="ANN")
    return model


def build_lstm(input_dim: int) -> keras.Model:
    """
    LSTM: reshape vector đặc trưng → chuỗi 1D, 2 lớp LSTM song song
    (input_dim,) → (input_dim, 1) → LSTM(64) → LSTM(32) → Softmax(3)
    """
    inp = keras.Input(shape=(input_dim,), name="input")
    # Coi mỗi feature là 1 bước thời gian (univariate time series)
    x = layers.Reshape((input_dim, 1), name="reshape")(inp)

    x = layers.LSTM(64, return_sequences=True,
                    dropout=0.2, recurrent_dropout=0.1,
                    name="lstm_1")(x)
    x = layers.LSTM(32, return_sequences=False,
                    dropout=0.2, recurrent_dropout=0.1,
                    name="lstm_2")(x)

    x = layers.Dense(32, activation="relu", name="dense_1")(x)
    x = layers.Dropout(0.2, name="drop_1")(x)

    out = layers.Dense(NUM_CLASSES, activation="softmax", name="output")(x)
    model = keras.Model(inp, out, name="LSTM")
    return model


# ══════════════════════════════════════════════════════════════════════════════
# 2. HUẤN LUYỆN
# ══════════════════════════════════════════════════════════════════════════════

def train_model(model: keras.Model,
                X_train, y_train, X_val, y_val,
                save_path: str,
                class_weights=None):
    model.compile(
        optimizer=keras.optimizers.Adam(LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    cb_list = [
        callbacks.EarlyStopping(
            monitor="val_accuracy", patience=20,
            restore_best_weights=True, verbose=0),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=10,
            min_lr=1e-6, verbose=0),
        callbacks.ModelCheckpoint(
            save_path, monitor="val_accuracy",
            save_best_only=True, verbose=0),
    ]

    t0 = time.time()
    hist = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=cb_list,
    class_weight=class_weights,
    verbose=1,
    )

    train_time = time.time() - t0
    print(f"  ⏱  Thời gian huấn luyện: {train_time:.1f}s")
    return hist, train_time


# ══════════════════════════════════════════════════════════════════════════════
# 3. ĐÁNH GIÁ
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_model(model: keras.Model, X_test, y_test,
                   model_name: str) -> dict:
    y_pred_prob = model.predict(X_test, verbose=0)
    y_pred      = np.argmax(y_pred_prob, axis=1)

    acc    = accuracy_score(y_test, y_pred)
    f1_mac = f1_score(y_test, y_pred, average="macro")
    f1_w   = f1_score(y_test, y_pred, average="weighted")

    # AUC (one-vs-rest)
    y_bin = label_binarize(y_test, classes=[0, 1, 2])
    try:
        auc = roc_auc_score(y_bin, y_pred_prob, multi_class="ovr")
    except Exception:
        auc = float("nan")

    cm     = confusion_matrix(y_test, y_pred)
    report = classification_report(
        y_test, y_pred,
        target_names=["Fail", "Pass", "Good"],
        output_dict=True)

    metrics = {
        "model":      model_name,
        "accuracy":   round(acc,    4),
        "f1_macro":   round(f1_mac, 4),
        "f1_weighted":round(f1_w,   4),
        "auc_ovr":    round(auc,    4),
        "cm":         cm.tolist(),
        "report":     report,
    }
    return metrics, y_pred, y_pred_prob


# ══════════════════════════════════════════════════════════════════════════════
# 4. BIỂU ĐỒ
# ══════════════════════════════════════════════════════════════════════════════

def plot_training_curves(ann_hist, lstm_hist):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor(BG_COLOR)

    metrics_pairs = [
        ("accuracy", "val_accuracy", "Accuracy"),
        ("loss",     "val_loss",     "Loss"),
    ]
    for ax, (tr_k, va_k, title) in zip(axes, metrics_pairs):
        ann_tr  = ann_hist.history[tr_k]
        ann_va  = ann_hist.history[va_k]
        lstm_tr = lstm_hist.history[tr_k]
        lstm_va = lstm_hist.history[va_k]

        ax.plot(ann_tr,  color=ANN_COLOR,  lw=2,   label="ANN Train")
        ax.plot(ann_va,  color=ANN_COLOR,  lw=2,
                linestyle="--",             label="ANN Val")
        ax.plot(lstm_tr, color=LSTM_COLOR, lw=2,   label="LSTM Train")
        ax.plot(lstm_va, color=LSTM_COLOR, lw=2,
                linestyle="--",             label="LSTM Val")

        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, alpha=0.3)

    fig.suptitle("So sánh quá trình huấn luyện ANN vs LSTM",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "training_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=BG_COLOR)
    plt.close()
    print(f"  💾 {path}")


def plot_confusion_matrices(ann_cm, lstm_cm):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor(BG_COLOR)

    for ax, cm, name, color in [
        (axes[0], np.array(ann_cm),  "ANN",  ANN_COLOR),
        (axes[1], np.array(lstm_cm), "LSTM", LSTM_COLOR),
    ]:
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list(
            "custom", [BG_COLOR, color], N=256)

        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        im = ax.imshow(cm_norm, cmap=cmap, vmin=0, vmax=1)
        plt.colorbar(im, ax=ax, fraction=0.046)

        tick_labels = ["Fail", "Pass", "Good"]
        ax.set_xticks(range(3));  ax.set_xticklabels(tick_labels)
        ax.set_yticks(range(3));  ax.set_yticklabels(tick_labels)
        ax.set_xlabel("Dự đoán");  ax.set_ylabel("Thực tế")
        ax.set_title(f"Confusion Matrix — {name}",
                     fontsize=12, fontweight="bold")

        for i in range(3):
            for j in range(3):
                val  = cm[i, j]
                pct  = cm_norm[i, j]
                text = f"{val}\n({pct:.0%})"
                fg   = "white" if pct < 0.5 else BG_COLOR
                ax.text(j, i, text, ha="center", va="center",
                        fontsize=10, color=fg, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "confusion_matrices.png")
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=BG_COLOR)
    plt.close()
    print(f"  💾 {path}")


def plot_metrics_comparison(ann_m: dict, lstm_m: dict):
    metrics = ["accuracy", "f1_macro", "f1_weighted", "auc_ovr"]
    labels  = ["Accuracy", "F1 Macro", "F1 Weighted", "AUC OvR"]
    ann_vals  = [ann_m[k]  for k in metrics]
    lstm_vals = [lstm_m[k] for k in metrics]

    x = np.arange(len(metrics))
    w = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(BG_COLOR)

    bars_a = ax.bar(x - w/2, ann_vals,  w, color=ANN_COLOR,
                    alpha=0.85, label="ANN",  edgecolor="white", linewidth=0.5)
    bars_l = ax.bar(x + w/2, lstm_vals, w, color=LSTM_COLOR,
                    alpha=0.85, label="LSTM", edgecolor="white", linewidth=0.5)

    for bars in [bars_a, bars_l]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.005,
                    f"{h:.3f}", ha="center", va="bottom",
                    fontsize=9, fontweight="bold")

    ax.set_xticks(x);  ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("So sánh chỉ số đánh giá — ANN vs LSTM",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "metrics_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=BG_COLOR)
    plt.close()
    print(f"  💾 {path}")


def plot_class_distribution(y_train, y_val, y_test):
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor(BG_COLOR)

    colors_split = ["#4FC3F7", "#81C784", "#FFB74D"]
    split_names  = ["Train", "Val", "Test"]
    splits       = [y_train, y_val, y_test]
    x = np.arange(3)   # 3 classes
    w = 0.25

    for i, (sname, sp, sc) in enumerate(zip(split_names, splits, colors_split)):
        counts = [np.sum(sp == c) for c in range(3)]
        ax.bar(x + (i - 1) * w, counts, w,
               label=sname, color=sc, alpha=0.85,
               edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(["Fail (<10)", "Pass (10-14)", "Good (≥15)"])
    ax.set_ylabel("Số lượng mẫu")
    ax.set_title("Phân phối lớp theo tập dữ liệu",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "class_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=BG_COLOR)
    plt.close()
    print(f"  💾 {path}")


# ══════════════════════════════════════════════════════════════════════════════
# 5. BÁO CÁO
# ══════════════════════════════════════════════════════════════════════════════

def write_report(ann_m, lstm_m, ann_time, lstm_time,
                 ann_params, lstm_params):
    lines = []
    sep   = "=" * 60

    lines += [
        sep,
        "  BÁO CÁO SO SÁNH ANN vs LSTM",
        "  Bài toán: Dự đoán kết quả học tập sinh viên",
        sep, "",
        "── CẤU HÌNH THỰC NGHIỆM ──────────────────────────────",
        f"  Epochs tối đa  : {EPOCHS}",
        f"  Batch size      : {BATCH_SIZE}",
        f"  Learning rate   : {LR}",
        f"  Early stopping  : patience=20 (val_accuracy)",
        "",
        "── SỐ LƯỢNG THAM SỐ ──────────────────────────────────",
        f"  ANN  : {ann_params:,} tham số",
        f"  LSTM : {lstm_params:,} tham số",
        "",
        "── THỜI GIAN HUẤN LUYỆN ──────────────────────────────",
        f"  ANN  : {ann_time:.1f}s",
        f"  LSTM : {lstm_time:.1f}s",
        "",
        "── CHỈ SỐ ĐÁNH GIÁ TRÊN TẬP TEST ────────────────────",
        f"{'Metric':<18} {'ANN':>10} {'LSTM':>10} {'Chênh lệch':>12}",
        "-" * 54,
    ]

    for key, label in [
        ("accuracy",    "Accuracy   "),
        ("f1_macro",    "F1 Macro   "),
        ("f1_weighted", "F1 Weighted"),
        ("auc_ovr",     "AUC (OvR)  "),
    ]:
        a, l = ann_m[key], lstm_m[key]
        diff = l - a
        sign = "+" if diff >= 0 else ""
        lines.append(
            f"  {label:<16} {a:>10.4f} {l:>10.4f} {sign}{diff:>10.4f}"
        )

    lines += [
        "",
        "── CLASSIFICATION REPORT — ANN ───────────────────────",
    ]
    rpt_a = ann_m["report"]
    for cls in ["Fail", "Pass", "Good"]:
        r = rpt_a[cls]
        lines.append(
            f"  {cls:<6}  P={r['precision']:.3f}  "
            f"R={r['recall']:.3f}  F1={r['f1-score']:.3f}  "
            f"N={r['support']}"
        )

    lines += [
        "",
        "── CLASSIFICATION REPORT — LSTM ──────────────────────",
    ]
    rpt_l = lstm_m["report"]
    for cls in ["Fail", "Pass", "Good"]:
        r = rpt_l[cls]
        lines.append(
            f"  {cls:<6}  P={r['precision']:.3f}  "
            f"R={r['recall']:.3f}  F1={r['f1-score']:.3f}  "
            f"N={r['support']}"
        )

    # Kết luận
    winner = "ANN" if ann_m["f1_macro"] >= lstm_m["f1_macro"] else "LSTM"
    lines += [
        "",
        "── KẾT LUẬN ──────────────────────────────────────────",
        f"  Mô hình tốt hơn theo F1 Macro: {winner}",
        "",
        "  Phân tích:",
        "  • ANN phù hợp với dữ liệu dạng bảng, ít tham số,",
        "    huấn luyện nhanh hơn.",
        "  • LSTM coi vector đặc trưng như chuỗi 1D; có thể",
        "    học được tương quan thứ tự giữa các đặc trưng.",
        "  • Với dataset nhỏ, ANN thường ổn định hơn LSTM.",
        sep,
    ]

    report_path = os.path.join(RESULTS_DIR, "comparison_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  💾 {report_path}")
    print("\n" + "\n".join(lines))


# ══════════════════════════════════════════════════════════════════════════════
# 6. MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "═" * 60)
    print("  STUDENT PERFORMANCE — ANN vs LSTM")
    print("═" * 60)

    # ── Load / preprocess ─────────────────────────────────────────────────────
    proc_files = ["X_train.npy", "X_val.npy", "X_test.npy",
                  "y_train.npy", "y_val.npy", "y_test.npy"]
    if all(os.path.exists(os.path.join(PROC_DIR, f)) for f in proc_files):
        print("\n[Data] Đang load dữ liệu đã xử lý …")
        X_train, X_val, X_test, y_train, y_val, y_test, feat = load_processed()
    else:
        print("\n[Data] Đang tiền xử lý …")
        X_train, X_val, X_test, y_train, y_val, y_test, feat = \
            load_and_preprocess()

    input_dim = X_train.shape[1]
    print(f"  Số đặc trưng: {input_dim}")

    # sử lý mất cân bằng dữ liệu
    # ===== CLASS WEIGHT =====
    classes = np.unique(y_train)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train
    )

    class_weights = dict(zip(classes, weights))

    print("\nClass Weights:")
    print(class_weights)


    # Phân phối lớp
    plot_class_distribution(y_train, y_val, y_test)

    # ── Huấn luyện ANN ───────────────────────────────────────────────────────
    print("\n[ANN] Đang xây dựng mô hình …")
    ann = build_ann(input_dim)
    ann.summary()

    print("\n[ANN] Đang huấn luyện …")
    ann_hist, ann_time = train_model(
    ann,
    X_train,
    y_train,
    X_val,
    y_val,
    save_path=os.path.join(MODEL_DIR, "ann_model.keras"),
    class_weights=class_weights
    )

    # ── Huấn luyện LSTM ──────────────────────────────────────────────────────
    print("\n[LSTM] Đang xây dựng mô hình …")
    lstm = build_lstm(input_dim)
    lstm.summary()

    print("\n[LSTM] Đang huấn luyện …")
    lstm_hist, lstm_time = train_model(
    lstm,
    X_train,
    y_train,
    X_val,
    y_val,
    save_path=os.path.join(MODEL_DIR, "lstm_model.keras"),
    class_weights=class_weights
    )

    # ── Đánh giá ─────────────────────────────────────────────────────────────
    print("\n[Eval] Đánh giá trên tập test …")
    ann_m,  y_ann_pred,  y_ann_prob  = evaluate_model(ann,  X_test, y_test, "ANN")
    lstm_m, y_lstm_pred, y_lstm_prob = evaluate_model(lstm, X_test, y_test, "LSTM")

    # ── Biểu đồ ──────────────────────────────────────────────────────────────
    print("\n[Plot] Đang vẽ biểu đồ …")
    plot_training_curves(ann_hist, lstm_hist)
    plot_confusion_matrices(ann_m["cm"], lstm_m["cm"])
    plot_metrics_comparison(ann_m, lstm_m)

    # ── Báo cáo ──────────────────────────────────────────────────────────────
    print("\n[Report] Đang tạo báo cáo …")
    write_report(
        ann_m, lstm_m, ann_time, lstm_time,
        ann.count_params(), lstm.count_params()
    )

    # ── Lưu history ──────────────────────────────────────────────────────────
    # Deep-copy metrics trước khi xoá "report" để tránh ảnh hưởng write_report
    import copy
    ann_m_save  = copy.deepcopy(ann_m)
    lstm_m_save = copy.deepcopy(lstm_m)
    ann_m_save.pop("report", None)
    lstm_m_save.pop("report", None)
    # cm là list rồi, không cần chuyển thêm

    history_data = {
        "ann":  {k: [float(v) for v in vals]
                 for k, vals in ann_hist.history.items()},
        "lstm": {k: [float(v) for v in vals]
                 for k, vals in lstm_hist.history.items()},
        "ann_metrics":  ann_m_save,
        "lstm_metrics": lstm_m_save,
        "ann_train_time_s":  ann_time,
        "lstm_train_time_s": lstm_time,
    }

    with open(os.path.join(RESULTS_DIR, "training_history.json"), "w") as f:
        json.dump(history_data, f, indent=2)

    print("\nHoàn tất!  Xem kết quả tại thư mục: results/")


if __name__ == "__main__":
    main()