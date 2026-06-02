"""
preprocess.py
=============
Tiền xử lý dữ liệu Student Performance (mat2.csv) cho ANN và LSTM.

Pipeline:
  1. Load dữ liệu thô
  2. Encode biến phân loại (Label/One-hot)
  3. Tạo nhãn phân loại G3: Fail(<10) / Pass(10-14) / Good(15-20)
  4. Chuẩn hoá đặc trưng số (StandardScaler)
  5. Lưu train/val/test split ra data/processed/
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

# ─── Đường dẫn ────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH   = os.path.join(BASE_DIR, "data", "raw", "student_10000.csv")
PROC_DIR   = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
os.makedirs(PROC_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ─── Cột nhị phân (yes/no) ────────────────────────────────────────────────────
BINARY_COLS = ["schoolsup", "famsup", "paid", "activities",
               "nursery", "higher", "internet", "romantic"]

# ─── Cột phân loại multi-class ────────────────────────────────────────────────
CAT_COLS = ["school", "sex", "address", "famsize", "Pstatus",
            "Mjob", "Fjob", "reason", "guardian"]

# ─── Cột số ───────────────────────────────────────────────────────────────────
NUM_COLS = ["age", "Medu", "Fedu", "traveltime", "studytime",
            "failures", "famrel", "freetime", "goout",
            "Dalc", "Walc", "health", "absences", "G1", "G2"]


def label_grade(g3: float) -> int:
    """Chuyển điểm G3 (0-20) thành 3 lớp."""
    if g3 < 10:
        return 0   # Fail
    elif g3 < 15:
        return 1   # Pass
    else:
        return 2   # Good


def load_and_preprocess(random_state: int = 42, verbose: bool = True):
    """
    Đọc và tiền xử lý toàn bộ dataset.

    Returns
    -------
    X_train, X_val, X_test : np.ndarray  (float32)
    y_train, y_val, y_test : np.ndarray  (int)
    feature_names          : list[str]
    """
    df = pd.read_csv(RAW_PATH)
    if verbose:
        print(f"[Preprocess] Đọc {len(df)} mẫu, {df.shape[1]} cột")

    # ── 1. Nhãn phân loại ────────────────────────────────────────────────────
    df["label"] = df["G3"].apply(label_grade)
    df.drop(columns=["G3"], inplace=True)

    # ── 2. Encode binary ─────────────────────────────────────────────────────
    for col in BINARY_COLS:
        df[col] = (df[col].str.strip().str.lower() == "yes").astype(int)

    # ── 3. Encode categorical ─────────────────────────────────────────────────
    le = LabelEncoder()
    for col in CAT_COLS:
        df[col] = le.fit_transform(df[col].astype(str))

    # ── 4. Feature matrix ────────────────────────────────────────────────────
    feature_cols = NUM_COLS + BINARY_COLS + CAT_COLS
    # Loại bỏ cột không tồn tại
    feature_cols = [c for c in feature_cols if c in df.columns]

    # Ép kiểu số, thay thế giá trị không hợp lệ bằng 0
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    X = df[feature_cols].values.astype(np.float32)
    y = df["label"].values.astype(np.int32)

    if verbose:
        print(f"[Preprocess] Feature shape: {X.shape}")
        counts = pd.Series(y).value_counts().sort_index()
        labels = ["Fail(<10)", "Pass(10-14)", "Good(>=15)"]
        for i, cnt in counts.items():
            print(f"  Class {i} [{labels[i]}]: {cnt} mẫu")

    # ── 5. Train / Val / Test split (70/15/15) ────────────────────────────────
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=random_state)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=0.15 / 0.85,
        stratify=y_tv, random_state=random_state)

    # ── 6. Chuẩn hoá theo train set ───────────────────────────────────────────
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val   = scaler.transform(X_val).astype(np.float32)
    X_test  = scaler.transform(X_test).astype(np.float32)

    # Lưu scaler để dùng lại khi predict
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

    if verbose:
        print(f"[Preprocess] Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")

    # ── 7. Lưu file ───────────────────────────────────────────────────────────
    np.save(os.path.join(PROC_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(PROC_DIR, "X_val.npy"),   X_val)
    np.save(os.path.join(PROC_DIR, "X_test.npy"),  X_test)
    np.save(os.path.join(PROC_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(PROC_DIR, "y_val.npy"),   y_val)
    np.save(os.path.join(PROC_DIR, "y_test.npy"),  y_test)
    np.save(os.path.join(PROC_DIR, "feature_names.npy"),
            np.array(feature_cols))

    if verbose:
        print("[Preprocess] ✓ Đã lưu vào data/processed/")

    return X_train, X_val, X_test, y_train, y_val, y_test, feature_cols


def load_processed():
    """Load dữ liệu đã xử lý từ data/processed/."""
    X_train = np.load(os.path.join(PROC_DIR, "X_train.npy"))
    X_val   = np.load(os.path.join(PROC_DIR, "X_val.npy"))
    X_test  = np.load(os.path.join(PROC_DIR, "X_test.npy"))
    y_train = np.load(os.path.join(PROC_DIR, "y_train.npy"))
    y_val   = np.load(os.path.join(PROC_DIR, "y_val.npy"))
    y_test  = np.load(os.path.join(PROC_DIR, "y_test.npy"))
    feature_names = list(np.load(
        os.path.join(PROC_DIR, "feature_names.npy"), allow_pickle=True))
    return X_train, X_val, X_test, y_train, y_val, y_test, feature_names


if __name__ == "__main__":
    load_and_preprocess(verbose=True)