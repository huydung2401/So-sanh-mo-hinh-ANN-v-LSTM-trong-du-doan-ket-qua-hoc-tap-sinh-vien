"""
predict.py
==========
Dự đoán kết quả học tập sinh viên — ANN vs LSTM
Chạy CLI : python src/predict.py --csv path/to/file.csv
Chạy App : streamlit run src/predict.py
"""

import os, sys, argparse, warnings
import numpy as np
import pandas as pd
import joblib

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
warnings.filterwarnings("ignore")

# ── Đường dẫn ─────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR   = os.path.join(BASE_DIR, "models")
PROC_DIR    = os.path.join(BASE_DIR, "data", "processed")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

CLASS_NAMES  = ["Fail (<10)", "Pass (10–14)", "Good (≥15)"]
CLASS_COLORS = ["#E05C5C", "#F0A500", "#4CAF50"]
EMOJI        = ["❌", "⚠️", "✅"]

# Cột nhị phân yes/no
BINARY_COLS = [
    "schoolsup","famsup","paid","activities",
    "nursery","higher","internet","romantic"
]
# Cột phân loại
CAT_COLS = [
    "school","sex","address","famsize",
    "Pstatus","Mjob","Fjob","reason","guardian"
]
# Cột số
NUM_COLS = [
    "age","Medu","Fedu","traveltime","studytime",
    "failures","famrel","freetime","goout",
    "Dalc","Walc","health","absences","G1","G2"
]

# ══════════════════════════════════════════════════════════════════════════════
# TIỀN XỬ LÝ
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_input(df_raw: pd.DataFrame) -> np.ndarray:
    """
    Chuyển DataFrame thô → vector đặc trưng đã chuẩn hoá.
    Dùng cùng scaler và feature_names đã lưu lúc train.
    """
    df = df_raw.copy()

    # 1. Binary: yes→1, no→0
    for col in BINARY_COLS:
        if col in df.columns:
            df[col] = (df[col].astype(str).str.strip().str.lower() == "yes").astype(int)

    # 2. Categorical → label encode nhất quán
    #    Dùng LabelEncoder fit từ giá trị duy nhất trong cột
    for col in CAT_COLS:
        if col in df.columns:
            df[col] = pd.factorize(df[col].astype(str))[0]

    # 3. Load feature_names từ training

    feat_npy = os.path.join(PROC_DIR, "feature_names.npy")

    if os.path.exists(feat_npy):
        feature_names = np.load(
            feat_npy,
            allow_pickle=True
        ).tolist()
    else:
        feature_names = NUM_COLS + BINARY_COLS + CAT_COLS

    # 4. Điền cột thiếu = 0
    for col in feature_names:
        if col not in df.columns:
            df[col] = 0

    X = df[feature_names].values.astype(np.float32)

    # 5. Chuẩn hoá với scaler đã fit
    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    if not os.path.exists(scaler_path):
        scaler_path = os.path.join(PROC_DIR, "scaler.pkl")

    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
        X = scaler.transform(X).astype(np.float32)

    return X


def make_sequence(X_flat: np.ndarray, seq_len: int = 5) -> np.ndarray:
    """Tạo sequence cho LSTM: (N, seq_len, features)"""
    # Kiểm tra shape model LSTM đang dùng
    # Nếu model expect (None, features) → truyền thẳng X_flat
    # Nếu model expect (None, seq_len, features) → stack
    lstm_path = os.path.join(MODEL_DIR, "lstm_model.keras")
    if os.path.exists(lstm_path):
        import tensorflow as tf
        m = tf.keras.models.load_model(lstm_path)
        expected = m.input_shape  # ví dụ (None, 32) hoặc (None, 5, 32)
        if len(expected) == 2:
            # Model expect (None, features) → truyền thẳng
            return X_flat
    return np.stack([X_flat] * seq_len, axis=1)

# ══════════════════════════════════════════════════════════════════════════════
# DỰ ĐOÁN
# ══════════════════════════════════════════════════════════════════════════════

def load_model(name: str):
    import tensorflow as tf  # lazy import
    path = os.path.join(MODEL_DIR, f"{name}_model.keras")
    if not os.path.exists(path):
        return None
    return tf.keras.models.load_model(path)


def predict_all(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Nhận DataFrame thô → trả về DataFrame kết quả đầy đủ.
    """
    X_flat = preprocess_input(df_raw)
    result = df_raw.copy()

    ann_model  = load_model("ann")
    lstm_model = load_model("lstm")

    # ── Tự detect shape LSTM cần ──────────────────────────────────────────
    if lstm_model is not None:
        lstm_input_shape = lstm_model.input_shape  # (None, 32) hoặc (None, 5, 32)
        if len(lstm_input_shape) == 3:
            # LSTM cần sequence: (N, seq_len, features)
            X_lstm = make_sequence(X_flat, seq_len=lstm_input_shape[1])
        else:
            # LSTM chỉ cần flat: (N, features)
            X_lstm = X_flat
    else:
        X_lstm = X_flat

    for model, name, X_input in [
        (ann_model,  "ann",  X_flat),
        (lstm_model, "lstm", X_lstm),
    ]:
        if model is None:
            result[f"{name}_label"] = "Model not found"
            continue

        probs = model.predict(X_input, verbose=0)
        preds = np.argmax(probs, axis=1)

        result[f"{name}_pred"]      = preds
        result[f"{name}_label"]     = [CLASS_NAMES[p] for p in preds]
        result[f"{name}_conf"]      = (probs.max(axis=1) * 100).round(1)
        result[f"{name}_prob_fail"] = (probs[:, 0] * 100).round(1)
        result[f"{name}_prob_pass"] = (probs[:, 1] * 100).round(1)
        result[f"{name}_prob_good"] = (probs[:, 2] * 100).round(1)

    if "ann_pred" in result.columns and "lstm_pred" in result.columns:
        result["agreement"] = result["ann_pred"] == result["lstm_pred"]
        result["agreement"] = result["agreement"].map({True: "Đồng ý", False: "Khác nhau"})

    return result


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def run_cli(csv_path: str = None):
    print("\n" + "═"*60)
    print("  STUDENT PERFORMANCE PREDICTOR  —  ANN vs LSTM")
    print("═"*60)

    if csv_path and os.path.exists(csv_path):
        df_raw = pd.read_csv(csv_path)
        print(f"  📂 Đọc {len(df_raw)} sinh viên từ: {csv_path}")
    else:
        print("  📋 Dùng dữ liệu mẫu 3 sinh viên …")
        df_raw = pd.DataFrame([
            {"student_id":"A01","school":"GP","sex":"F","age":16,"address":"U",
             "famsize":"GT3","Pstatus":"T","Medu":4,"Fedu":4,"Mjob":"teacher",
             "Fjob":"teacher","reason":"course","guardian":"mother","traveltime":1,
             "studytime":4,"failures":0,"schoolsup":"no","famsup":"yes","paid":"yes",
             "activities":"yes","nursery":"yes","higher":"yes","internet":"yes",
             "romantic":"no","famrel":5,"freetime":3,"goout":2,"Dalc":1,"Walc":1,
             "health":5,"absences":0,"G1":16,"G2":17},
            {"student_id":"B02","school":"GP","sex":"M","age":17,"address":"U",
             "famsize":"GT3","Pstatus":"T","Medu":2,"Fedu":2,"Mjob":"services",
             "Fjob":"other","reason":"home","guardian":"father","traveltime":2,
             "studytime":2,"failures":1,"schoolsup":"no","famsup":"yes","paid":"no",
             "activities":"no","nursery":"yes","higher":"yes","internet":"yes",
             "romantic":"no","famrel":3,"freetime":4,"goout":3,"Dalc":2,"Walc":3,
             "health":3,"absences":6,"G1":11,"G2":10},
            {"student_id":"C03","school":"GP","sex":"M","age":18,"address":"R",
             "famsize":"LE3","Pstatus":"A","Medu":1,"Fedu":1,"Mjob":"other",
             "Fjob":"other","reason":"other","guardian":"other","traveltime":3,
             "studytime":1,"failures":3,"schoolsup":"no","famsup":"no","paid":"no",
             "activities":"no","nursery":"no","higher":"no","internet":"no",
             "romantic":"yes","famrel":2,"freetime":5,"goout":5,"Dalc":4,"Walc":5,
             "health":2,"absences":20,"G1":5,"G2":4},
        ])

    result = predict_all(df_raw)

    print("\n" + "─"*60)
    for i, row in result.iterrows():
        sid = row.get("student_id", f"SV{i+1}")
        print(f"\n  Sinh viên: {sid}")
        if "ann_label" in row:
            e = EMOJI[int(row['ann_pred'])] if 'ann_pred' in row else ""
            print(f"    ANN  → {e} {row['ann_label']}  (tin cậy: {row['ann_conf']}%)")
            print(f"           Fail={row['ann_prob_fail']}%  Pass={row['ann_prob_pass']}%  Good={row['ann_prob_good']}%")
        if "lstm_label" in row:
            e = EMOJI[int(row['lstm_pred'])] if 'lstm_pred' in row else ""
            print(f"    LSTM → {e} {row['lstm_label']}  (tin cậy: {row['lstm_conf']}%)")
            print(f"           Fail={row['lstm_prob_fail']}%  Pass={row['lstm_prob_pass']}%  Good={row['lstm_prob_good']}%")
        if "agreement" in row:
            print(f"    Đồng thuận: {row['agreement']}")

    out = os.path.join(RESULTS_DIR, "predictions_new.csv")
    result.to_csv(out, index=False)
    print(f"\n  💾 Đã lưu: {out}")
    print("═"*60)


# ══════════════════════════════════════════════════════════════════════════════
# STREAMLIT APP
# ══════════════════════════════════════════════════════════════════════════════

def run_streamlit():
    import streamlit as st
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import io

    # ── Cấu hình ─────────────────────────────────────────────────────────────
    st.set_page_config(
        page_title="Dự đoán Học tập Sinh viên",
        page_icon="🎓", layout="wide"
    )

    BG    = "#0D1117"
    TEXT  = "#E6EDF3"
    GRID  = "#21262D"
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT,
        "xtick.color": TEXT, "ytick.color": TEXT,
        "text.color": TEXT, "grid.color": GRID,
        "legend.facecolor": "#161B22", "legend.edgecolor": GRID,
    })

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## 🎓 Student Predictor")
        st.markdown("**So sánh ANN vs LSTM**")
        st.divider()
        page = st.radio("Chọn chức năng", [
            "📤 Dự đoán hàng loạt (CSV)",
            "👤 Dự đoán 1 sinh viên",
            "📊 So sánh ANN vs LSTM",
        ])
        st.divider()
        st.caption("Cần có model đã train")
        st.caption("Chạy: `python src/train.py`")

        # Kiểm tra model
        ann_ok  = os.path.exists(os.path.join(MODEL_DIR, "ann_model.keras"))
        lstm_ok = os.path.exists(os.path.join(MODEL_DIR, "lstm_model.keras"))
        st.markdown(f"**ANN model:** {'Đã tải' if ann_ok else 'Chưa có'}")
        st.markdown(f"**LSTM model:** {'Đã tải' if lstm_ok else 'Chưa có'}")

    # ══════════════════════════════════════════════════════════════════════════
    # TRANG 1 — DỰ ĐOÁN CSV
    # ══════════════════════════════════════════════════════════════════════════
    if page == "📤 Dự đoán hàng loạt (CSV)":
        st.title("📤 Dự đoán kết quả học tập — Upload CSV")
        st.markdown("""
        Upload file CSV chứa thông tin sinh viên (không cần cột **G3**).
        Hệ thống sẽ dùng **cả ANN và LSTM** để dự đoán và so sánh.
        """)

        # Template download
        template_cols = NUM_COLS + BINARY_COLS + CAT_COLS
        template_df = pd.DataFrame(columns=template_cols)
        # 1 dòng mẫu
        sample_row = {
            "age":15,"Medu":3,"Fedu":2,"traveltime":1,"studytime":3,
            "failures":0,"famrel":4,"freetime":3,"goout":2,"Dalc":1,
            "Walc":2,"health":4,"absences":2,"G1":13,"G2":14,
            "schoolsup":"no","famsup":"yes","paid":"no","activities":"yes",
            "nursery":"yes","higher":"yes","internet":"yes","romantic":"no",
            "school":"GP","sex":"F","address":"U","famsize":"GT3",
            "Pstatus":"T","Mjob":"teacher","Fjob":"other",
            "reason":"course","guardian":"mother",
        }
        template_df = pd.DataFrame([sample_row])
        buf = io.BytesIO()
        template_df.to_csv(buf, index=False)
        st.download_button(
            "⬇️ Tải file CSV mẫu",
            data=buf.getvalue(),
            file_name="student_template.csv",
            mime="text/csv",
            help="Tải về rồi điền dữ liệu sinh viên vào"
        )

        st.divider()
        uploaded = st.file_uploader(
            "📂 Chọn file CSV sinh viên", type=["csv"],
            help="File cần có các cột: G1, G2, studytime, failures, absences,..."
        )

        if uploaded:
            df_raw = pd.read_csv(uploaded)
            st.success(f"Đọc được **{len(df_raw)} sinh viên** — {df_raw.shape[1]} cột")

            with st.expander("👁 Xem dữ liệu đầu vào"):
                st.dataframe(df_raw.head(10), use_container_width=True)

            if st.button("Bắt đầu dự đoán", type="primary", use_container_width=True):
                with st.spinner("Đang dự đoán..."):
                    result = predict_all(df_raw)

                st.success("Dự đoán hoàn tất!")
                st.divider()

                # ── Tóm tắt kết quả ──────────────────────────────────────────
                st.subheader("Kết quả dự đoán")

                # Hiển thị cột quan trọng
                display_cols = []
                for c in ["student_id","G1","G2"]:
                    if c in result.columns:
                        display_cols.append(c)
                display_cols += [
                    "ann_label","ann_conf",
                    "lstm_label","lstm_conf",
                    "agreement"
                ]
                display_cols = [c for c in display_cols if c in result.columns]

                # Màu dòng theo kết quả ANN
                def color_label(val):
                    if "Fail"  in str(val): return "background-color:#3d1a1a; color:#ff6b6b"
                    if "Pass"  in str(val): return "background-color:#2d2a1a; color:#ffd166"
                    if "Good"  in str(val): return "background-color:#1a2d1a; color:#6bcb77"
                    if "Đồng ý" in str(val): return "color:#6bcb77"
                    if "Khác"  in str(val): return "color:#ff6b6b"
                    return ""

                styled = result[display_cols].style.applymap(
                    color_label,
                    subset=[c for c in ["ann_label","lstm_label","agreement"]
                            if c in display_cols]
                )
                st.dataframe(styled, use_container_width=True, height=400)

                # ── Thống kê ─────────────────────────────────────────────────
                st.divider()
                st.subheader("Thống kê tổng hợp")

                col1, col2, col3 = st.columns(3)
                if "ann_label" in result.columns:
                    ann_dist = result["ann_label"].value_counts()
                    with col1:
                        st.markdown("**ANN — Phân phối dự đoán**")
                        for cls, cnt in ann_dist.items():
                            pct = cnt/len(result)*100
                            icon = "" if "Fail" in cls else ("" if "Pass" in cls else "")
                            st.metric(f"{icon} {cls}", f"{cnt} SV", f"{pct:.1f}%")

                if "lstm_label" in result.columns:
                    lstm_dist = result["lstm_label"].value_counts()
                    with col2:
                        st.markdown("**LSTM — Phân phối dự đoán**")
                        for cls, cnt in lstm_dist.items():
                            pct = cnt/len(result)*100
                            icon = "" if "Fail" in cls else ("" if "Pass" in cls else "")
                            st.metric(f"{icon} {cls}", f"{cnt} SV", f"{pct:.1f}%")

                if "agreement" in result.columns:
                    agree_cnt  = (result["agreement"] == "Đồng ý").sum()
                    agree_pct  = agree_cnt / len(result) * 100
                    with col3:
                        st.markdown("**Mức độ đồng thuận**")
                        st.metric("ANN = LSTM", f"{agree_cnt} SV", f"{agree_pct:.1f}%")
                        st.metric("ANN ≠ LSTM", f"{len(result)-agree_cnt} SV",
                                  f"{100-agree_pct:.1f}%")

                # ── Biểu đồ phân phối ────────────────────────────────────────
                st.divider()
                st.subheader("Biểu đồ so sánh dự đoán ANN vs LSTM")

                fig, axes = plt.subplots(1, 2, figsize=(12, 4))
                fig.patch.set_facecolor(BG)

                for ax, col_name, title, color in [
                    (axes[0], "ann_label",  "Phân phối ANN",  "#4F86C6"),
                    (axes[1], "lstm_label", "Phân phối LSTM", "#E05C5C"),
                ]:
                    if col_name in result.columns:
                        dist = result[col_name].value_counts()
                        bars = ax.bar(dist.index, dist.values,
                                      color=color, alpha=0.85,
                                      edgecolor="white", linewidth=0.5)
                        for bar, val in zip(bars, dist.values):
                            ax.text(bar.get_x()+bar.get_width()/2,
                                    bar.get_height()+0.3,
                                    f"{val}\n({val/len(result)*100:.1f}%)",
                                    ha="center", va="bottom", fontsize=9)
                        ax.set_title(title, fontweight="bold")
                        ax.set_ylabel("Số sinh viên")
                        ax.grid(True, axis="y", alpha=0.3)

                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

                # ── Download kết quả ─────────────────────────────────────────
                st.divider()
                csv_buf = io.BytesIO()
                result.to_csv(csv_buf, index=False)
                st.download_button(
                    "⬇️ Tải kết quả dự đoán (.csv)",
                    data=csv_buf.getvalue(),
                    file_name="prediction_results.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

    # ══════════════════════════════════════════════════════════════════════════
    # TRANG 2 — DỰ ĐOÁN 1 SINH VIÊN
    # ══════════════════════════════════════════════════════════════════════════
    elif page == "👤 Dự đoán 1 sinh viên":
        st.title("👤 Dự đoán kết quả — 1 sinh viên")
        st.markdown("Nhập thông tin sinh viên → Hệ thống so sánh dự đoán của **ANN** và **LSTM**")
        st.divider()

        with st.form("student_form"):
            st.subheader("Thông tin học tập (quan trọng nhất)")
            c1, c2, c3 = st.columns(3)
            with c1:
                G1 = st.slider("Điểm kỳ 1 (G1)", 0, 20, 11,
                               help="Điểm học kỳ 1, thang 0–20")
                G2 = st.slider("Điểm kỳ 2 (G2)", 0, 20, 11,
                               help="Điểm học kỳ 2, thang 0–20")
            with c2:
                studytime = st.selectbox("Thời gian học/tuần",
                    [1,2,3,4],
                    format_func=lambda x: {1:"<2h",2:"2–5h",3:"5–10h",4:">10h"}[x],
                    index=1)
                failures  = st.selectbox("Số lần trượt môn trước", [0,1,2,3], index=0)
            with c3:
                absences  = st.slider("Số buổi vắng mặt", 0, 75, 4)
                higher    = st.selectbox("Muốn học lên cao hơn?", ["yes","no"])

            st.subheader("Thông tin cá nhân & gia đình")
            c4, c5, c6 = st.columns(3)
            with c4:
                age     = st.slider("Tuổi", 15, 22, 16)
                sex     = st.selectbox("Giới tính", ["F","M"])
                Medu    = st.selectbox("Trình độ mẹ", [0,1,2,3,4],
                    format_func=lambda x: {0:"Không có",1:"Tiểu học",2:"THCS",3:"THPT",4:"ĐH"}[x],
                    index=3)
            with c5:
                address   = st.selectbox("Nơi ở", ["U","R"],
                    format_func=lambda x: {"U":"Thành thị","R":"Nông thôn"}[x])
                school    = st.selectbox("Trường", ["GP","MS"])
                Fedu      = st.selectbox("Trình độ cha", [0,1,2,3,4],
                    format_func=lambda x: {0:"Không có",1:"Tiểu học",2:"THCS",3:"THPT",4:"ĐH"}[x],
                    index=2)
            with c6:
                famsize   = st.selectbox("Quy mô gia đình", ["GT3","LE3"],
                    format_func=lambda x: {"GT3":">3 người","LE3":"≤3 người"}[x])
                Pstatus   = st.selectbox("Tình trạng cha mẹ", ["T","A"],
                    format_func=lambda x: {"T":"Sống cùng","A":"Ly thân"}[x])
                internet  = st.selectbox("Có internet ở nhà?", ["yes","no"])

            st.subheader("Thông tin bổ sung")
            c7, c8, c9 = st.columns(3)
            with c7:
                Mjob      = st.selectbox("Nghề mẹ",
                    ["teacher","health","services","at_home","other"])
                Fjob      = st.selectbox("Nghề cha",
                    ["teacher","health","services","at_home","other"], index=4)
                traveltime= st.selectbox("Thời gian đi học", [1,2,3,4],
                    format_func=lambda x: {1:"<15p",2:"15–30p",3:"30–60p",4:">60p"}[x])
            with c8:
                Dalc      = st.slider("Rượu ngày thường (1–5)", 1, 5, 1)
                Walc      = st.slider("Rượu cuối tuần (1–5)",   1, 5, 1)
                health    = st.slider("Sức khoẻ (1–5)", 1, 5, 4)
            with c9:
                famrel    = st.slider("Quan hệ gia đình (1–5)", 1, 5, 4)
                freetime  = st.slider("Thời gian rảnh (1–5)",   1, 5, 3)
                goout     = st.slider("Đi chơi (1–5)",          1, 5, 2)

            # Remaining fields (hidden defaults)
            reason    = "course"
            guardian  = "mother"
            schoolsup = "no"
            famsup    = "yes"
            paid      = "no"
            activities= "yes"
            nursery   = "yes"
            romantic  = "no"

            submitted = st.form_submit_button(
                "Dự đoán ngay", type="primary", use_container_width=True)

        if submitted:
            student_data = pd.DataFrame([{
                "school":school,"sex":sex,"age":age,"address":address,
                "famsize":famsize,"Pstatus":Pstatus,"Medu":Medu,"Fedu":Fedu,
                "Mjob":Mjob,"Fjob":Fjob,"reason":reason,"guardian":guardian,
                "traveltime":traveltime,"studytime":studytime,"failures":failures,
                "schoolsup":schoolsup,"famsup":famsup,"paid":paid,
                "activities":activities,"nursery":nursery,"higher":higher,
                "internet":internet,"romantic":romantic,"famrel":famrel,
                "freetime":freetime,"goout":goout,"Dalc":Dalc,"Walc":Walc,
                "health":health,"absences":absences,"G1":G1,"G2":G2,
            }])

            with st.spinner("Đang tính toán..."):
                result = predict_all(student_data)

            st.divider()
            st.subheader("Kết quả dự đoán")

            col_ann, col_lstm = st.columns(2)

            for col, model_name, color in [
                (col_ann,  "ann",  "#4F86C6"),
                (col_lstm, "lstm", "#E05C5C"),
            ]:
                with col:
                    label_col = f"{model_name}_label"
                    conf_col  = f"{model_name}_conf"
                    if label_col not in result.columns:
                        st.warning(f"{model_name.upper()} model chưa có")
                        continue

                    label = result[label_col].iloc[0]
                    conf  = result[conf_col].iloc[0]
                    pred  = result[f"{model_name}_pred"].iloc[0]
                    emoji = EMOJI[int(pred)]

                    # Card kết quả
                    bg_color = {"0":"#3d1a1a","1":"#2d2a0a","2":"#1a2d1a"}.get(str(pred),"#1a1a2d")
                    st.markdown(f"""
                    <div style="background:{bg_color};border-radius:12px;padding:20px;text-align:center;border:1px solid {color}">
                        <h2 style="color:{color};margin:0">{model_name.upper()}</h2>
                        <h1 style="font-size:3em;margin:10px 0">{emoji}</h1>
                        <h3 style="color:white;margin:0">{label}</h3>
                        <p style="color:#aaa;margin:5px 0">Độ tin cậy: <b style="color:{color}">{conf}%</b></p>
                    </div>
                    """, unsafe_allow_html=True)

                    # Xác suất từng lớp
                    st.markdown("**Xác suất từng lớp:**")
                    for cls_name, prob_col, c in [
                        ("Fail", f"{model_name}_prob_fail", "#E05C5C"),
                        ("Pass", f"{model_name}_prob_pass", "#F0A500"),
                        ("Good", f"{model_name}_prob_good", "#4CAF50"),
                    ]:
                        pct = result[prob_col].iloc[0]
                        st.markdown(f"{cls_name}: **{pct}%**")
                        st.progress(int(pct))

            # Đồng thuận
            if "agreement" in result.columns:
                ag = result["agreement"].iloc[0]
                if "Đồng ý" in ag:
                    st.success(f"ANN và LSTM **đồng thuận**: {result['ann_label'].iloc[0]}")
                else:
                    st.warning(f"ANN và LSTM **khác nhau** — ANN: {result['ann_label'].iloc[0]} | LSTM: {result['lstm_label'].iloc[0]}")

            # Radar chart xác suất
            st.divider()
            st.subheader("So sánh xác suất ANN vs LSTM")
            fig, ax = plt.subplots(figsize=(8, 4))
            fig.patch.set_facecolor(BG)

            labels_bar = ["Fail (<10)", "Pass (10–14)", "Good (≥15)"]
            x = np.arange(3)
            w = 0.35

            ann_probs  = [result["ann_prob_fail"].iloc[0],
                          result["ann_prob_pass"].iloc[0],
                          result["ann_prob_good"].iloc[0]]
            lstm_probs = [result["lstm_prob_fail"].iloc[0],
                          result["lstm_prob_pass"].iloc[0],
                          result["lstm_prob_good"].iloc[0]]

            b1 = ax.bar(x-w/2, ann_probs,  w, label="ANN",  color="#4F86C6", alpha=0.85)
            b2 = ax.bar(x+w/2, lstm_probs, w, label="LSTM", color="#E05C5C", alpha=0.85)

            for bars in [b1, b2]:
                for bar in bars:
                    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                            f"{bar.get_height():.1f}%",
                            ha="center", va="bottom", fontsize=9)

            ax.set_xticks(x); ax.set_xticklabels(labels_bar)
            ax.set_ylabel("Xác suất (%)"); ax.set_ylim(0, 115)
            ax.set_title("So sánh xác suất dự đoán ANN vs LSTM", fontweight="bold")
            ax.legend(); ax.grid(True, axis="y", alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

    # ══════════════════════════════════════════════════════════════════════════
    # TRANG 3 — SO SÁNH TRÊN FILE CSV
    # ══════════════════════════════════════════════════════════════════════════
    elif page == "📊 So sánh ANN vs LSTM":
        st.title("So sánh chi tiết ANN vs LSTM")
        st.markdown("""
        Upload CSV có cột **G3** (nhãn thật) để đánh giá chính xác cả 2 mô hình.
        Nếu không có G3, hệ thống vẫn so sánh dự đoán giữa 2 mô hình.
        """)

        uploaded2 = st.file_uploader("📂 Upload CSV (có hoặc không có G3)", type=["csv"])

        if uploaded2:
            df_raw = pd.read_csv(uploaded2)
            st.success(f"{len(df_raw)} sinh viên — {df_raw.shape[1]} cột")

            with st.spinner("Đang phân tích..."):
                result = predict_all(df_raw)

            has_g3 = "G3" in df_raw.columns

            # ── Mức độ đồng thuận ──────────────────────────────────────────
            st.divider()
            st.subheader("Mức độ đồng thuận ANN vs LSTM")

            if "agreement" in result.columns:
                agree    = (result["agreement"] == "Đồng ý").sum()
                disagree = len(result) - agree

                col1, col2, col3 = st.columns(3)
                col1.metric("Tổng sinh viên", len(result))
                col2.metric("Đồng thuận", agree,   f"{agree/len(result)*100:.1f}%")
                col3.metric("Khác nhau",  disagree, f"{disagree/len(result)*100:.1f}%")

                # Pie chart
                fig, ax = plt.subplots(figsize=(2.5, 2.5))
                fig.patch.set_facecolor(BG)
                ax.pie(
                    [agree, disagree],
                    labels=["Đồng thuận","Khác nhau"],
                    colors=["#4CAF50","#E05C5C"],
                    autopct="%1.1f%%",
                    startangle=90,
                    radius=0.55,
                    textprops={"color": TEXT, "fontsize": 8}
                )

                ax.set_title(
                    "Tỉ lệ đồng thuận ANN vs LSTM",
                    fontsize=10,
                    fontweight="bold"
                )
                st.pyplot(fig); plt.close()

            # ── Nếu có G3 → đánh giá accuracy ────────────────────────────
            if has_g3:
                st.divider()
                st.subheader("Độ chính xác so với nhãn thật (G3)")

                def g3_to_label(g3):
                    if g3 <= 9:   return "Fail (<10)"
                    elif g3 <= 14: return "Pass (10–14)"
                    else:          return "Good (≥15)"

                result["true_label"] = df_raw["G3"].apply(g3_to_label)

                col1, col2 = st.columns(2)
                for col, model in [(col1,"ann"),(col2,"lstm")]:
                    with col:
                        if f"{model}_label" in result.columns:
                            acc = (result[f"{model}_label"] == result["true_label"]).mean()
                            st.metric(f"{model.upper()} Accuracy", f"{acc:.1%}")

                # Bảng so sánh sai/đúng
                st.markdown("**Chi tiết các sinh viên ANN và LSTM dự đoán khác nhau:**")
                diff = result[result["agreement"] == "Khác nhau"] if "agreement" in result.columns else result
                if len(diff) > 0:
                    show_cols = ["true_label","ann_label","lstm_label","ann_conf","lstm_conf"]
                    show_cols = [c for c in show_cols if c in diff.columns]
                    st.dataframe(diff[show_cols].head(50), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Nếu chạy qua streamlit → run_streamlit()
    # Nếu chạy trực tiếp python → run_cli()
    try:
        import streamlit as st
        # Kiểm tra có đang chạy trong streamlit không
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        if get_script_run_ctx() is not None:
            run_streamlit()
        else:
            raise RuntimeError("not streamlit")
    except (ImportError, RuntimeError, Exception):
        parser = argparse.ArgumentParser()
        parser.add_argument("--csv",   type=str, default=None)
        parser.add_argument("--model", type=str, default="both",
                            choices=["ann","lstm","both"])
        args = parser.parse_args()
        run_cli(csv_path=args.csv)
