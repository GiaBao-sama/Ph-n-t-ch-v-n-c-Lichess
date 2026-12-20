import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(
    page_title="Lichess Chess Analysis (Streamlit)",
    layout="wide",
)


@st.cache_data
def load_data(path: str = "games.csv") -> pd.DataFrame:
    df_raw = pd.read_csv(path)
    raw_rows, raw_cols = df_raw.shape
    dup_count = int(df_raw.duplicated().sum())
    null_before = df_raw.isnull().sum()

    df = df_raw.copy()
    if "created_at" in df.columns:
        df["created_at"] = pd.to_datetime(df["created_at"], unit="ms", errors="coerce")
    if "last_move_at" in df.columns:
        df["last_move_at"] = pd.to_datetime(df["last_move_at"], unit="ms", errors="coerce")

    df = df.drop_duplicates().reset_index(drop=True)
    df["rating_gap"] = (df["white_rating"] - df["black_rating"]).abs()
    df["rating_diff"] = df["white_rating"] - df["black_rating"]

    meta = {
        "raw_rows": raw_rows,
        "raw_cols": raw_cols,
        "dup_count": dup_count,
        "null_before": null_before,
        "clean_rows": len(df),
        "clean_cols": df.shape[1],
    }
    return df, meta


COLUMN_DESCRIPTIONS = {
    "id": "Mã định danh ván cờ trên Lichess.",
    "rated": "Trạng thái ván đấu có tính điểm xếp hạng hay không (bool).",
    "created_at": "Thời điểm tạo ván cờ (chuyển từ epoch ms sang datetime).",
    "last_move_at": "Thời điểm nước đi cuối cùng (chuyển từ epoch ms sang datetime).",
    "turns": "Tổng số lượt đi của ván cờ (int64).",
    "victory_status": "Hình thức kết thúc ván đấu (mate, resign, outoftime, draw...).",
    "winner": "Bên thắng cuộc (white, black, draw).",
    "increment_code": "Thiết lập thời gian và bước cộng thêm mỗi nước.",
    "white_id": "Tên/ID người chơi quân Trắng.",
    "white_rating": "Điểm Elo/Rating của quân Trắng.",
    "black_id": "Tên/ID người chơi quân Đen.",
    "black_rating": "Điểm Elo/Rating của quân Đen.",
    "moves": "Chuỗi ký hiệu các nước đi trong ván.",
    "opening_eco": "Mã khai cuộc theo chuẩn ECO.",
    "opening_name": "Tên khai cuộc.",
    "opening_ply": "Số nửa nước (ply) thuộc giai đoạn khai cuộc.",
    "rating_gap": "Cột dẫn xuất trong notebook: |white_rating - black_rating|.",
    "rating_diff": "Cột dẫn xuất trong notebook: white_rating - black_rating.",
}


def page_overview(df: pd.DataFrame, meta: dict) -> None:
    st.title("Tổng quan dữ liệu")
    st.caption("Bám sát phần Đặt vấn đề & Tổng quan dữ liệu trong notebook.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Số dòng sau làm sạch", f"{meta['clean_rows']:,}")
    c2.metric("Số cột (gồm 2 cột dẫn xuất)", f"{meta['clean_cols']}")
    c3.metric("Bản ghi trùng lặp đã loại", f"{meta['dup_count']:,}")
    c4.metric("Tổng giá trị thiếu (trước xử lý)", f"{int(meta['null_before'].sum()):,}")

    st.info(
        "Ghi chú đối chiếu notebook: Phần Đặt vấn đề nêu 20.058 ván ban đầu và "
        "19.629 ván sau tiền xử lý; file dữ liệu hiện tại nạp ra "
        f"{meta['clean_rows']:,} dòng."
    )

    st.subheader("Ý nghĩa các cột dữ liệu")
    col_df = pd.DataFrame(
        [
            {
                "Cột": col,
                "Kiểu hiện tại": str(df[col].dtype) if col in df.columns else "N/A",
                "Thiếu (null)": int(meta["null_before"].get(col, 0)),
                "Ý nghĩa": desc,
            }
            for col, desc in COLUMN_DESCRIPTIONS.items()
            if col in df.columns
        ]
    )
    st.dataframe(col_df, use_container_width=True, hide_index=True)

    st.subheader("Thống kê mô tả (df.describe())")
    st.dataframe(df.describe(include="all").T, use_container_width=True)


def page_analysis(df: pd.DataFrame) -> None:
    st.title("Phân tích & Trực quan hóa")

    with st.expander("Bộ lọc dữ liệu", expanded=True):
        f1, f2, f3 = st.columns(3)
        winners = sorted(df["winner"].dropna().unique().tolist())
        selected_winners = f1.multiselect("Kết quả (winner)", winners, default=winners)

        rated_vals = sorted(df["rated"].dropna().unique().tolist())
        selected_rated = f2.multiselect("Rated", rated_vals, default=rated_vals)

        min_t, max_t = int(df["turns"].min()), int(df["turns"].max())
        turn_range = f3.slider("Khoảng số lượt đi (turns)", min_t, max_t, (min_t, max_t))

    filtered = df[
        df["winner"].isin(selected_winners)
        & df["rated"].isin(selected_rated)
        & df["turns"].between(turn_range[0], turn_range[1])
    ].copy()

    st.write(f"Số ván sau lọc: **{len(filtered):,}** / {len(df):,}")
    if filtered.empty:
        st.warning("Không có dữ liệu khớp bộ lọc.")
        return

    # 1. Kết quả ván cờ
    st.subheader("Kết quả các ván cờ")
    winner_counts = filtered["winner"].value_counts()
    col_l, col_r = st.columns(2)
    with col_l:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(
            winner_counts.index,
            winner_counts.values,
            color=["#1f77b4", "#ff7f0e", "#2ca02c"][: len(winner_counts)],
        )
        ax.set_xlabel("Người chiến thắng")
        ax.set_ylabel("Số trận")
        ax.set_title("Thống kê kết quả trận đấu")
        st.pyplot(fig)
        plt.close(fig)
    with col_r:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.pie(
            winner_counts.values,
            labels=winner_counts.index,
            autopct="%1.1f%%",
            colors=["#1f77b4", "#ff7f0e", "#2ca02c"][: len(winner_counts)],
        )
        ax.set_title("Tỉ lệ kết quả trận đấu")
        st.pyplot(fig)
        plt.close(fig)

    # 2. Số lượt đi
    st.subheader("Phân phối số lượt đi (turns)")
    t_cols = st.columns(5)
    t_cols[0].metric("Trung bình", f"{filtered['turns'].mean():.2f}")
    t_cols[1].metric("Trung vị", f"{filtered['turns'].median():.1f}")
    t_cols[2].metric("Nhỏ nhất", f"{filtered['turns'].min()}")
    t_cols[3].metric("Lớn nhất", f"{filtered['turns'].max()}")
    t_cols[4].metric("Độ lệch chuẩn", f"{filtered['turns'].std():.2f}")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(filtered["turns"], bins=30, color="#1f77b4", edgecolor="black")
    ax.set_xlabel("Số lượt đi")
    ax.set_ylabel("Số trận")
    ax.set_title("Phân phối số lượt đi trong các ván cờ")
    ax.grid(axis="y", alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)

    # 3. Rating & chênh lệch rating
    st.subheader("Trình độ người chơi & Chênh lệch Rating")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(
        filtered["white_rating"],
        bins=30,
        alpha=0.5,
        label="White Rating",
        color="#1f77b4",
        edgecolor="black",
    )
    ax.hist(
        filtered["black_rating"],
        bins=30,
        alpha=0.5,
        label="Black Rating",
        color="#ff7f0e",
        edgecolor="black",
    )
    ax.set_xlabel("Rating")
    ax.set_ylabel("Số trận")
    ax.set_title("Phân phối rating trong các ván cờ")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.hist(filtered["rating_gap"], bins=30, edgecolor="black")
    ax.set_xlabel("Chênh lệch rating")
    ax.set_ylabel("Số trận")
    ax.set_title("Phân phối chênh lệch rating giữa hai người chơi")
    st.pyplot(fig)
    plt.close(fig)


def page_correlation(df: pd.DataFrame) -> None:
    st.title("Phân tích tương quan giữa các biến")
    st.caption(
        "Mở rộng trực tiếp từ df (notebook gốc chưa có cell tính ma trận tương quan)."
    )

    num_cols = [
        c
        for c in [
            "turns",
            "white_rating",
            "black_rating",
            "opening_ply",
            "rating_gap",
            "rating_diff",
        ]
        if c in df.columns
    ]
    selected = st.multiselect("Chọn biến số", num_cols, default=num_cols)
    if len(selected) < 2:
        st.warning("Hãy chọn ít nhất 2 biến số.")
        return

    method = st.radio("Phương pháp", ["pearson", "spearman"], horizontal=True)
    corr = df[selected].corr(method=method)

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(selected)))
    ax.set_yticks(range(len(selected)))
    ax.set_xticklabels(selected, rotation=30, ha="right")
    ax.set_yticklabels(selected)
    for i in range(len(selected)):
        for j in range(len(selected)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax)
    ax.set_title(f"Ma trận tương quan ({method})")
    st.pyplot(fig)
    plt.close(fig)


def page_regression(df: pd.DataFrame) -> None:
    st.title("Mô hình hồi quy tuyến tính (dự đoán turns)")
    st.caption(
        "Dùng LinearRegression đã import trong notebook để huấn luyện trực tiếp trên df."
    )

    features = [c for c in ["white_rating", "black_rating", "opening_ply", "rating_gap"] if c in df.columns]
    selected_x = st.multiselect("Biến độc lập (X)", features, default=["white_rating", "black_rating"])
    if not selected_x:
        st.warning("Hãy chọn ít nhất 1 biến độc lập.")
        return

    test_size = st.slider("Tỉ lệ tập kiểm thử", 0.1, 0.4, 0.2, 0.05)
    model_df = df[selected_x + ["turns"]].dropna()

    X_train, X_test, y_train, y_test = train_test_split(
        model_df[selected_x], model_df["turns"], test_size=test_size, random_state=42
    )
    model = LinearRegression().fit(X_train, y_train)
    preds = model.predict(X_test)

    m1, m2, m3 = st.columns(3)
    m1.metric("R²", f"{r2_score(y_test, preds):.4f}")
    m2.metric("MAE", f"{mean_absolute_error(y_test, preds):.2f}")
    m3.metric("RMSE", f"{np.sqrt(mean_squared_error(y_test, preds)):.2f}")

    coef_df = pd.DataFrame({"Feature": selected_x, "Coef": model.coef_})
    st.write(f"Intercept: **{model.intercept_:.4f}**")
    st.dataframe(coef_df, use_container_width=True, hide_index=True)


def page_questions(df: pd.DataFrame) -> None:
    st.title("Câu hỏi thống kê")

    wc = df["winner"].value_counts()
    total = len(df)
    st.markdown(
        f"1. **Phân bố kết quả:** White thắng {wc.get('white', 0):,} "
        f"({wc.get('white', 0)/total*100:.1f}%), Black thắng {wc.get('black', 0):,} "
        f"({wc.get('black', 0)/total*100:.1f}%), Hòa {wc.get('draw', 0):,} "
        f"({wc.get('draw', 0)/total*100:.1f}%)."
    )
    st.markdown(
        f"2. **Số lượt đi:** Trung bình **{df['turns'].mean():.2f}**, trung vị "
        f"**{df['turns'].median():.1f}**, khoảng [{df['turns'].min()}, {df['turns'].max()}]."
    )
    st.markdown(
        f"3. **Rating Trắng vs Đen:** Mean {df['white_rating'].mean():.2f} vs "
        f"{df['black_rating'].mean():.2f}; Median {df['white_rating'].median():.1f} vs "
        f"{df['black_rating'].median():.1f}."
    )
    st.markdown(
        f"4. **Chênh lệch Rating (`|white - black|`):** Mean **{df['rating_gap'].mean():.2f}**, "
        f"Median **{df['rating_gap'].median():.1f}**, Max **{df['rating_gap'].max()}**."
    )
    st.markdown(
        f"5. **Hiệu Rating (`white - black`):** Mean **{df['rating_diff'].mean():.2f}**, "
        f"Median **{df['rating_diff'].median():.1f}**, khoảng "
        f"[{df['rating_diff'].min()}, {df['rating_diff'].max()}]."
    )


def main() -> None:
    st.sidebar.title("Điều hướng")
    page = st.sidebar.radio(
        "Chọn trang",
        [
            "Tổng quan",
            "Phân tích",
            "Phân tích tương quan",
            "Mô hình hồi quy",
            "Câu hỏi thống kê",
        ],
    )

    try:
        df, meta = load_data("games.csv")
    except FileNotFoundError:
        st.error("Không tìm thấy file `games.csv` cùng thư mục với `app.py`.")
        return

    if page == "Tổng quan":
        page_overview(df, meta)
    elif page == "Phân tích":
        page_analysis(df)
    elif page == "Phân tích tương quan":
        page_correlation(df)
    elif page == "Mô hình hồi quy":
        page_regression(df)
    else:
        page_questions(df)


if __name__ == "__main__":
    main()
