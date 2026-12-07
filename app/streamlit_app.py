"""Streamlit application entry point for Chicken Feed Consumption Forecasting."""

import streamlit as st


def main() -> None:
    """Render the initial Streamlit application shell."""
    st.set_page_config(
        page_title="Dự báo Lượng Thức Ăn Trang Trại Gà",
        page_icon="🐔",
        layout="wide",
    )
    st.title("Hệ thống Dự báo Lượng Thức Ăn Tiêu Thụ Trong Trang Trại Gà")
    st.info(
        "Giao diện Streamlit đã được khởi tạo (Giai đoạn 1). "
        "Các tính năng nhập liệu, trực quan hóa dữ liệu và dự báo mô hình ML "
        "sẽ được tích hợp trong các giai đoạn tiếp theo."
    )


if __name__ == "__main__":
    main()
