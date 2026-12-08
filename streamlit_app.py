
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
from PIL import Image

from config.disease_labels import DISEASE_LABELS
from src.predictor import PlantDiseasePredictor


st.set_page_config(
    page_title="农业叶片病害识别系统",
    page_icon="🌱",
    layout="wide"
)


@st.cache_resource
def load_predictor():
    return PlantDiseasePredictor()


st.title("🌱 农作物叶片病害智能识别系统")

st.markdown(
    """
    本系统使用公开预训练深度学习模型，
    对农作物叶片图片进行病害分类和健康状态识别。
    """
)

st.info(
    "请上传一张清晰的单叶片 RGB 图片。"
)

uploaded_file = st.file_uploader(
    "选择叶片图片",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")

    left, right = st.columns(2)

    with left:

        st.subheader("上传图片")

        st.image(
            image,
            use_container_width=True
        )

    with right:

        st.subheader("识别结果")

        if st.button(
            "开始识别",
            type="primary"
        ):

            with st.spinner("正在进行模型推理..."):

                predictor = load_predictor()

                import time

                start = time.perf_counter()

                results = predictor.predict(image)

                elapsed = (
                    time.perf_counter() - start
                ) * 1000

            top_result = results[0]

            st.success("识别完成")

            # 预测类别：英文转换为中文
            chinese_label = DISEASE_LABELS.get(
                top_result["label"],
                top_result["label"]
            )

            st.metric(
                "预测类别",
                chinese_label
            )

            st.metric(
                "预测置信度",
                f'{top_result["confidence"]:.2%}'
            )

            st.metric(
                "推理耗时",
                f"{elapsed:.2f} ms"
            )

            st.subheader("Top-3 预测结果")

            # Top-3 病害名称也转换为中文
            for item in results:

                chinese_label = DISEASE_LABELS.get(
                    item["label"],
                    item["label"]
                )

                st.write(
                    f'{chinese_label}：'
                    f'{item["confidence"]:.2%}'
                )

                st.progress(
                    float(item["confidence"])
                )

            if top_result["confidence"] < 0.5:

                st.warning(
                    "当前预测置信度较低，建议重新拍摄清晰图片，"
                    "并咨询农业技术人员。"
                )

            st.caption(
                "本系统仅用于农业病害初步筛查，"
                "不替代专业植保诊断。"
            )
