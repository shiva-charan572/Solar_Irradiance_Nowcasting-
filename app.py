import cv2
import torch
import numpy as np
import streamlit as st
import pandas as pd

from src.convlstm_model import ConvLSTMNet

st.set_page_config(
    page_title="Solar Nowcasting",
    page_icon="☀",
    layout="wide"
)

device = "cpu"


@st.cache_resource
def load_model():
    model = ConvLSTMNet().to(device)
    model.load_state_dict(torch.load("model.pth", map_location=device))
    model.eval()
    return model


model = load_model()

# HEADER
st.markdown(
    """
    <h1 style='text-align:center;color:#FDB813;margin-bottom:0;'>
        ☀ Solar Irradiance Nowcasting System
    </h1>
    <h4 style='text-align:center;color:gray;margin-top:0;'>
        AI-based Cloud Prediction using ConvLSTM
    </h4>
    <p style='text-align:center;color:#666;'>
        Predict cloud movement, estimate solar irradiance, and generate ramp-down alerts
    </p>
    <hr>
    """,
    unsafe_allow_html=True
)

# UPLOAD
uploaded_files = st.file_uploader(
    "Upload exactly 5 Sequential Satellite Images",
    type=["jpg", "png", "jpeg"],
    accept_multiple_files=True,
    help="Upload 5 time-sequential satellite cloud images for forecasting"
)

if uploaded_files and len(uploaded_files) == 5:

    # INPUT FRAMES
    st.subheader("📡 Input Satellite Frames")

    cols = st.columns(5)
    sequence = []

    for i, file in enumerate(uploaded_files):
        file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)

        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (128, 128))

        sequence.append(img)

        with cols[i]:
            st.image(
                img,
                caption=f"Frame {i+1}",
                use_container_width=True
            )

    # MODEL INPUT
    sequence_np = np.array(sequence).astype(np.float32) / 255.0
    sequence_tensor = torch.tensor(sequence_np).permute(0, 3, 1, 2)
    sequence_tensor = sequence_tensor.unsqueeze(0).float()

    # PREDICTION
    with st.spinner("🔄 Predicting future cloud movement..."):
        with torch.no_grad():
            pred = model(sequence_tensor).squeeze().permute(1, 2, 0).numpy()

    pred_img = (pred * 255).astype(np.uint8)

    last_frame = sequence_tensor[0, -1].permute(1, 2, 0).numpy()
    last_frame = (last_frame * 255).astype(np.uint8)

    pred_img = cv2.addWeighted(last_frame, 0.35, pred_img, 0.65, 0)
    pred_img = cv2.normalize(pred_img, None, 0, 255, cv2.NORM_MINMAX)
    pred_img = pred_img.astype(np.uint8)

    # CURRENT VS PREDICTED
    st.subheader("☁ Current vs Predicted Cloud Movement")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            last_frame,
            caption="Current Cloud Frame",
            use_container_width=True
        )

    with col2:
        st.image(
            pred_img,
            caption="Predicted Cloud (+15 min)",
            use_container_width=True
        )

    # CALCULATIONS
    pixel = pred_img[64, 64]
    brightness = np.mean(pixel)

    cloud_opacity = 1 - (brightness / 255)
    predicted_ghi = 1000 * (1 - cloud_opacity)

    status = "Ramp Down" if predicted_ghi < 400 else "Normal"

    # METRICS
    st.subheader("📈 Forecast Metrics")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("☁ Cloud Opacity", f"{cloud_opacity:.2f}")
    c2.metric("⚡ Predicted GHI", f"{predicted_ghi:.2f} W/m²")
    c3.metric("📊 Status", status)
    c4.metric("🌤 Brightness", f"{brightness:.0f}")

    # CONFIDENCE
    st.subheader("🎯 Forecast Confidence")

    confidence = max(60, 100 - (cloud_opacity * 25))
    st.progress(confidence / 100)
    st.write(f"Confidence Score: {confidence:.0f}%")

    # LOCATION
    with st.expander("📍 Solar Farm Location"):
        st.write("Location: Solar Farm Zone A")
        st.write("Latitude: 17.3850")
        st.write("Longitude: 78.4867")

    # ANALYTICS
    st.subheader("📊 Forecast Analytics")

    df = pd.DataFrame({
        "Metric": ["Cloud Opacity", "Predicted GHI (scaled)"],
        "Value": [cloud_opacity, predicted_ghi / 1000]
    })

    st.bar_chart(df.set_index("Metric"))

    # ALERT + ACTION
    st.subheader("🚨 System Recommendation")

    if predicted_ghi < 400:
        st.error("⚠ ALERT: Ramp Down Expected in 15 Minutes")

        st.warning(
            """
Recommended Action:
• Solar output may reduce soon  
• Switch to backup power if needed  
• Monitor system for next 15 minutes  
"""
        )
    else:
        st.success("✅ Normal Solar Generation")

        st.info(
            """
Recommended Action:
• Solar generation is stable  
• Continue normal operation  
• Monitor upcoming cloud movement  
"""
        )

    st.success("✅ Forecast generated successfully")

else:
    st.info("Upload exactly 5 satellite images to begin forecasting.")

# FOOTER
st.markdown(
    """
    <hr>
    <p style='text-align:center;color:gray;'>
        Developed using ConvLSTM • Satellite Image Forecasting • Renewable Energy Analytics
    </p>
    """,
    unsafe_allow_html=True
)