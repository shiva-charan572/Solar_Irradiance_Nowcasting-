import os
import cv2
import torch
import numpy as np
import streamlit as st

from src.convlstm_model import ConvLSTMNet

st.set_page_config(page_title="Solar Irradiance Nowcasting", layout="wide")
st.title("🌤 Solar Irradiance Nowcasting using ConvLSTM")

device = "cpu"

@st.cache_resource
def load_model():
    model = ConvLSTMNet().to(device)
    model.load_state_dict(torch.load("model.pth", map_location=device))
    model.eval()
    return model

model = load_model()

folder = "data/processed"

files = sorted([
    f for f in os.listdir(folder)
    if f.endswith(".jpg")
])

st.subheader("Input Satellite Frames")

cols = st.columns(5)
sequence = []

for i in range(5):
    img = cv2.imread(os.path.join(folder, files[i]), 0)
    sequence.append(img)

    with cols[i]:
        st.image(img, caption=f"Frame {i+1}", use_container_width=True)

sequence = np.array(sequence) / 255.0
sequence = torch.tensor(sequence).unsqueeze(0).unsqueeze(2).float()

with torch.no_grad():
    pred = model(sequence).squeeze().numpy()

pred_img = (pred * 255).astype(np.uint8)

st.subheader("Predicted Cloud Movement (+15 min)")
st.image(pred_img, use_container_width=True)

x, y = 64, 64
pixel_value = int(pred_img[y, x])

cloud_opacity = 1 - (pixel_value / 255)
predicted_ghi = 1000 * (1 - cloud_opacity)

st.subheader("Prediction Metrics")
st.write("Cloud Opacity:", round(cloud_opacity, 2))
st.write("Predicted GHI:", round(predicted_ghi, 2), "W/m²")

if predicted_ghi < 400:
    st.error("⚠ ALERT: Ramp Down Expected in 15 Minutes")
else:
    st.success("✅ Normal Solar Generation")