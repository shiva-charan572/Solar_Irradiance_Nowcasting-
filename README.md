# Solar Irradiance Nowcasting using ConvLSTM

## Overview
This project predicts short-term solar irradiance variations using sequential satellite cloud imagery and ConvLSTM deep learning.

## Features
- Satellite image preprocessing
- Region of Interest extraction
- ConvLSTM cloud movement prediction
- GHI estimation
- Ramp-down alert generation
- Streamlit deployment

## Tech Stack
- Python
- OpenCV
- PyTorch
- NumPy
- Pandas
- Streamlit

## Project Workflow
Input 5 Sequential Satellite Frames → ConvLSTM Prediction → Cloud Opacity → Predicted GHI → Ramp Down Alert

## Run
pip install -r requirements.txt
python -m streamlit run app.py

## Output
- Cloud prediction (+15 min)
- Predicted solar irradiance
- Forecast confidence
- Ramp-down alerts
