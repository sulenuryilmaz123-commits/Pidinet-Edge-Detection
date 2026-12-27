# Pidinet-Edge-Detection
PiDiNet Edge Detection Web Application

# PiDiNet Edge Detection

A web application for comparing traditional Canny edge detection with deep learning-based PiDiNet edge detection.

## Features

- Upload JPG, JPEG and PNG images.
- Detect edges using Canny.
- Detect edges using pretrained PiDiNet.
- Compare both results side by side.
- No model training required.

## Model

PiDiNet uses pretrained weights from:

`trained_models/table5_pidinet.pth`

## Technologies

- Python
- PyTorch
- OpenCV
- Streamlit
- NumPy

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```
