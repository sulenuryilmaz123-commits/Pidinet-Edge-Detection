
import streamlit as st
import torch
import numpy as np
import cv2

from PIL import Image
from pathlib import Path
from types import SimpleNamespace
from models import pidinet


# --------------------------------------------------
# PAGE SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="PiDiNet Edge Detection",
    page_icon="🔍",
    layout="wide"
)

st.title("PiDiNet Edge Detection")
st.write(
    "Upload an image and compare traditional Canny "
    "edge detection with the trained PiDiNet model."
)


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

MODEL_PATH = Path("trained_models/table5_pidinet.pth")


@st.cache_resource
def load_model():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    args = SimpleNamespace(
        config="carv4",
        dil=True,
        sa=True
    )

    model = pidinet(args)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device
    )

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    # Remove DataParallel prefix if present
    state_dict = {
        key.replace("module.", "", 1): value
        for key, value in state_dict.items()
    }

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model, device


# --------------------------------------------------
# CANNY EDGE DETECTION
# --------------------------------------------------

def canny_detection(image):

    image_np = np.array(image.convert("RGB"))

    gray = cv2.cvtColor(
        image_np,
        cv2.COLOR_RGB2GRAY
    )

    edges = cv2.Canny(
        gray,
        threshold1=100,
        threshold2=200
    )

    return edges


# --------------------------------------------------
# PIDINET EDGE DETECTION
# --------------------------------------------------

def pidinet_detection(image, model, device):

    image_np = np.array(
        image.convert("RGB"),
        dtype=np.float32
    ) / 255.0

    # ImageNet normalization
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    image_np = (image_np - mean) / std

    # HWC -> CHW -> NCHW
    image_tensor = torch.from_numpy(
        image_np.transpose(2, 0, 1)
    ).float().unsqueeze(0)

    image_tensor = image_tensor.to(device)

    with torch.no_grad():

        outputs = model(image_tensor)

        # PiDiNet returns multiple side outputs
        if isinstance(outputs, (list, tuple)):
            output = outputs[-1]
        else:
            output = outputs

        output = output.squeeze().cpu().numpy()

    # Convert edge map to displayable grayscale
    output = np.nan_to_num(output)
    output = np.clip(output, 0, 1)

    output = (output * 255).astype(np.uint8)

    return output


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Original Image")

    st.image(
        image,
        use_container_width=True
    )

    if st.button("Detect Edges", type="primary"):

        try:

            with st.spinner("Loading PiDiNet model..."):

                model, device = load_model()

            with st.spinner("Detecting edges..."):

                canny_result = canny_detection(image)

                pidinet_result = pidinet_detection(
                    image,
                    model,
                    device
                )

            st.success("Edge detection completed!")

            st.subheader("Results")

            col1, col2 = st.columns(2)

            with col1:

                st.markdown("### Canny")

                st.image(
                    canny_result,
                    use_container_width=True,
                    clamp=True
                )

            with col2:

                st.markdown("### PiDiNet")

                st.image(
                    pidinet_result,
                    use_container_width=True,
                    clamp=True
                )

            st.caption(
                "PiDiNet uses pretrained weights. "
                "No model training is performed."
            )

        except Exception as e:

            st.error(f"An error occurred: {e}")

else:

    st.info("Please upload an image to get started.")

