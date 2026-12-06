import streamlit as st
import requests
import numpy as np
import os
import json

# Page configuration
st.set_page_config(
    page_title="TerraSpectra",
    page_icon="🌱",
    layout="wide"
)

# Styling
st.title("🌱 TerraSpectra")
st.subheader("Hyperspectral Crop Analysis Platform")

st.write(
    "Upload a hyperspectral patch to analyze its "
    "spectral reconstruction using the TerraSpectra model."
)

st.divider()

# Backend URL
backend_url = st.text_input(
    "FastAPI Backend URL",
    value=os.getenv("API_URL", ""),
    placeholder="https://your-backend.onrender.com"
).strip().rstrip("/")

# Backend status
if st.button("Check Backend Connection"):
    if not backend_url:
        st.warning("Enter your deployed backend URL.")
    else:
        try:
            response = requests.get(
                f"{backend_url}/health",
                timeout=30
            )
            if response.ok:
                st.success("Backend is connected!")
                st.json(response.json())
            else:
                st.error(f"Backend returned: {response.status_code}")
        except requests.RequestException as e:
            st.error(f"Connection failed: {e}")

st.divider()

# File upload
st.header("Upload Hyperspectral Data")

uploaded_file = st.file_uploader(
    "Choose a NumPy (.npy) patch",
    type=["npy"]
)

if uploaded_file is not None:

    try:
        patch = np.load(uploaded_file, allow_pickle=False)

        st.success("File uploaded successfully!")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Input Shape", str(patch.shape))

        with col2:
            st.metric("Data Type", str(patch.dtype))

        if not np.isfinite(patch).all():
            st.error("The file contains NaN or infinite values.")

        elif patch.shape != (16, 16, 216):
            st.error(
                "Expected input shape: (16, 16, 216). "
                f"Received: {patch.shape}"
            )

        else:
            st.info("Input validation successful.")

            if st.button("Run TerraSpectra Analysis"):

                if not backend_url:
                    st.warning("Enter your FastAPI backend URL.")
                else:
                    with st.spinner("Analyzing hyperspectral data..."):

                        try:
                            uploaded_file.seek(0)

                            response = requests.post(
                                f"{backend_url}/predict",
                                files={
                                    "file": (
                                        uploaded_file.name,
                                        uploaded_file.getvalue(),
                                        "application/octet-stream"
                                    )
                                },
                                timeout=180
                            )

                            if response.ok:
                                st.success("Analysis completed!")

                                try:
                                    result = response.json()
                                    st.subheader("Prediction Results")
                                    st.json(result)

                                    # Display metrics if returned
                                    if isinstance(result, dict):
                                        col1, col2 = st.columns(2)

                                        with col1:
                                            if "mse" in result:
                                                st.metric(
                                                    "MSE",
                                                    result["mse"]
                                                )

                                        with col2:
                                            if "mae" in result:
                                                st.metric(
                                                    "MAE",
                                                    result["mae"]
                                                )

                                except ValueError:
                                    st.write(response.text)

                            else:
                                st.error(
                                    f"API Error: {response.status_code}"
                                )
                                st.code(response.text)

                        except requests.RequestException as e:
                            st.error(f"Request failed: {e}")

    except Exception as e:
        st.error(f"Could not read the uploaded file: {e}")

st.divider()

st.caption(
    "TerraSpectra | Hyperspectral Reconstruction Analysis"
)
