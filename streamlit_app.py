#!/usr/bin/env python3
"""
Streamlit Frontend for COVID-19 Detection from Chest X-Ray Images
"""

import streamlit as st
import requests
import json
import base64
import io
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import time
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib import colors

# Initialize session state for results
if 'last_result' not in st.session_state:
    st.session_state.last_result = None
if 'last_image_bytes' not in st.session_state:
    st.session_state.last_image_bytes = None
if 'last_filename' not in st.session_state:
    st.session_state.last_filename = None

# Page configuration
st.set_page_config(
    page_title="COVID-19 X-Ray Detection",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Constants
API_BASE_URL = "http://localhost:5000"
SUPPORTED_FORMATS = ["png", "jpg", "jpeg", "bmp", "tiff"]

def main():
    # Header
    st.title("🫁 COVID-19 Chest X-Ray Detection System")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("🔧 Settings")
        
        # API Status Check
        api_status = check_api_status()
        if api_status:
            st.success("✅ API Connected")
            st.info(f"Device: {api_status.get('device', 'Unknown')}")
        else:
            st.error("❌ API Not Connected")
            st.info("Please start the Flask API server first")
        
        st.markdown("---")
        
        # Model Information
        if api_status:
            model_info = get_model_info()
            if model_info:
                st.subheader("🤖 Model Info")
                st.write(f"**Type:** {model_info.get('model_type', 'Unknown')}")
                st.write(f"**Classes:** {model_info.get('num_classes', 'Unknown')}")
                st.write(f"**Parameters:** {model_info.get('model_parameters', 'Unknown'):,}")
        
        st.markdown("---")
        
        # Instructions
        st.subheader("📋 Instructions")
        st.markdown("""
        1. Upload a chest X-ray image
        2. Click 'Analyze Image' 
        3. View detection results
        4. Check confidence scores
        """)
        
        st.markdown("---")
        
        # About
        st.subheader("ℹ️ About")
        st.markdown("""
        This system uses a deep learning model to detect:
        - **Normal** chest X-rays
        - **Viral Pneumonia** cases
        - **COVID-19** cases
        
        **Accuracy:** 95.6%
        """)

    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📤 Upload X-Ray Image")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Choose an X-ray image file",
            type=SUPPORTED_FORMATS,
            help="Supported formats: PNG, JPG, JPEG, BMP, TIFF"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded X-Ray Image")
            
            # Save to session for report
            st.session_state.last_image_bytes = uploaded_file.getvalue()
            st.session_state.last_filename = getattr(uploaded_file, 'name', 'upload.png')
            
            # Image information
            st.info(f"**Image Size:** {image.size[0]} × {image.size[1]} pixels")
            st.info(f"**Format:** {image.format}")
            st.info(f"**Mode:** {image.mode}")
    
    with col2:
        st.subheader("🔍 Analysis Results")
        
        if uploaded_file is not None:
            # Analyze button
            if st.button("🔬 Analyze Image", type="primary"):
                with st.spinner("Analyzing image..."):
                    result = analyze_image(uploaded_file)
                    
                    if result:
                        st.session_state.last_result = result
                        display_results(result)
                    else:
                        st.error("❌ Failed to analyze image. Please try again.")
        else:
            st.info("👆 Please upload an X-ray image to begin analysis")
        
        # If we have a result, show Download PDF button
        if st.session_state.last_result and st.session_state.last_image_bytes:
            st.markdown("---")
            if st.button("📄 Download Analysis Report (PDF)"):
                pdf_bytes = generate_pdf_report(
                    st.session_state.last_result,
                    st.session_state.last_image_bytes,
                    st.session_state.last_filename,
                )
                st.download_button(
                    label="⬇️ Click to save report",
                    data=pdf_bytes,
                    file_name=f"xray_report_{int(time.time())}.pdf",
                    mime="application/pdf",
                )

    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666;'>"
        "Built with ❤️ using Streamlit, Flask, and PyTorch | "
        f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        "</div>",
        unsafe_allow_html=True
    )

def check_api_status():
    """Check if the Flask API is running"""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        if response.status_code == 200:
            return response.json()
        return None
    except requests.exceptions.RequestException:
        return None

def get_model_info():
    """Get model information from the API"""
    try:
        response = requests.get(f"{API_BASE_URL}/model_info", timeout=5)
        if response.status_code == 200:
            return response.json()
        return None
    except requests.exceptions.RequestException:
        return None

def analyze_image(uploaded_file):
    """Send image to Flask API for analysis"""
    try:
        # Prepare the file for upload using explicit (filename, bytes, content-type)
        file_bytes = uploaded_file.getvalue()
        filename = getattr(uploaded_file, 'name', 'upload.png') or 'upload.png'
        content_type = getattr(uploaded_file, 'type', None) or 'application/octet-stream'
        files = {'image': (filename, file_bytes, content_type)}
        
        # Send request to API
        response = requests.post(f"{API_BASE_URL}/predict", files=files, timeout=30)
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API Error: {response.status_code} - {response.text}")
            return None
            
    except requests.exceptions.RequestException as e:
        st.error(f"Connection Error: {e}")
        return None
    except Exception as e:
        st.error(f"Unexpected Error: {e}")
        return None

def display_results(result):
    """Display the analysis results in an attractive format"""
    
    # Main prediction result
    predicted_class = result.get('predicted_class', 'Unknown')
    confidence = result.get('confidence', 0)
    
    # Color coding based on prediction
    if predicted_class == 'normal':
        color = "🟢"
        bg_color = "#d4edda"
        border_color = "#c3e6cb"
    elif predicted_class == 'viral':
        color = "🟡"
        bg_color = "#fff3cd"
        border_color = "#ffeaa7"
    elif predicted_class == 'covid':
        color = "🔴"
        bg_color = "#f8d7da"
        border_color = "#f5c6cb"
    else:
        color = "⚪"
        bg_color = "#e2e3e5"
        border_color = "#d6d8db"
    
    # Display main result
    st.markdown(
        f"""
        <div style="
            background-color: {bg_color};
            border: 2px solid {border_color};
            border-radius: 10px;
            padding: 20px;
            text-align: center;
            margin: 20px 0;
        ">
            <h2 style="margin: 0; color: #155724;">
                {color} Prediction: {predicted_class.upper()}
            </h2>
            <h3 style="margin: 10px 0; color: #155724;">
                Confidence: {confidence:.1%}
            </h3>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Confidence scores for all classes
    class_probabilities = result.get('class_probabilities', {})
    if class_probabilities:
        st.subheader("📊 Confidence Scores by Class")
        
        # Create bar chart
        classes = list(class_probabilities.keys())
        probabilities = list(class_probabilities.values())
        
        # Highlight the predicted class
        colors = ['#ff6b6b' if cls == predicted_class else '#74b9ff' for cls in classes]
        
        fig = go.Figure(data=[
            go.Bar(
                x=classes,
                y=probabilities,
                marker_color=colors,
                text=[f'{p:.1%}' for p in probabilities],
                textposition='auto',
            )
        ])
        
        fig.update_layout(
            title="Confidence Scores for Each Class",
            xaxis_title="Class",
            yaxis_title="Confidence",
            yaxis_range=[0, 1],
            showlegend=False,
            height=400
        )
        
        st.plotly_chart(fig)
        
        # Detailed probabilities table
        st.subheader("📋 Detailed Results")
        
        # Create a DataFrame-like display
        col1, col2, col3 = st.columns(3)
        
        for i, (cls, prob) in enumerate(class_probabilities.items()):
            with [col1, col2, col3][i]:
                if cls == predicted_class:
                    st.metric(
                        label=f"**{cls.upper()}** 🎯",
                        value=f"{prob:.1%}",
                        delta="PREDICTED" if prob > 0.5 else ""
                    )
                else:
                    st.metric(
                        label=f"**{cls.upper()}**",
                        value=f"{prob:.1%}"
                    )
    
    # Additional information
    if 'image_size' in result:
        st.info(f"**Image Size:** {result['image_size'][0]} × {result['image_size'][1]} pixels")
    
    if 'model_device' in result:
        st.info(f"**Model Device:** {result['model_device']}")
    
    # Recommendations based on prediction
    st.subheader("💡 Recommendations")
    
    if predicted_class == 'normal':
        st.success("✅ **Normal Result:** No immediate concerns detected. Continue regular health monitoring.")
    elif predicted_class == 'viral':
        st.warning("⚠️ **Viral Pneumonia Detected:** Please consult a healthcare provider for proper diagnosis and treatment.")
    elif predicted_class == 'covid':
        st.error("🚨 **COVID-19 Detected:** Immediate medical attention recommended. Please contact healthcare provider and follow local health guidelines.")
    
    st.info("**Note:** This is an AI-assisted screening tool. All results should be confirmed by qualified medical professionals.")

def generate_pdf_report(result: dict, image_bytes: bytes, filename: str) -> bytes:
    """Generate a detailed PDF report and return bytes."""
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    # Header
    c.setFillColor(colors.HexColor('#222831'))
    c.rect(0, height-60, width, 60, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 18)
    c.drawString(36, height-40, "COVID-19 Chest X-Ray Detection Report")

    y = height-80
    c.setFillColor(colors.black)
    c.setFont("Helvetica", 11)
    c.drawString(36, y, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    y -= 16
    c.drawString(36, y, f"Filename: {filename}")

    # Prediction Summary
    y -= 28
    c.setFont("Helvetica-Bold", 13)
    c.drawString(36, y, "Prediction Summary")
    y -= 16
    c.setFont("Helvetica", 11)
    pred = result.get('predicted_class', 'Unknown').upper()
    conf = result.get('confidence', 0.0)
    device = result.get('model_device', 'cpu')
    c.drawString(36, y, f"Predicted Class: {pred}")
    y -= 16
    c.drawString(36, y, f"Confidence: {conf:.2%}")
    y -= 16
    c.drawString(36, y, f"Model Device: {device}")

    # Class probabilities
    probs = result.get('class_probabilities', {})
    if probs:
        y -= 24
        c.setFont("Helvetica-Bold", 13)
        c.drawString(36, y, "Class Probabilities")
        y -= 16
        c.setFont("Helvetica", 11)
        for cls, p in probs.items():
            c.drawString(48, y, f"{cls.title():<16} : {p:.2%}")
            y -= 16

    # Recommendations
    y -= 16
    c.setFont("Helvetica-Bold", 13)
    c.drawString(36, y, "Recommendations")
    y -= 16
    c.setFont("Helvetica", 11)
    if result.get('predicted_class') == 'normal':
        rec = "Normal result. Continue regular health monitoring."
    elif result.get('predicted_class') == 'viral':
        rec = "Viral pneumonia detected. Consult a healthcare provider."
    elif result.get('predicted_class') == 'covid':
        rec = "COVID-19 detected. Seek immediate medical advice and follow guidelines."
    else:
        rec = "No recommendation available."
    for line in _wrap_text(rec, 90):
        c.drawString(48, y, line)
        y -= 14

    # X-Ray image
    try:
        y -= 10
        c.setFont("Helvetica-Bold", 13)
        c.drawString(36, y, "X-Ray Image")
        y -= 8
        img_reader = ImageReader(io.BytesIO(image_bytes))
        img_w, img_h = Image.open(io.BytesIO(image_bytes)).size
        max_w = width - 72
        max_h = 320
        scale = min(max_w / img_w, max_h / img_h)
        disp_w, disp_h = img_w * scale, img_h * scale
        c.drawImage(img_reader, 36, max(72, y - disp_h - 8), width=disp_w, height=disp_h, preserveAspectRatio=True, mask='auto')
    except Exception:
        pass

    # Footer
    c.setFillColor(colors.grey)
    c.setFont("Helvetica-Oblique", 9)
    c.drawString(36, 40, "Note: This AI report is for educational use. Confirm with a medical professional.")

    c.showPage()
    c.save()
    buffer.seek(0)
    return buffer.read()


def _wrap_text(text: str, width_chars: int):
    words = text.split()
    line, out = [], []
    for w in words:
        if sum(len(x) for x in line) + len(line) + len(w) <= width_chars:
            line.append(w)
        else:
            out.append(" ".join(line))
            line = [w]
    if line:
        out.append(" ".join(line))
    return out

if __name__ == "__main__":
    main()
