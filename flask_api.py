#!/usr/bin/env python3
"""
Flask API Backend for COVID-19 Detection from Chest X-Ray Images
"""

import os
import torch
import torchvision
import numpy as np
from PIL import Image
import io
import base64
from flask import Flask, request, jsonify
from flask_cors import CORS
import json

app = Flask(__name__)
CORS(app)

# Global variables for model and preprocessing
model = None
class_names = ['normal', 'viral', 'covid']
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load_model():
    """Load the trained ResNet18 model"""
    global model
    try:
        # Create the model architecture
        model = torchvision.models.resnet18(pretrained=False)
        model.fc = torch.nn.Linear(in_features=512, out_features=3)
        
        # Load trained weights if available
        model_path = 'covid_detection_model.pth'
        if os.path.exists(model_path):
            model.load_state_dict(torch.load(model_path, map_location=device))
            print(f"Loaded trained model from {model_path}")
        else:
            print("No trained model found. Using pretrained ResNet18.")
            # Use pretrained model as fallback
            model = torchvision.models.resnet18(pretrained=True)
            model.fc = torch.nn.Linear(in_features=512, out_features=3)
        
        model.to(device)
        model.eval()
        print(f"Model loaded successfully on {device}")
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

def preprocess_image(image):
    """Preprocess image for model input"""
    try:
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Apply the same transformations used during training
        transform = torchvision.transforms.Compose([
            torchvision.transforms.Resize(size=(224, 224)),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(
                mean=[0.485, 0.456, 0.406], 
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        # Apply transformations and add batch dimension
        image_tensor = transform(image).unsqueeze(0)
        return image_tensor.to(device)
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None

def predict_image(image_tensor):
    """Make prediction on preprocessed image"""
    try:
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_class = torch.argmax(outputs, dim=1).item()
            confidence = probabilities[0][predicted_class].item()
            
            # Get probabilities for all classes
            class_probabilities = {}
            for i, class_name in enumerate(class_names):
                class_probabilities[class_name] = probabilities[0][i].item()
            
            return {
                'predicted_class': class_names[predicted_class],
                'confidence': confidence,
                'class_probabilities': class_probabilities,
                'predicted_class_index': predicted_class
            }
    except Exception as e:
        print(f"Error making prediction: {e}")
        return None

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'device': str(device)
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Predict endpoint for X-ray image analysis"""
    try:
        if model is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        # Check if image file is present
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        image_file = request.files['image']
        if image_file.filename == '':
            return jsonify({'error': 'No image file selected'}), 400
        
        # Read entire file into bytes and open with PIL to avoid SpooledTemporaryFile issues
        try:
            image_bytes = image_file.read()
            # Ensure stream pointer isn't reused
            pil_stream = io.BytesIO(image_bytes)
            image = Image.open(pil_stream)
            image.load()  # force loading to catch truncated images
            image = image.convert('RGB')
        except Exception as e:
            try:
                # Fallback: try decoding via OpenCV if installed
                import numpy as _np
                import cv2 as _cv2
                arr = _np.frombuffer(image_bytes, dtype=_np.uint8)
                bgr = _cv2.imdecode(arr, _cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError('OpenCV failed to decode image')
                rgb = _cv2.cvtColor(bgr, _cv2.COLOR_BGR2RGB)
                image = Image.fromarray(rgb)
            except Exception as e2:
                return jsonify({'error': f'cannot identify image file: {e2}'}), 400
        
        # Preprocess image
        image_tensor = preprocess_image(image)
        if image_tensor is None:
            return jsonify({'error': 'Failed to preprocess image'}), 500
        
        # Make prediction
        result = predict_image(image_tensor)
        if result is None:
            return jsonify({'error': 'Failed to make prediction'}), 500
        
        # Add additional information
        result['image_size'] = image.size
        result['model_device'] = str(device)
        
        return jsonify(result)
        
    except Exception as e:
        print(f"Error in predict endpoint: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/predict_base64', methods=['POST'])
def predict_base64():
    """Predict endpoint for base64 encoded images"""
    try:
        if model is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No base64 image provided'}), 400
        
        # Decode base64 image
        try:
            image_data = base64.b64decode(data['image'])
            image = Image.open(io.BytesIO(image_data))
        except Exception as e:
            return jsonify({'error': f'Invalid base64 image: {e}'}), 400
        
        # Preprocess image
        image_tensor = preprocess_image(image)
        if image_tensor is None:
            return jsonify({'error': 'Failed to preprocess image'}), 500
        
        # Make prediction
        result = predict_image(image_tensor)
        if result is None:
            return jsonify({'error': 'Failed to make prediction'}), 500
        
        # Add additional information
        result['image_size'] = image.size
        result['model_device'] = str(device)
        
        return jsonify(result)
        
    except Exception as e:
        print(f"Error in predict_base64 endpoint: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/model_info', methods=['GET'])
def model_info():
    """Get model information"""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    return jsonify({
        'model_type': 'ResNet18',
        'num_classes': 3,
        'class_names': class_names,
        'device': str(device),
        'model_parameters': sum(p.numel() for p in model.parameters())
    })

if __name__ == '__main__':
    print("Loading COVID-19 detection model...")
    if load_model():
        print("Starting Flask API server...")
        app.run(host='0.0.0.0', port=5000, debug=False)
    else:
        print("Failed to load model. Exiting.")
