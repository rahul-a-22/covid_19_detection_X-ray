# 🫁 COVID-19 Chest X-Ray Detection Web Application

A comprehensive web application that uses deep learning to detect COVID-19, Viral Pneumonia, and Normal cases from chest X-ray images. Built with **Streamlit** frontend and **Flask** backend API, powered by **PyTorch**.

### Dataset
This project utilizes the **COVID-19 Radiography Database**. You can download the dataset from: https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database

**Note**: The dataset directory `COVID-19_Radiography_Dataset/` is large and is ignored in the `.gitignore` file. It is not uploaded to GitHub.

## ⚡ Quick Start (Windows)

```bash
# 1. Clone and navigate to project
git clone https://github.com/rahul-a-22/covid_19_detection_X-ray.git
cd covid_19_detection_X-ray

# 2. Create virtual environment
python -m venv .venv
.\.venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the application
.\.venv\Scripts\python.exe start_app.py

# 5. Open browser to http://localhost:8501
```

**That's it!** The app will automatically start both the API and web interface.

## 🎯 Features

- **🖼️ Image Upload**: Support for multiple image formats (PNG, JPG, JPEG, BMP, TIFF)
- **🤖 AI Detection**: 95.6% accurate ResNet18 model for chest X-ray analysis
- **📊 Real-time Results**: Instant analysis with confidence scores and visualizations
- **🌐 Web Interface**: User-friendly Streamlit frontend with responsive design
- **🔌 RESTful API**: Flask backend for easy integration with other applications
- **📱 Responsive Design**: Works on desktop, tablet, and mobile devices

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Streamlit     │    │   Flask API     │    │   PyTorch       │
│   Frontend      │◄──►│   Backend       │◄──►│   Model         │
│   (Port 8501)   │    │   (Port 5000)   │    │   (ResNet18)    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## 🚀 Quick Start

### Prerequisites

- **Python 3.8+** (Python 3.11 recommended)
- **Git** (for cloning)
- **Windows 10/11** (tested on Windows 10.0.22631)
- **4GB+ RAM** (for model loading and inference)

### Installation

1. **Clone or download the project files**
   ```bash
   git clone https://github.com/rahul-a-22/covid_19_detection_X-ray.git
   cd covid_19_detection_X-ray
   ```

2. **Create and activate virtual environment (Recommended)**
   ```bash
   # Windows (Command Prompt)
   python -m venv .venv
   .\.venv\Scripts\activate
   
   # Windows (PowerShell)
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**
   ```bash
   # Upgrade pip first
   python -m pip install --upgrade pip setuptools wheel
   
   # Install project dependencies
   pip install -r requirements.txt
   ```

### Running the Application

#### Option 1: Automatic Startup (Recommended) 🚀
```bash
# Make sure virtual environment is activated
.\.venv\Scripts\python.exe start_app.py
```

This script will automatically:
- ✅ Check if the trained model exists
- 🔄 Train and save the model if needed (first time only)
- 📡 Start the Flask API server on port 5000
- 🌐 Start the Streamlit frontend on port 8501
- 🌍 Open your browser automatically to `http://localhost:8501`

#### Option 2: Manual Startup 🔧

**Terminal 1 - Start Flask API:**
```bash
# Activate virtual environment first
.\.venv\Scripts\activate

# Start Flask API
python flask_api.py
```

**Terminal 2 - Start Streamlit Frontend:**
```bash
# Activate virtual environment first
.\.venv\Scripts\activate

# Start Streamlit
python -m streamlit run streamlit_app.py --server.port 8501
```

**Access the application:**
- 🌐 **Streamlit Frontend**: `http://localhost:8501`
- 🔌 **Flask API**: `http://localhost:5000`
- 📊 **API Health Check**: `http://localhost:5000/health`

#### Option 3: Quick Test Commands 🧪

**Test Flask API:**
```bash
# Health check
curl http://localhost:5000/health

# Model info
curl http://localhost:5000/model_info

# Test prediction (replace with actual image path)
curl -X POST -F "image=@COVID-19_Radiography_Dataset\test\covid\COVID-1200.png" http://localhost:5000/predict
```

## 📱 Usage

### Web Interface

1. **Upload Image**: Click "Browse files" to select an X-ray image
2. **Analyze**: Click "🔬 Analyze Image" button
3. **View Results**: See prediction, confidence scores, and recommendations
4. **Interpret**: Check detailed analysis and medical recommendations

### API Endpoints

- **Health Check**: `GET /health`
- **Model Info**: `GET /model_info`
- **Predict**: `POST /predict` (file upload)
- **Predict Base64**: `POST /predict_base64` (base64 encoded image)

## 🔧 Configuration

### Ports
- **Streamlit Frontend**: Port 8501
- **Flask API**: Port 5000

### Model Settings
- **Architecture**: ResNet18
- **Input Size**: 224x224 pixels
- **Classes**: Normal, Viral Pneumonia, COVID-19
- **Accuracy**: 95.6%

## 📁 Project Structure

```
Mini_project/
├── COVID-19_Radiography_Dataset/     # Dataset directory
├── flask_api.py                      # Flask backend API
├── streamlit_app.py                  # Streamlit frontend
├── save_model.py                     # Model training script
├── start_app.py                      # Startup script
├── requirements.txt                  # Python dependencies
├── README.md                         # This file
└── covid_detection_model.pth         # Trained model (generated)
```

## 🧠 Model Details

### Training Data
- **Normal**: 10,192 images
- **Viral Pneumonia**: 1,345 images
- **COVID-19**: 3,616 images
- **Total**: 15,153 training images

### Model Performance
- **Training Accuracy**: 95.6%
- **Model Type**: ResNet18 (pretrained)
- **Fine-tuning**: Adam optimizer, CrossEntropyLoss
- **Data Augmentation**: Resize, RandomHorizontalFlip, Normalization

## 🔍 API Documentation

### Health Check
```bash
curl http://localhost:5000/health
```

### Predict Image
```bash
curl -X POST -F "image=@xray.png" http://localhost:5000/predict
```

### Model Information
```bash
curl http://localhost:5000/model_info
```

## 🛠️ Development

### Adding New Features
1. Modify `flask_api.py` for backend changes
2. Update `streamlit_app.py` for frontend changes
3. Test with sample images
4. Update requirements.txt if new dependencies added

### Customizing the Model
1. Modify `save_model.py` for model architecture changes
2. Adjust hyperparameters in training function
3. Retrain and save new model
4. Update API to use new model

## 🚨 Important Notes

### Medical Disclaimer
⚠️ **This is an AI-assisted screening tool for educational and research purposes only. All results should be confirmed by qualified medical professionals. Do not use for actual medical diagnosis.**

### Performance
- **CPU**: Slower inference, suitable for development
- **GPU**: Faster inference, recommended for production
- **Memory**: Requires ~2GB RAM for model loading

### Supported Formats
- **Input**: PNG, JPG, JPEG, BMP, TIFF
- **Output**: JSON responses with prediction data

## 🐛 Troubleshooting

### Common Issues

1. **Port Already in Use**
   ```bash
   # Kill processes using ports
   netstat -ano | findstr :5000
   netstat -ano | findstr :8501
   
   # Or kill all Python processes (Windows)
   taskkill /f /im python.exe
   ```

2. **Virtual Environment Issues**
   ```bash
   # If you get "No pyvenv.cfg file" error:
   # Remove broken venv and recreate
   rmdir /s /q .venv
   python -m venv .venv
   .\.venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Module Import Errors**
   ```bash
   # If you get missing module errors (plotly, reportlab, etc.):
   # Make sure you're using the venv Python
   .\.venv\Scripts\python.exe -c "import plotly; print('OK')"
   
   # Or reinstall dependencies
   .\.venv\Scripts\pip.exe install -r requirements.txt
   ```

4. **Streamlit Parameter Errors**
   ```bash
   # If you get "unexpected keyword argument 'use_container_width'" error:
   # This is fixed in the current version, but if it happens:
   # Remove use_container_width=True from st.image(), st.button(), etc.
   ```

5. **Model Not Loading**
   - Check if `covid_detection_model.pth` exists
   - Run `python save_model.py` to generate model
   - Ensure you have enough RAM (4GB+ recommended)

6. **API Connection Error**
   - Ensure Flask API is running on port 5000
   - Check firewall settings
   - Verify API health: `curl http://localhost:5000/health`

7. **Dependencies Missing**
   ```bash
   # Activate venv first
   .\.venv\Scripts\activate
   
   # Then install
   pip install -r requirements.txt
   ```

8. **Python Version Issues**
   ```bash
   # Check Python version
   python --version
   
   # Should be Python 3.8+ (3.11 recommended)
   # If using system Python, create venv with specific version
   C:\Users\rahul\AppData\Local\Programs\Python\Python311\python.exe -m venv .venv
   ```

### Logs
- **Flask API**: Check terminal output
- **Streamlit**: Check terminal output
- **Model**: Check for CUDA/CPU device messages

## 📈 Performance Optimization

### For Production
1. **Use GPU**: Install CUDA-enabled PyTorch
2. **Model Optimization**: Use TorchScript or ONNX
3. **Load Balancing**: Deploy multiple API instances
4. **Caching**: Implement Redis for model caching

### For Development
1. **Smaller Images**: Use lower resolution for faster processing
2. **Batch Processing**: Process multiple images at once
3. **Model Quantization**: Use INT8 quantization for faster inference

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is for educational and research purposes. Please ensure compliance with local regulations and medical device laws.

## 🙏 Acknowledgments

- **Dataset**: COVID-19 Radiography Database from Kaggle
- **Framework**: PyTorch, Streamlit, Flask
- **Model**: ResNet18 architecture
- **Community**: Open source contributors

## 📞 Support

For issues and questions:
1. Check the troubleshooting section
2. Review API documentation
3. Check terminal logs
4. Create an issue with detailed error information

---

## 🔧 Recent Fixes (Latest Update)

- ✅ Fixed `use_container_width` parameter compatibility with Streamlit 1.32.0
- ✅ Added missing dependencies (plotly, reportlab)
- ✅ Resolved virtual environment setup issues
- ✅ Updated startup instructions for Windows users
- ✅ Added comprehensive troubleshooting guide

## 📋 System Requirements

- **OS**: Windows 10/11 (tested on Windows 10.0.22631)
- **Python**: 3.8+ (3.11 recommended)
- **RAM**: 4GB+ (8GB recommended for smooth operation)
- **Storage**: 2GB+ free space for model and dependencies
- **Browser**: Modern browser with JavaScript enabled

---

**Built with ❤️ using Streamlit, Flask, and PyTorch**

*Last updated: January 2025*
=======
# covid_19_detection_X-ray
>>>>>>> 0ddfd83eccebf6cf7bcd9946a297897c17436137
