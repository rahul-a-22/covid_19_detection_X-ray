#!/usr/bin/env python3
"""
Startup script for COVID-19 Detection Web Application
Launches both Flask API and Streamlit frontend
"""

import subprocess
import time
import sys
import os
import requests
import webbrowser
from threading import Thread

def check_api_health(url, max_retries=30):
    """Check if the Flask API is healthy"""
    for i in range(max_retries):
        try:
            response = requests.get(f"{url}/health", timeout=2)
            if response.status_code == 200:
                print(f"✅ API is healthy after {i+1} attempts")
                return True
        except requests.exceptions.RequestException:
            pass
        
        if i < max_retries - 1:
            print(f"⏳ Waiting for API to start... ({i+1}/{max_retries})")
            time.sleep(2)
    
    print("❌ API failed to start within expected time")
    return False

def start_flask_api():
    """Start the Flask API server"""
    print("🚀 Starting Flask API server...")
    try:
        # Start Flask API in a subprocess
        process = subprocess.Popen([
            sys.executable, "flask_api.py"
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        
        print(f"📡 Flask API started with PID: {process.pid}")
        return process
    except Exception as e:
        print(f"❌ Failed to start Flask API: {e}")
        return None

def start_streamlit():
    """Start the Streamlit frontend"""
    print("🌐 Starting Streamlit frontend...")
    try:
        # Start Streamlit in a subprocess
        process = subprocess.Popen([
            sys.executable, "-m", "streamlit", "run", "streamlit_app.py",
            "--server.port", "8501",
            "--server.address", "localhost"
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        
        print(f"🎨 Streamlit started with PID: {process.pid}")
        return process
    except Exception as e:
        print(f"❌ Failed to start Streamlit: {e}")
        return None

def main():
    print("🏥 COVID-19 Detection Web Application")
    print("=" * 50)
    
    # Check if model file exists
    if not os.path.exists('covid_detection_model.pth'):
        print("⚠️  Model file not found. Training and saving model first...")
        print("🔄 Running model training script...")
        
        try:
            subprocess.run([sys.executable, "save_model.py"], check=True)
            print("✅ Model training completed!")
        except subprocess.CalledProcessError as e:
            print(f"❌ Model training failed: {e}")
            return
    else:
        print("✅ Model file found!")
    
    # Start Flask API
    flask_process = start_flask_api()
    if not flask_process:
        return
    
    # Wait for API to be healthy
    print("⏳ Waiting for Flask API to be ready...")
    if not check_api_health("http://localhost:5000"):
        print("❌ Flask API failed to start properly")
        flask_process.terminate()
        return
    
    # Start Streamlit
    streamlit_process = start_streamlit()
    if not streamlit_process:
        print("❌ Streamlit failed to start")
        flask_process.terminate()
        return
    
    # Wait a bit for Streamlit to start
    time.sleep(3)
    
    print("\n🎉 Application started successfully!")
    print("=" * 50)
    print("📱 Streamlit Frontend: http://localhost:8501")
    print("🔌 Flask API: http://localhost:5000")
    print("📊 API Health: http://localhost:5000/health")
    print("🤖 Model Info: http://localhost:5000/model_info")
    print("=" * 50)
    
    # Try to open browser
    try:
        webbrowser.open("http://localhost:8501")
        print("🌐 Opened browser automatically")
    except:
        print("🌐 Please open http://localhost:8501 in your browser")
    
    print("\n💡 Usage Instructions:")
    print("1. Upload an X-ray image in the Streamlit interface")
    print("2. Click 'Analyze Image' to get predictions")
    print("3. View detailed results and confidence scores")
    print("\n🛑 To stop the application, press Ctrl+C")
    
    try:
        # Keep the main thread alive
        while True:
            time.sleep(1)
            
            # Check if processes are still running
            if flask_process.poll() is not None:
                print("❌ Flask API process terminated")
                break
            if streamlit_process.poll() is not None:
                print("❌ Streamlit process terminated")
                break
                
    except KeyboardInterrupt:
        print("\n🛑 Shutting down application...")
        
        # Terminate processes
        if flask_process:
            flask_process.terminate()
            print("📡 Flask API stopped")
        
        if streamlit_process:
            streamlit_process.terminate()
            print("🎨 Streamlit stopped")
        
        print("👋 Application shutdown complete!")

if __name__ == "__main__":
    main()
