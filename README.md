# Sugarcane Disease Prediction

This project provides a **Sugarcane Disease Detection and ChatBot Assistant** using deep learning and AI. Users can upload images of sugarcane leaves to detect diseases and interact with a chatbot for crop health advice.

## Features

- **Disease Prediction**: Classifies sugarcane leaf images into 6 categories:
  - Bacterial Blights
  - Healthy
  - Mosaic
  - Red Rot
  - Rust
  - Yellow
- **AI ChatBot**: Provides guidance and assistance for sugarcane crop health using Google Generative AI.
- **Interactive Web UI**: Built using **Gradio**, combining image-based predictions and chatbot interactions in a single interface.

## Files

- `app.py` : Main application file that runs the web interface.
- `DenseNetSugarcane.keras` : Pre-trained DenseNet121 model for disease classification.
- `.gitignore` : Git ignore file to prevent unnecessary files from being pushed.

## Requirements

- Python 3.9+
- TensorFlow
- OpenCV
- Gradio
- LangChain Google Generative AI
- gdown
- python-dotenv

Install dependencies:

```bash
pip install tensorflow opencv-python gradio langchain_google_genai gdown python-dotenv
