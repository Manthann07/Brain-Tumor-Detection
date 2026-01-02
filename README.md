# 🧠 Brain Tumor Detection System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18.0-orange.svg)
![Flask](https://img.shields.io/badge/Flask-3.1.0-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

**An AI-powered web application for detecting and classifying brain tumors from MRI images using deep learning**

[Features](#-features) • [Installation](#-installation) • [Usage](#-usage) • [Model Details](#-model-architecture) • [Project Structure](#-project-structure)

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Technology Stack](#-technology-stack)
- [Model Architecture](#-model-architecture)
- [Installation](#-installation)
- [Usage](#-usage)
- [Project Structure](#-project-structure)
- [API Endpoints](#-api-endpoints)
- [Troubleshooting](#-troubleshooting)
- [Medical Disclaimer](#-medical-disclaimer)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🎯 Overview

The **Brain Tumor Detection System** is a deep learning-based web application that analyzes brain MRI images to detect and classify tumors. The system uses a Convolutional Neural Network (CNN) built on VGG16 architecture to identify four different categories:

- **Pituitary Tumor** - Tumors in the pituitary gland
- **Meningioma** - Tumors in the meninges (membranes surrounding the brain)
- **Glioma** - Tumors in the glial cells
- **No Tumor** - Normal brain tissue

The application provides a modern, user-friendly interface with real-time predictions and confidence scores, making it suitable for research, educational purposes, and preliminary medical analysis.

---

## ✨ Features

- 🖼️ **Image Upload**: Drag-and-drop or click to upload MRI images
- 🤖 **AI-Powered Detection**: Deep learning model for accurate tumor classification
- 📊 **Confidence Scores**: Real-time prediction confidence percentages
- 🎨 **Modern UI**: Futuristic, responsive design with smooth animations
- ⚡ **Fast Processing**: Quick analysis with optimized model inference
- 📱 **Responsive Design**: Works seamlessly on desktop and mobile devices
- 🔒 **Error Handling**: Robust error handling and model loading fallbacks
- 📈 **Visual Results**: Display uploaded images alongside diagnostic results

---

## 🛠️ Technology Stack

### Backend
- **Python 3.8+**
- **Flask 3.1.0** - Web framework
- **TensorFlow 2.18.0** - Deep learning framework
- **Keras 3.7.0** - High-level neural networks API
- **Pillow 11.1.0** - Image processing
- **NumPy 2.0.2** - Numerical computing

### Frontend
- **HTML5/CSS3** - Modern web standards
- **Bootstrap 5.3.0** - Responsive UI framework
- **Bootstrap Icons** - Icon library
- **JavaScript** - Interactive functionality

### Deep Learning
- **VGG16** - Pre-trained CNN architecture (transfer learning)
- **ImageNet Weights** - Pre-trained weights for feature extraction

---

## 🧬 Model Architecture

The model uses **transfer learning** with VGG16 as the base architecture:

```
Input Layer (128×128×3)
    ↓
VGG16 Base Model (Frozen layers, last 3 layers trainable)
    ↓
Flatten Layer
    ↓
Dropout (0.3)
    ↓
Dense Layer (128 units, ReLU activation)
    ↓
Dropout (0.2)
    ↓
Output Layer (4 units, Softmax activation)
```

### Model Specifications

- **Input Size**: 128×128×3 (RGB images)
- **Base Model**: VGG16 (ImageNet pre-trained)
- **Trainable Layers**: Last 3 layers of VGG16 base
- **Optimizer**: Adam (learning rate: 0.0001)
- **Loss Function**: Sparse Categorical Crossentropy
- **Output Classes**: 4 (pituitary, notumor, meningioma, glioma)
- **Regularization**: Dropout layers (0.3 and 0.2)

### Class Labels

The model predicts one of four classes:
- **Index 0**: Pituitary tumor
- **Index 1**: No tumor
- **Index 2**: Meningioma
- **Index 3**: Glioma

---

## 📦 Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- Git (optional, for cloning the repository)

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd "Brain Tumor Deployment"
```

Or download and extract the project folder.

### Step 2: Create Virtual Environment (Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: TensorFlow installation may take several minutes. Ensure you have a stable internet connection.

### Step 4: Verify Model File

Ensure the trained model file exists at:
```
models/model.h5
```

If the model file is missing, you'll need to train the model first using the Jupyter notebook:
```
models/Brain_Tumor_Prediction.ipynb
```

### Step 5: Create Required Directories

The application will automatically create the `uploads/` directory, but you can create it manually:

```bash
mkdir uploads
```

---

## 🚀 Usage

### Starting the Application

1. **Activate your virtual environment** (if using one):
   ```bash
   # Windows
   venv\Scripts\activate
   
   # Linux/Mac
   source venv/bin/activate
   ```

2. **Run the Flask application**:
   ```bash
   python main.py
   ```

3. **Open your web browser** and navigate to:
   ```
   http://localhost:5000
   ```

### Using the Web Interface

1. **Upload an Image**:
   - Click on the upload zone or drag and drop an MRI image
   - Supported formats: JPG, PNG, DICOM
   - Maximum file size: 10MB (recommended)
   - Minimum resolution: 512×512 pixels

2. **Analyze**:
   - Click the "Execute Analysis" button
   - Wait for the neural network to process the image (typically 2-5 seconds)

3. **View Results**:
   - The system displays:
     - Tumor classification (type or "No Tumor")
     - Confidence score (percentage)
     - Uploaded image preview
     - System analytics

### Sample Images

Test the application with sample images located in:
```
Sample MRI Images/
```

---

## 📁 Project Structure

```
Brain Tumor Deployment/
│
├── main.py                          # Flask application entry point
├── requirements.txt                 # Python dependencies
├── README.md                        # Project documentation
│
├── models/
│   ├── model.h5                     # Trained model weights
│   └── Brain_Tumor_Prediction.ipynb # Model training notebook
│
├── templates/
│   └── index.html                   # Frontend HTML template
│
├── uploads/                         # Uploaded images storage (auto-created)
│
├── Sample MRI Images/               # Test images
│   ├── Te-gl_0015.jpg              # Glioma sample
│   ├── Te-meTr_0001.jpg            # Meningioma sample
│   ├── Te-noTr_0004.jpg            # No tumor sample
│   └── Te-piTr_0003.jpg            # Pituitary sample
│
└── __pycache__/                     # Python cache (auto-generated)
```

---

## 🔌 API Endpoints

### GET `/`
- **Description**: Renders the main upload interface
- **Response**: HTML page with upload form

### POST `/`
- **Description**: Handles image upload and prediction
- **Request**: Multipart form data with `file` field
- **Response**: HTML page with prediction results
- **Parameters**:
  - `file`: Image file (JPG, PNG, or DICOM)

### GET `/uploads/<filename>`
- **Description**: Serves uploaded image files
- **Response**: Image file
- **Parameters**:
  - `filename`: Name of the uploaded file

---

## 🔧 Troubleshooting

### Model Loading Issues

**Problem**: Model fails to load with error messages

**Solutions**:
1. Ensure `models/model.h5` exists in the correct location
2. Check TensorFlow version compatibility
3. The application includes automatic fallback to rebuild the model architecture
4. If issues persist, retrain the model using the provided Jupyter notebook

### Import Errors

**Problem**: `ModuleNotFoundError` when running the application

**Solution**:
```bash
pip install -r requirements.txt
```

### Port Already in Use

**Problem**: `Address already in use` error

**Solution**: Change the port in `main.py`:
```python
app.run(debug=True, port=5001)  # Use a different port
```

### Image Upload Fails

**Problem**: Images not uploading or processing

**Solutions**:
1. Check file size (should be < 10MB)
2. Verify image format (JPG, PNG supported)
3. Ensure `uploads/` directory has write permissions
4. Check console for error messages

### Low Prediction Accuracy

**Problem**: Incorrect predictions

**Solutions**:
1. Ensure images are clear brain MRI scans
2. Use images with good contrast and resolution
3. Verify the model was trained properly
4. Check that image preprocessing matches training pipeline

---

## ⚠️ Medical Disclaimer

**IMPORTANT**: This application is designed for **research and educational purposes only**. 

- ❌ **NOT for clinical diagnosis**: This system should **NOT** be used as a substitute for professional medical diagnosis
- ⚠️ **Consult healthcare professionals**: Always consult qualified medical professionals for actual medical diagnosis and treatment
- 🔬 **Research tool**: This tool is intended for academic research, learning, and preliminary analysis
- 📋 **No medical liability**: The developers assume no responsibility for medical decisions made based on this system's output

**Always seek professional medical advice for health-related concerns.**

---

## 🤝 Contributing

Contributions are welcome! To contribute:

1. **Fork the repository**
2. **Create a feature branch**:
   ```bash
   git checkout -b feature/your-feature-name
   ```
3. **Make your changes** and test thoroughly
4. **Commit your changes**:
   ```bash
   git commit -m "Add your meaningful commit message"
   ```
5. **Push to the branch**:
   ```bash
   git push origin feature/your-feature-name
   ```
6. **Open a Pull Request**

### Contribution Guidelines

- Follow PEP 8 Python style guidelines
- Add comments for complex code sections
- Update documentation for new features
- Test your changes before submitting
- Ensure backward compatibility when possible

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 🙏 Acknowledgments

- **VGG16 Architecture**: Pre-trained model from ImageNet
- **TensorFlow/Keras**: Deep learning framework
- **Flask**: Web framework
- **Bootstrap**: UI framework
- Medical imaging community for datasets and research

---

## 📧 Contact & Support

For questions, issues, or contributions:

- **Issues**: Open an issue on the repository
- **Questions**: Check existing issues or create a new one
- **Contributions**: Submit a pull request

---

## 📊 Future Enhancements

Potential improvements for future versions:

- [ ] Support for DICOM file format
- [ ] Batch image processing
- [ ] Model performance metrics dashboard
- [ ] User authentication and history
- [ ] API endpoints for programmatic access
- [ ] Docker containerization
- [ ] Cloud deployment guides
- [ ] Additional tumor type classifications
- [ ] Model explainability features
- [ ] Integration with PACS systems

---

<div align="center">

**Made with ❤️ for medical research and education**

⭐ **Star this repository if you find it helpful!**

</div>

