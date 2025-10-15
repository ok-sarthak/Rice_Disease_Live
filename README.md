# Rice Disease Detection System

A comprehensive deep learning solution for detecting and classifying rice plant diseases using ensemble of state-of-the-art computer vision models.

## 🌾 Overview

This project implements a rice disease detection system using three powerful deep learning architectures:
- **ConvNeXt-Base** (88M parameters)
- **EfficientNetV2-M** (54M parameters) 
- **DeiT-Small** (Vision Transformer)

The system provides both a Gradio web interface for easy interaction and a Jupyter notebook for development and experimentation.

## 🚀 Features

- **Multi-model Ensemble**: Combines predictions from three different architectures for improved accuracy
- **Interactive Web Interface**: User-friendly Gradio interface for image upload and prediction
- **Batch Processing**: Support for processing multiple images at once
- **Confidence Visualization**: Displays prediction probabilities with interactive plots
- **Flexible Configuration**: Easy customization of disease classes and model weights
- **Comprehensive Logging**: Automatic logging of predictions and model performance

## 📋 Default Disease Classes

The system currently detects the following rice diseases:
1. **Bacterial leaf blight**
2. **Brown spot** 
3. **Leaf smut**

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- CUDA-compatible GPU (recommended for faster inference)

### Setup Steps

1. **Clone or download this repository**
   ```bash
   cd Rice_Disease_Live
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure disease classes (if needed)**
   
   Edit the `classes.json` file to match your specific requirements:
   ```json
   [
     "Disease Class 1",
     "Disease Class 2", 
     "Disease Class 3",
     "Additional Disease Class",
     "Healthy"
   ]
   ```
   
   **Important**: The number of classes in `classes.json` must match the number of classes your trained models expect!

4. **Add your trained model files**
   
   Place your pre-trained `.pth` model files in the `models/checkpoints/` directory:
   ```
   models/
   └── checkpoints/
      ├── your_convnext_model.pth
      ├── your_efficientnet_model.pth
      └── your_deit_model.pth
   ```

### Quick copy-paste (recommended)

Copy all your model files (*.pth) into the repository checkpoints directory:

- Destination: `models/checkpoints/`
- Ensure each file contains the expected metadata and matches a supported architecture (ConvNeXt-Base, EfficientNetV2-M, DeiT-Small).

Example files:
```text
convnext_base_rice_v1_augmented_20251014_154540.pth
deit_small_rice_v1_augmented_20251014_154738.pth
efficientnetv2_m_rice_v1_augmented_20251014_154703.pth
```
```

After copying, verify files are present in `models/checkpoints/` and restart the app if it was running.

   ```text
   convnext_base_rice_v1_augmented_20251014_154540.pth
   deit_small_rice_v1_augmented_20251014_154738.pth
   efficientnetv2_m_rice_v1_augmented_20251014_154703.pth
   ```
   
   **Model File Requirements**:
   - Models should be saved as `.pth` files
   - Each model file should contain metadata about the architecture and classes
   - Ensure model architectures match the supported types (ConvNeXt-Base, EfficientNetV2-M, DeiT-Small)

## 🎯 Usage

### Web Interface (Recommended)

Launch the Gradio web interface:
```bash
python app.py
```

Then open your browser and navigate to the displayed URL (typically `http://127.0.0.1:7860`).

**Interface Features**:
- Upload single or multiple rice leaf images
- Adjust ensemble model weights in real-time
- View prediction results with confidence scores
- Download prediction results as CSV
- Visualize prediction probabilities with interactive plots

### Jupyter Notebook

For development and experimentation:
```bash
jupyter notebook Demo.ipynb
```

The notebook contains:
- Model training pipelines
- Data preprocessing examples
- Evaluation metrics and visualization
- Batch inference examples

### Programmatic Usage

```python
from src.predict import predict_batch
from src.model_handler import load_ensemble_models

# Load models
models = load_ensemble_models("models/checkpoints/")

# Predict on images
results = predict_batch(
    image_paths=["path/to/image1.jpg", "path/to/image2.jpg"],
    models=models,
    ensemble_weights=[0.4, 0.3, 0.3]  # ConvNeXt, EfficientNet, DeiT
)
```

## ⚙️ Configuration

### Model Ensemble Weights

You can adjust the contribution of each model in the ensemble by modifying weights in the web interface or programmatically:

```python
# Equal weighting (default)
weights = [0.33, 0.33, 0.34]  # [ConvNeXt, EfficientNet, DeiT]

# Favor ConvNeXt model
weights = [0.5, 0.25, 0.25]

# Custom weighting based on validation performance
weights = [0.4, 0.35, 0.25]
```

### Custom Disease Classes

To use your own disease classes:

1. **Update `classes.json`**:
   ```json
   [
     "Your Disease 1",
     "Your Disease 2", 
     "Your Disease 3",
     "Additional Disease Class"
     "Healthy"
   ]
   ```

2. **Ensure model compatibility**: Your trained models must output the same number of classes as defined in `classes.json`

3. **Retrain or fine-tune models** if adding new disease categories

## 📁 Project Structure

```
Rice_Disease_Live/
├── app.py                          # Main Gradio web application
├── classes.json                    # Disease class definitions
├── requirements.txt                # Python dependencies
├── Demo.ipynb                      # Jupyter notebook for development
├── README.md                       # This file
├── src/
│   ├── __init__.py
│   ├── model_handler.py            # Model loading and ensemble logic
│   └── predict.py                  # Prediction and inference functions
├── models/
│   └── checkpoints/                # Place your .pth model files here
│       ├── convnext_base_model.pth
│       ├── efficientnetv2_m_model.pth
│       └── deit_small_model.pth
└── logs/
    ├── predictions/                # Prediction history logs
    └── gemini/                     # Additional logging
```

## 🔧 Model Requirements

### Supported Architectures
- **ConvNeXt-Base**: `timm.create_model('convnext_base')`
- **EfficientNetV2-M**: `timm.create_model('tf_efficientnetv2_m')`  
- **DeiT-Small**: `timm.create_model('deit_small_patch16_224')`

### Model File Format
Your `.pth` files should be saved with:
```python
torch.save({
    'model_state_dict': model.state_dict(),
    'metadata': {
        'model_name': 'ConvNeXt-Base',  # or 'EfficientNetV2-M', 'DeiT-Small'
        'num_classes': 3,
        'img_size': 224,
        'training_date': '2024-10-14',
        'accuracy': 0.95
    }
}, 'model_path.pth')
```

## 📊 Performance

The ensemble approach typically provides:
- **Higher accuracy** than individual models
- **Better generalization** across different rice varieties
- **Robust predictions** with confidence estimation
- **Reduced overfitting** through model diversity

## 🐛 Troubleshooting

### Common Issues

1. **Model loading errors**:
   - Ensure `.pth` files are in `models/checkpoints/`
   - Check that model architectures match expected types
   - Verify number of classes matches `classes.json`

2. **CUDA/GPU issues**:
   - Install CUDA-compatible PyTorch version
   - System will automatically fall back to CPU if GPU unavailable

3. **Memory issues**:
   - Reduce batch size for large images
   - Use CPU inference for very large models

4. **Class mismatch errors**:
   - Ensure `classes.json` has same number of classes as trained models
   - Verify class order matches training data

### Getting Help

- Check the logs in `logs/predictions/` for detailed error information
- Enable debug mode by setting `DEBUG = True` in `app.py`
- Review the Jupyter notebook `Demo.ipynb` for usage examples

## 📝 License

This project is provided as-is for educational and research purposes.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📞 Support

For questions or issues:
1. Check the troubleshooting section above
2. Review the code documentation
3. Create an issue with detailed information about your problem

---

**Note**: Remember to place your trained model files in the `models/checkpoints/` directory and update the `classes.json` file according to your specific disease classification requirements before running the application.