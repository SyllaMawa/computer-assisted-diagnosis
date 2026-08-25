# Pneumonia Detection from Chest X-Ray Images

A deep learning project for computer-aided diagnosis using convolutional neural networks to detect pneumonia from chest X-ray images. This project leverages transfer learning with ResNet-18 to achieve high accuracy in binary classification (Normal vs Pneumonia).

## 🎯 Project Overview

### Objective
Build an image classification model to assist in computer-aided diagnosis of pneumonia from chest X-ray radiographs, providing a decision support tool for radiologists to improve diagnostic speed and reduce error rates.

### Key Features
- **Transfer Learning**: Fine-tuned ResNet-18 pre-trained on ImageNet
- **Medical Image Processing**: Custom data pipeline for chest X-ray preprocessing
- **High Accuracy**: Achieves ~85-90% classification accuracy
- **Real-time Inference**: Fast prediction on new chest X-rays
- **Visualization**: TensorBoard integration for training monitoring
- **Batch Processing**: Efficient inference on multiple images

## 📊 Dataset

### Source
[Kaggle - Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

### Statistics
- **Total Images**: ~5,863 grayscale JPEG images
- **Classes**: 2 (Normal, Pneumonia)
- **Format**: Chest X-ray radiographs (various resolutions)
- **Split**: Train (70%) / Validation (15%) / Test (15%)

### Dataset Structure
```
data/
├── chest_xray/
    ├── train/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    ├── val/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    └── test/
        ├── NORMAL/
        └── PNEUMONIA/
```

### Challenge
The dataset is **imbalanced** with more pneumonia cases than normal cases, requiring careful handling during training.

## 🏗️ Architecture

### Model: ResNet-18 (Fine-tuned)

**Why ResNet-18?**
- Pre-trained on ImageNet for robust feature extraction
- Excellent balance between accuracy and computational efficiency
- Interpretable with Grad-CAM visualization capabilities
- Suitable for clinical deployment

**Architecture Modifications:**
```python
model = resnet18(pretrained=True)
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 2)  # Binary classification head
```

**Input Processing:**
- Grayscale → RGB conversion (3 channels)
- Resize: 224×224 pixels
- Normalization: ImageNet statistics
- Data augmentation: Random flips, rotations (±10°)

## 📁 Project Structure

```
.
├── main.py              # Training script with ResNet-18
├── dataset.py           # Custom Dataset class and transforms
├── inference.py         # Model evaluation and batch inference
├── exam_ibm.pdf        # Project documentation (French)
└── models/             # Saved model checkpoints
    ├── model.pth
    ├── model5.pth
    └── model10.pth
```

## 🚀 Installation

### Requirements

```bash
# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install torch torchvision
pip install pillow matplotlib tqdm
pip install tensorboard
```

### Manual Installation

```bash
pip install torch==2.6.0
pip install torchvision==0.21.0
pip install Pillow==11.1.0
pip install matplotlib==3.10.1
pip install tqdm
pip install tensorboard
```

## 💻 Usage

### 1. Data Preparation

Download the dataset from Kaggle and organize it in the expected structure:

```bash
# Download from Kaggle
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia

# Extract and organize
unzip chest-xray-pneumonia.zip -d data/
```

Update the `data_dir` path in `dataset.py`:
```python
data_dir = "path/to/your/data/chest_xray"
```

### 2. Training the Model

```bash
python main.py
```

**Training Configuration:**
- **Model**: ResNet-18 (ImageNet pre-trained)
- **Optimizer**: Adam (lr=1e-4)
- **Loss Function**: CrossEntropyLoss
- **Batch Size**: 8 (train), 4 (validation)
- **Epochs**: 10 (configurable)
- **Device**: Automatic GPU/CPU detection

**Features:**
- Automatic checkpointing every 5 epochs
- TensorBoard logging (loss, accuracy, images)
- Validation every 2 epochs

### 3. Monitor Training with TensorBoard

```bash
tensorboard --logdir=v1
```

Open http://localhost:6006 in your browser to visualize:
- Training/validation loss curves
- Accuracy metrics
- Sample batch images

### 4. Inference on Test Set

```bash
python inference.py
```

**Output:**
- Batch predictions with visualization
- Per-image classification (Normal/Pneumonia)
- Overall accuracy on test set
- Optional: Display predictions with matplotlib

### 5. Single Image Prediction

Modify `inference.py` to predict on a single image:

```python
input_path = "path/to/your/xray.jpeg"
input_img = Image.open(input_path)
input_tensor = transform(input_img)

model.eval()
with torch.no_grad():
    output = model(input_tensor.unsqueeze(0))
    _, predicted = torch.max(output, 1)
    
if predicted == 0:
    print("Prediction: NORMAL")
else:
    print("Prediction: PNEUMONIA")
```

## 📊 Data Preprocessing

### Transforms Pipeline

**Training Set:**
```python
- Grayscale → RGB (3 channels)
- Resize to 224×224
- Random horizontal flip
- Random rotation (±10°)
- Normalize with ImageNet stats
```

**Validation/Test Set:**
```python
- Grayscale → RGB (3 channels)
- Resize to 224×224
- Normalize with ImageNet stats
```

### Normalization Values
```python
mean = [0.485, 0.456, 0.406]  # ImageNet mean
std = [0.229, 0.224, 0.225]   # ImageNet std
```

## 🎯 Results

### Model Performance

| Metric | Value |
|--------|-------|
| **Architecture** | ResNet-18 (Fine-tuned) |
| **Test Accuracy** | ~85-90% |
| **Training Time** | ~10-15 min (GPU) |
| **Inference Time** | <100ms per image |

### Model Comparison (from documentation)

| Model | Accuracy | Speed | Notes |
|-------|----------|-------|-------|
| **Basic CNN** | Baseline | Fast | Prone to overfitting |
| **ResNet-18** | 85-90% | Medium | **Recommended** |
| **EfficientNet-B0** | ~85-90% | Fast | Good alternative |

## 🔍 Model Interpretability

The project supports **Grad-CAM** visualization (can be implemented) to show which regions of the X-ray the model focuses on:

- Highlights affected lung areas
- Helps radiologists understand model decisions
- Increases trust in AI predictions

## ⚠️ Limitations

1. **Dataset Size**: Limited to ~5,863 images
2. **Data Source**: Single source (potential bias)
3. **Class Imbalance**: More pneumonia cases than normal
4. **Generalization**: Performance may vary across different hospitals/equipment
5. **Clinical Validation**: Requires extensive validation before real-world deployment

## 🚀 Future Improvements

### Short-term
- [ ] Implement class weighting for imbalanced data
- [ ] Add Grad-CAM visualization
- [ ] Implement early stopping
- [ ] Add learning rate scheduler
- [ ] Cross-validation for robust evaluation

### Long-term
- [ ] Collect multi-source data (different hospitals, demographics)
- [ ] Test Vision Transformers (ViT)
- [ ] Multi-class classification (bacterial vs viral pneumonia)
- [ ] Ensemble methods for improved accuracy
- [ ] Real-time web/mobile deployment
- [ ] Integration with clinical workflows
- [ ] Uncertainty quantification for predictions

## 📈 Training Tips

### Hyperparameter Tuning
```python
# Experiment with:
- Learning rates: [1e-3, 1e-4, 1e-5]
- Batch sizes: [4, 8, 16, 32]
- Optimizers: [Adam, SGD with momentum]
- Augmentation intensity
```

### Preventing Overfitting
- Use data augmentation (rotation, flip, zoom)
- Apply dropout in custom layers
- Early stopping based on validation loss
- Regularization (L2 weight decay)

### Handling Class Imbalance
```python
# Option 1: Weighted loss
class_weights = torch.tensor([1.0, 3.0])  # Adjust based on class distribution
criterion = nn.CrossEntropyLoss(weight=class_weights)

# Option 2: Oversampling minority class
# Option 3: Undersampling majority class
```

## 🛠️ Code Examples

### Custom Dataset Loading

```python
from dataset import Dataset, data_transform
from torch.utils.data import DataLoader

train_set = Dataset(
    root_dir="data/chest_xray/train",
    transform=data_transform["train"]
)

train_loader = DataLoader(
    train_set,
    batch_size=8,
    shuffle=True,
    num_workers=4
)
```

### Model Checkpoint Loading

```python
model = resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, 2)

checkpoint = torch.load("models/model.pth")
model.load_state_dict(checkpoint)
model.eval()
```

## 📚 References

### Dataset
- [Chest X-Ray Images (Pneumonia) - Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

### Papers
- He, K., et al. (2016). Deep Residual Learning for Image Recognition. CVPR.
- Rajpurkar, P., et al. (2017). CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Neural Networks.

### Libraries
- [PyTorch](https://pytorch.org/)
- [torchvision](https://pytorch.org/vision/stable/index.html)
- [TensorBoard](https://www.tensorflow.org/tensorboard)

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Better data augmentation strategies
- Alternative architectures (EfficientNet, ViT)
- Grad-CAM implementation
- Web interface for predictions
- Docker containerization

## 📄 License

This project is for educational and research purposes. Medical AI applications require proper validation and regulatory approval before clinical deployment.

## ⚕️ Medical Disclaimer

**Important**: This is a research/educational project and should NOT be used for actual medical diagnosis without:
- Extensive clinical validation
- Regulatory approval (FDA, CE marking, etc.)
- Integration into proper clinical workflows
- Supervision by qualified medical professionals

Always consult healthcare professionals for medical decisions.

## 🎓 Academic Context

This project was developed as part of a deep learning course/assessment focusing on:
- Transfer learning techniques
- Medical image analysis
- Computer-aided diagnosis systems
- Model evaluation and validation

## 📞 Contact

For questions or collaboration opportunities, please open an issue or reach out through GitHub.

---

**Note**: Update all file paths in the scripts to match your local directory structure before running.

## Quick Start Commands

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd pneumonia-detection

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download and prepare data
# Follow Kaggle download instructions

# 4. Train the model
python main.py

# 5. Run inference
python inference.py

# 6. Monitor training
tensorboard --logdir=v1
```

Good luck with your pneumonia detection project! 🏥🔬
