# Skin Disease Detection

A web app that classifies a photo of skin or nails into one of five classes using a deep learning model (VGG19 transfer learning). Built as a graduation project at Arab Open University, Egypt.

> **Disclaimer:** This is an academic project. It is not a medical device and does not replace a doctor's diagnosis.

## What it does

A user uploads a close-up photo and gets a predicted class with a confidence score and the probability for every class.

Classes: **Acne, Hairloss, Nail Fungus, Normal, Skin Allergy**

The app applies two checks before it shows a result:

1. **Skin filter:** an HSV colour check rejects images that do not contain enough skin or nail area (at least 10% of pixels in the skin colour range).
2. **Confidence threshold:** predictions below 60% confidence are rejected, and the user is asked to upload a clearer photo.

Only JPG, JPEG and PNG files are accepted.

## Model

- Base model: **VGG19** pretrained on ImageNet, input size 224x224
- Custom head: AveragePooling, Flatten, Dense(128), Dropout(0.5), Dense(64), Dropout(0.5), Softmax
- Training in two phases:
  1. Train the head with the VGG19 layers frozen (learning rate 1e-4, up to 40 epochs)
  2. Fine-tune the last 10 VGG19 layers (learning rate 1e-5, up to 20 epochs)
- Batch size 8, Adam optimizer, categorical cross-entropy
- Early stopping on validation loss (patience 5)
- Data augmentation: rotation, zoom, shifts, horizontal flip
- Balanced class weights
- 80/20 train/test split

## Results

Per-class scores (from `results_graph.py`):

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| Acne | 0.94 | 0.94 | 0.94 |
| Hairloss | 1.00 | 0.90 | 0.95 |
| Nail Fungus | 1.00 | 0.97 | 0.98 |
| Normal | 0.96 | 1.00 | 0.98 |
| Skin Allergy | 0.89 | 0.96 | 0.92 |

Overall accuracy of the proposed system: **96.0%**. `comparison_graph.py` plots it against three related studies: Allugunti (2020) 88.83%, Agarwal (2021) 73.0% and Kausar (2021) 91.8%.

Charts included in the repo:

| File | Shows |
|---|---|
| `plot.png` | Training and validation loss/accuracy per epoch |
| `model_performance_graph.png` | Precision, recall and F1 per class |
| `comparison_chart.png` | Accuracy compared with related work |
| `class_distribution.png` | Number of train and test images per class |

## Tech stack

Python, Flask, TensorFlow/Keras, OpenCV, NumPy, scikit-learn, imutils, Matplotlib, HTML/CSS/JavaScript.

## Project structure

```
.
├── app.py                    # Flask app: loads the model, serves pages, /predict endpoint
├── train.py                  # Trains and evaluates the model, saves Skin_Model.h5
├── dataset_graph.py          # Draws the class distribution chart
├── results_graph.py          # Draws the per-class performance chart
├── comparison_graph.py       # Draws the comparison with related work
├── templates/                # welcome.html, home.html, upload.html
├── static/                   # CSS, JavaScript and site images
└── *.png                     # Result charts
```

## Run it locally

The trained model file (`Skin_Model.h5`, about 218 MB) and the dataset are **not** in this repo, so you need to train the model first.

1. Clone the repo and install the requirements:

   ```bash
   git clone https://github.com/fsaif7668-svg/skin-disease-detection.git
   cd skin-disease-detection
   pip install flask tensorflow opencv-python numpy scikit-learn imutils matplotlib
   ```

2. Prepare your own dataset with one folder per class, named exactly as the classes:

   ```
   dataset/dataset/train/
   ├── Acne/
   ├── Hairloss/
   ├── Nail Fungus/
   ├── Normal/
   └── Skin Allergy/
   ```

3. Train the model. This creates `Skin_Model.h5` and `plot.png`:

   ```bash
   python train.py
   # optional: python train.py --dataset path/to/train --model Skin_Model.h5 --plot plot.png
   ```

4. Start the app and open http://127.0.0.1:5000:

   ```bash
   python app.py
   ```

Uploaded photos are saved to `static/uploads/` (created automatically when the app runs). Photos rejected by the filters are deleted.

## Dataset and privacy

The dataset is not included for privacy reasons, because it contains skin images of patients. Please do not commit medical images to a public repository.

## Author

Fatma Saif Eleslam, Arab Open University, Egypt. Supervised by Dr. Amira Mohamed.
