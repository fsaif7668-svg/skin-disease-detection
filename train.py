from tensorflow.keras.applications import VGG19
from tensorflow.keras.layers import AveragePooling2D, Dropout, Flatten, Dense, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import LabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils import class_weight
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from imutils import paths
import matplotlib.pyplot as plt
import numpy as np
import argparse
import cv2
import os

# -------------------------------
# Argument parser
# -------------------------------
ap = argparse.ArgumentParser()
ap.add_argument("-d","--dataset", type=str, default="dataset/dataset/train")
ap.add_argument("-p","--plot", type=str, default="plot.png")
ap.add_argument("-m","--model", type=str, default="Skin_Model.h5")  #  .h5 بدل .model
args = vars(ap.parse_args())

# -------------------------------
# Initial training rate , number of epoches,
# and batch size
# -------------------------------
data = []
labels = []

INIT_LR = 1e-4
EPOCHS = 40
BS = 8

print("[INFO] loading images...")
imagepaths = list(paths.list_images(args["dataset"]))

# -------------------------------
# Load Data
# -------------------------------
for imagepath in imagepaths:
    label = imagepath.split(os.path.sep)[-2]
    image = cv2.imread(imagepath)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image,(224,224))
    data.append(image)
    labels.append(label)

data = np.array(data, dtype="float32") / 255.0
labels = np.array(labels)

# -------------------------------
# Encode Labels correctly
# -------------------------------
lb = LabelBinarizer()
labels = lb.fit_transform(labels)  # 1-hot encoding
num_classes = len(lb.classes_)
print(lb.classes_)

# -------------------------------
# Train/Test Split
# -------------------------------
(trainX , testX , trainY , testY) = train_test_split(
    data, labels, test_size=0.20, random_state=42)

# -------------------------------
# Class Weights
# -------------------------------
y_int = trainY.argmax(axis=1)
classWeights = class_weight.compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_int),
    y=y_int
)
classWeights = dict(enumerate(classWeights))

# -------------------------------
# Data Augmentation
# -------------------------------
trainAug = ImageDataGenerator(
    rotation_range=30,
    zoom_range=0.2,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    fill_mode="nearest"
)

# -------------------------------
# Build Model
# -------------------------------
baseModel = VGG19(weights="imagenet", include_top=False,
                 input_tensor=Input(shape=(224,224,3)))

headModel = baseModel.output
headModel = AveragePooling2D(pool_size=(2,2))(headModel)
headModel = Flatten(name="flatten")(headModel)
headModel = Dense(128, activation="relu")(headModel)
headModel = Dropout(0.5)(headModel)
headModel = Dense(64, activation="relu")(headModel)
headModel = Dropout(0.5)(headModel)
headModel = Dense(num_classes, activation="softmax")(headModel)

model = Model(inputs=baseModel.input , outputs=headModel)

# Freeze all layers initially
for layer in baseModel.layers:
    layer.trainable = False

# -------------------------------
# Compile
# -------------------------------
opt = Adam(learning_rate=INIT_LR)
model.compile(loss="categorical_crossentropy",
              optimizer=opt,
              metrics=["accuracy"])

# -------------------------------
# Early Stopping
# -------------------------------
earlystop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

# -------------------------------
# Train (Phase 1: Head only)
# -------------------------------
print("[INFO] training head...")
H = model.fit(
    trainAug.flow(trainX, trainY, batch_size=BS),
    steps_per_epoch=len(trainX) // BS,
    validation_data=(testX, testY),
    validation_steps=len(testX) // BS,
    epochs=EPOCHS,
    class_weight=classWeights,
    callbacks=[earlystop]
)

# -------------------------------
# Fine-Tuning (Phase 2: last 10 layers)
# -------------------------------
print("[INFO] fine-tuning...")
for layer in baseModel.layers[-10:]:
    layer.trainable = True

model.compile(loss="categorical_crossentropy",
              optimizer=Adam(learning_rate=INIT_LR/10),
              metrics=["accuracy"])

H2 = model.fit(
    trainAug.flow(trainX, trainY, batch_size=BS),
    steps_per_epoch=len(trainX) // BS,
    validation_data=(testX, testY),
    validation_steps=len(testX) // BS,
    epochs=20,
    class_weight=classWeights,
    callbacks=[earlystop]
)

# -------------------------------
# Evaluate
# -------------------------------
print("[INFO] evaluating network...")
predIdxs = model.predict(testX, batch_size=BS)
predIdxs = np.argmax(predIdxs ,axis=1)

print(classification_report(testY.argmax(axis=1), predIdxs,
                            target_names=lb.classes_))

cm = confusion_matrix(testY.argmax(axis=1), predIdxs)
print(cm)

# -------------------------------
# Save Model
# -------------------------------
print("[INFO] saving model...")
model.save(args["model"])  #  حفظ باسم .h5

# -------------------------------
# Plot Training Curves
# -------------------------------
plt.style.use("ggplot")
plt.figure()

loss = H.history["loss"] + H2.history["loss"]
val_loss = H.history["val_loss"] + H2.history["val_loss"]
acc = H.history["accuracy"] + H2.history["accuracy"]
val_acc = H.history["val_accuracy"] + H2.history["val_accuracy"]

N = len(loss)

plt.plot(np.arange(0, N), loss, label="train_loss")
plt.plot(np.arange(0, N), val_loss, label="val_loss")
plt.plot(np.arange(0, N), acc, label="train_acc")
plt.plot(np.arange(0, N), val_acc, label="val_acc")

plt.title("Training Loss and Accuracy")
plt.xlabel("Epoch #")
plt.ylabel("Loss/Accuracy")
plt.legend(loc="lower left")
plt.savefig(args["plot"])