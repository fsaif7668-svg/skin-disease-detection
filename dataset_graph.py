import matplotlib.pyplot as plt
import numpy as np

classes = ["Acne", "Hairloss", "Nail Fungus", "Normal", "Skin Allergy"]

train_counts = [82, 95, 140, 156, 128]
test_counts = [26, 31, 32, 49, 33]

x = np.arange(len(classes))
width = 0.35

plt.figure(figsize=(10, 6))
plt.bar(x - width/2, train_counts, width, label="Train")
plt.bar(x + width/2, test_counts, width, label="Test")

plt.xlabel("Class")
plt.ylabel("Number of Images")
plt.title("Dataset Class Distribution")
plt.xticks(x, classes, rotation=20)
plt.legend()
plt.tight_layout()
plt.savefig("class_distribution.png", dpi=300)
plt.show()