import matplotlib.pyplot as plt
import numpy as np

classes = ["Acne", "Hairloss", "Nail Fungus", "Normal", "Skin Allergy"]

precision = [0.94, 1.00, 1.00, 0.96, 0.89]
recall = [0.94, 0.90, 0.97, 1.00, 0.96]
f1_score = [0.94, 0.95, 0.98, 0.98, 0.92]

x = np.arange(len(classes))
width = 0.25

plt.figure(figsize=(10, 6))
plt.bar(x - width, precision, width, label="Precision")
plt.bar(x, recall, width, label="Recall")
plt.bar(x + width, f1_score, width, label="F1-score")

plt.xlabel("Class")
plt.ylabel("Score")
plt.title("Model Performance per Class")
plt.xticks(x, classes, rotation=20)
plt.ylim(0, 1.1)
plt.legend()
plt.tight_layout()

plt.savefig("model_performance_graph.png", dpi=300)
plt.show()