import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Your confusion matrix
cm = np.array([
    [10, 5],
    [5, 12]
])

plt.figure(figsize=(5,4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["BAD", "GOOD"],
    yticklabels=["BAD", "GOOD"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("State Machine Confusion Matrix")
plt.tight_layout()

plt.savefig("state_machine_confusion_matrix.png", dpi=300)
plt.show()
