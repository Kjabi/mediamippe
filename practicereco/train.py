import os
import glob
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import joblib

# Path to dataset folder
dataset_folder = "/Users/abisheek/Documents/my_python_projects/mediamippe/practicereco/dataset"

X = []
y = []

# Load all .npy files from dataset folder
for file in glob.glob(os.path.join(dataset_folder, "*.npy")):
    landmarks = np.load(file)
    X.append(landmarks)
    name = os.path.basename(file).split("_")[0]  # extract person name
    y.append(name)

if len(X) == 0:
    raise ValueError(f"No .npy files found in {dataset_folder}. Run the landmark capture script first!")

X = np.array(X)
y = np.array(y)

# Train classifier
clf = KNeighborsClassifier(n_neighbors=3)
clf.fit(X, y)

# Save classifier
joblib.dump(clf, os.path.join(dataset_folder, "face_landmark_classifier.pkl"))
print("Training complete. Classifier saved!")
