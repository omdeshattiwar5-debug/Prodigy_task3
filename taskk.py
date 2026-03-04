# Import required libraries
import os
import cv2
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# Paths to training data
cat_dir = os.path.join('training_set', 'training_set', 'cats')
dog_dir = os.path.join('training_set', 'training_set', 'dogs')

# Helper function to load and preprocess images
def load_images_from_folder(folder, label, img_size=(32, 32), max_images=1000):
	images = []
	labels = []
	count = 0
	for filename in os.listdir(folder):
		if filename.endswith('.jpg'):
			img_path = os.path.join(folder, filename)
			img = cv2.imread(img_path)
			if img is not None:
				img = cv2.resize(img, img_size)
				img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
				images.append(img.flatten())
				labels.append(label)
				count += 1
				if count >= max_images:
					break
	return images, labels

# Load images
cat_images, cat_labels = load_images_from_folder(cat_dir, 0, max_images=1000)
dog_images, dog_labels = load_images_from_folder(dog_dir, 1, max_images=1000)

# Combine data
X = np.array(cat_images + dog_images)
y = np.array(cat_labels + dog_labels)

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train SVM classifier
clf = SVC(kernel='linear', random_state=42)
clf.fit(X_train, y_train)

# Predict and evaluate
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f'Accuracy: {acc * 100:.2f}%')
