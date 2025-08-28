import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier

# Helper function to plot gallery
def plot_gallery(images, titles, h, w, n_row=3, n_col=4):
    plt.figure(figsize=(1.8 * n_col, 2.4 * n_row))
    plt.subplots_adjust(bottom=0, left=.01, right=.99, top=.90, hspace=.35)
    for i in range(n_row * n_col):
        plt.subplot(n_row, n_col, i + 1)
        plt.imshow(images[i].reshape((h, w)), cmap=plt.cm.gray)
        plt.title(titles[i], size=12)
        plt.xticks(())
        plt.yticks(())

# Load dataset
dir_name = "dataset/faces/"  # Update this if your dataset is elsewhere
X, y = [], []
target_names = []
person_id = 0
h, w = 300, 300
n_samples = 0
class_names = []

for person_name in os.listdir(dir_name):
    dir_path = os.path.join(dir_name, person_name)
    class_names.append(person_name)
    for image_name in os.listdir(dir_path):
        image_path = os.path.join(dir_path, image_name)
        img = cv2.imread(image_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (h, w))
        v = resized.flatten()
        X.append(v)
        y.append(person_id)
        target_names.append(person_name)
        n_samples += 1
    person_id += 1

# Convert to NumPy arrays
X = np.array(X)
y = np.array(y)
target_names = np.array(target_names)
n_features = X.shape[1]
n_classes = len(set(y))

print(f"Number of samples: {n_samples}")
print(f"Total dataset size:\n n_samples: {n_samples}\n n_features: {n_features}\n n_classes: {n_classes}")

# Split into training and testing set
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# Apply PCA
n_components = 150
print(f"Extracting the top {n_components} eigenfaces from {X_train.shape[0]} faces")
pca = PCA(n_components=n_components, svd_solver='randomized', whiten=True).fit(X_train)
eigenfaces = pca.components_.reshape((n_components, h, w))

# Plot eigenfaces
eigenface_titles = [f"eigenface {i}" for i in range(eigenfaces.shape[0])]
plot_gallery(eigenfaces, eigenface_titles, h, w)
plt.show()

# Project the input data on the eigenfaces
X_train_pca = pca.transform(X_train)
X_test_pca = pca.transform(X_test)

# Apply LDA (Fisherfaces)
lda = LinearDiscriminantAnalysis()
lda.fit(X_train_pca, y_train)
X_train_lda = lda.transform(X_train_pca)
X_test_lda = lda.transform(X_test_pca)

# Train with Multi-layer Perceptron (MLP)
clf = MLPClassifier(random_state=1, hidden_layer_sizes=(10, 10), max_iter=1000, verbose=True)
clf.fit(X_train_lda, y_train)
model_info = [coef.shape for coef in clf.coefs_]
print("Model Weights:", model_info)

# Prediction
y_pred = []
y_prob = []
for test_face in X_test_lda:
    prob = clf.predict_proba([test_face])[0]
    class_id = np.argmax(prob)
    y_pred.append(class_id)
    y_prob.append(np.max(prob))

y_pred = np.array(y_pred)

# Show prediction results
prediction_titles = []
true_positive = 0
for i in range(len(y_pred)):
    true_name = class_names[y_test[i]]
    pred_name = class_names[y_pred[i]]
    result = f"Prediction: {pred_name} | Prob: {str(y_prob[i])[:5]} | True: {true_name}"
    prediction_titles.append(result)
    if true_name == pred_name:
        true_positive += 1

print("\nSample Predictions:")
for title in prediction_titles[:10]:
    print(title)

accuracy = true_positive / len(y_test) * 100
print(f"\nAccuracy: {accuracy:.2f}%")
