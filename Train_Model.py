import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import Xception
from tensorflow.keras.layers import LSTM, TimeDistributed, Dense, Dropout, Flatten, GlobalAveragePooling2D
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import Sequence
from tensorflow.keras.models import load_model
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns

# Paths to dataset
faceforensics_dir = r" #Paste your dataset path here "
img_size = (224, 224)
sequence_length = 30
batch_size = 8

# Function to extract frames from a video
def extract_video_frames(video_path, sequence_length=30):
    cap = cv2.VideoCapture(video_path)
    frames = []
    
    while len(frames) < sequence_length:
        success, frame = cap.read()
        if not success:
            break
        frame = cv2.resize(frame, img_size)
        frames.append(frame)
    cap.release()
    
    if len(frames) < sequence_length:
        frames.extend([frames[-1]] * (sequence_length - len(frames))) # Pad with last frame
        
    return np.array(frames, dtype=np.float32) / 255.0

# Custom data generator class
class VideoDataGenerator(Sequence):
    def __init__(self, video_paths, labels, batch_size, sequence_length, shuffle=True):
        self.video_paths = video_paths
        self.labels = labels
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.shuffle = shuffle
        self.on_epoch_end()

    def __len__(self):
        return int(np.floor(len(self.video_paths) / self.batch_size))

    def __getitem__(self, index):
        batch_video_paths = self.video_paths[index * self.batch_size:(index + 1) * self.batch_size]
        batch_labels = self.labels[index * self.batch_size:(index + 1) * self.batch_size]
        X, y = self.__data_generation(batch_video_paths, batch_labels)
        return X, y

    def __data_generation(self, batch_video_paths, batch_labels):
        X = np.zeros((self.batch_size, self.sequence_length, img_size[0], img_size[1], 3), dtype=np.float32)
        y = np.zeros((self.batch_size,), dtype=np.float32)
        
        for i, video_path in enumerate(batch_video_paths):
            X[i] = extract_video_frames(video_path, self.sequence_length)
            y[i] = batch_labels[i]
            
        return X, y

    def on_epoch_end(self):
        if self.shuffle:
            temp = list(zip(self.video_paths, self.labels))
            np.random.shuffle(temp)
            self.video_paths, self.labels = zip(*temp)

# Get video file paths and labels
def get_video_paths_and_labels(main_dir, label):
    video_paths = []
    labels = []
    for video in os.listdir(main_dir):
        if video.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
            video_paths.append(os.path.join(main_dir, video))
            labels.append(label)
    return video_paths, labels

# Load video file paths
real_video_paths, real_labels = get_video_paths_and_labels(os.path.join(faceforensics_dir, "real_1"), 0)
fake_video_paths, fake_labels = get_video_paths_and_labels(os.path.join(faceforensics_dir, "fake"), 1)

# Combine datasets
video_paths = real_video_paths + fake_video_paths
labels = real_labels + fake_labels

# Split dataset
train_paths, test_paths, train_labels, test_labels = train_test_split(video_paths, labels, test_size=0.2, random_state=42)

# Create data generators
train_generator = VideoDataGenerator(train_paths, train_labels, batch_size, sequence_length)
test_generator = VideoDataGenerator(test_paths, test_labels, batch_size, sequence_length)

# Define LSTM-based model
def create_lstm_model():
    base_model = Xception(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False
    
    model = Sequential([
        TimeDistributed(base_model, input_shape=(sequence_length, 224, 224, 3)),
        TimeDistributed(GlobalAveragePooling2D()),
        LSTM(256, return_sequences=True),
        LSTM(128),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    return model

# Initialize and compile model
model = create_lstm_model()
model.compile(optimizer=Adam(learning_rate=0.0001), loss='binary_crossentropy', metrics=['accuracy'])

# Train model
history = model.fit(train_generator, epochs=5, validation_data=test_generator)

# Save model
model.save("deepfake_lstm_detector.h5")

# Load trained model
model = load_model("deepfake_lstm_detector.h5")

# Evaluate model
y_true = []
y_pred = []

for i in range(len(test_generator)):
    X_batch, y_batch = test_generator[i]
    predictions = model.predict(X_batch)
    y_true.extend(y_batch)
    y_pred.extend(predictions.round())

# Convert lists to numpy arrays
y_true = np.array(y_true)
y_pred = np.array(y_pred)

# Calculate evaluation metrics
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")

# Confusion Matrix
conf_matrix = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()