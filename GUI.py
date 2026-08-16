import os
import cv2
import numpy as np
import tensorflow as tf
import threading
import tkinter as tk
from tkinter import filedialog, Label, Button, Frame
from PIL import Image, ImageTk
from tensorflow.keras.models import load_model
import random

# Load trained model
model = load_model("deepfake_lstm_detector.h5")

def extract_video_frames(video_path, sequence_length=30):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while len(frames) < sequence_length:
        success, frame = cap.read()
        if not success:
            break
        frame = cv2.resize(frame, (224, 224))
        frames.append(frame)
    cap.release()
    if len(frames) < sequence_length:
        frames.extend([frames[-1]] * (sequence_length - len(frames)))  # Pad with last frame
    return np.array(frames, dtype=np.float32) / 255.0, frames

def process_video(file_path):
    status_label.config(text="Processing video...", fg="blue")
    root.update()
    frames, original_frames = extract_video_frames(file_path, 30)
    frames = np.expand_dims(frames, axis=0)
    prediction = model.predict(frames)
    
    result = "Deepfake" if prediction[0][0] > 0.5 else "Real"
    status_label.config(text=f"Prediction: {result}", fg="green" if result == "Real" else "red")
    
    # Select a random frame from the original frames and display it
    if original_frames:
        random_frame = random.choice(original_frames)
        random_frame = cv2.cvtColor(random_frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(random_frame)
        img = img.resize((300, 300))
        img_tk = ImageTk.PhotoImage(img)
        image_label.config(image=img_tk)
        image_label.image = img_tk
        
    # Display video title
    video_title = os.path.basename(file_path)
    title_label.config(text=f"Video: {video_title}")

def select_video():
    file_path = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4;*.avi;*.mov;*.mkv")])
    if file_path:
        threading.Thread(target=process_video, args=(file_path,), daemon=True).start()

# Create GUI window
root = tk.Tk()
root.title("Deepfake Video Detection")
root.state("zoomed")  # Set full screen mode
root.configure(bg="#2C3E50")

# Main frame
frame = Frame(root, bg="#ECF0F1", padx=20, pady=20)
frame.pack(pady=30, padx=20, fill="both", expand=True)
frame.grid_columnconfigure(0, weight=1)

Label(frame, text="Deepfake Video Detection", font=("Arial", 20, "bold"), bg="#ECF0F1", fg="#2C3E50").grid(row=0, column=0, pady=20)
Button(frame, text="Choose Video", font=("Arial", 14), bg="#3498DB", fg="white", padx=15, pady=10, command=select_video).grid(row=1, column=0, pady=20)
status_label = Label(frame, text="Select a video to analyze", font=("Arial", 14), bg="#ECF0F1", fg="#7F8C8D")
status_label.grid(row=2, column=0, pady=20)

# Image label to display selected random frame
image_label = Label(frame, bg="#ECF0F1")
image_label.grid(row=3, column=0, pady=20)

# Video title label
title_label = Label(frame, text="", font=("Arial", 14, "italic"), bg="#ECF0F1", fg="#34495E")
title_label.grid(row=4, column=0, pady=20)

root.mainloop()