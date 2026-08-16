# Deepfake Video Detection using Deep Learning

This project implements a Deepfake video detection system using a hybrid deep learning model. It combines the **Xception** convolutional neural network (CNN) for spatial feature extraction and **Long Short-Term Memory (LSTM)** networks for temporal sequence analysis across video frames.

## Dataset
This project uses the **FaceForensics++** database. To train the model, you will need to download the dataset and organize the videos into respective `real` and `fake` directories.

## Features
* **Deep Learning Pipeline:** Utilizes a pre-trained Xception model (with ImageNet weights) wrapped in a `TimeDistributed` layer, followed by LSTM layers to capture spatial and temporal inconsistencies in deepfake videos.
* **Custom Data Generator:** Efficiently extracts and processes video frames in batches to handle large datasets without overwhelming system RAM.
* **Graphical User Interface (GUI):** A user-friendly desktop application built with `Tkinter` to easily upload and test individual videos.

## Requirements
Ensure you have Python 3.8+ installed. Install the required dependencies using pip:
```bash
pip install opencv-python numpy tensorflow scikit-learn matplotlib seaborn pillow
```
*(Note: `tkinter` is usually included with standard Python installations).*

## Usage

### 1. Training the Model
1. Download the FaceForensics++ database.
2. Update the `faceforensics_dir` path in the training script to point to your local dataset directory.
3. Run the training script to process the videos and train the model. 
4. Upon completion, the script will output evaluation metrics (Accuracy, Precision, Recall, F1 Score, and a Confusion Matrix) and save the trained weights as `deepfake_lstm_detector.h5`.

### 2. Running the GUI
1. Ensure the trained model file (`deepfake_lstm_detector.h5`) is located in the same directory as the GUI script.
2. Run the application:
   ```bash
   python GUI.py
   ```
3. Click on **Choose Video**, select a video file (`.mp4`, `.avi`, `.mov`, or `.mkv`), and the system will extract frames and display whether the video is **Real** or **Deepfake**.

## Project Files
* `Train_Model.py` / `Train_Model.ipynb`: The main script for data preparation, model compilation, training, and evaluation.
* `GUI.py`: The Tkinter-based desktop application.
* `deepfake_lstm_detector.h5`: The saved HDF5 model generated after training.
