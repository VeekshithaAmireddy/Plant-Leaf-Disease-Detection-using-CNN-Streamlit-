# Plant disease detection with a CNN

A convolutional network that classifies leaf photos into 38 plant disease classes (apple scab, tomato late blight, grape black rot and so on, plus healthy leaves), and a Streamlit app for uploading a photo and getting the class name.

## Data

The New Plant Diseases Dataset from Kaggle (`vipoooool/new-plant-diseases-dataset`), downloaded in the notebook with `kagglehub`. The train folder gives 63,282 images after holding out 10% for validation, and the valid folder (17,572 images) is the test set. Images are resized to 224x224.

## What the notebook does

- Loads the images with `ImageDataGenerator`, with rotation and flips on the training set and rescaling only on validation and test.
- Builds a CNN from scratch: four convolution layers (32, 64, 128 and 256 filters, kernel sizes 7, 5, 3 and 3), max pooling after the first three, then dense layers of 128 and 64 and a 38-way softmax. About 26 million parameters.
- Trains for 5 epochs with early stopping, checkpointing and learning rate reduction on validation loss.
- Test results: 92.7% accuracy, 93.7% precision, 91.8% recall.

## Running the app

The app needs the trained model. The notebook saves it as `cnn_model.keras`, so save it as `plant_disease_cnn_model.keras` or change the filename in `app.py`.

```
pip install streamlit tensorflow numpy opencv-python pillow
streamlit run "app (3).py"
```

## Files

- `Plant_Disease_Detection.ipynb`: training notebook
- `app (3).py`: Streamlit app
- `Project Report.pdf`: written report
- `Disease.png`, `detection.png`: screenshots of the app

This was a group project. I worked on it with Nitish Raj Vinnakota.
