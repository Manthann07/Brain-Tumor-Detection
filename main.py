
from flask import Flask, render_template, request, send_from_directory
from tensorflow.keras.models import load_model
from keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os
import tensorflow as tf

# Initialize Flask app
app = Flask(__name__)

# Load the trained model with custom objects and compile=False
try:
    model = load_model("models/model.h5", compile=False)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    # Try loading with custom objects
    try:
        model = load_model("models/model.h5", compile=False, custom_objects={'tf': tf})
        print("Model loaded with custom objects!")
    except Exception as e2:
        print(f"Error loading model with custom objects: {e2}")
        # Try loading weights only with correct VGG16 architecture
        try:
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import Input, Flatten, Dropout, Dense
            from tensorflow.keras.applications import VGG16
            from tensorflow.keras.optimizers import Adam
            
            # Recreate the exact model architecture from the notebook
            IMAGE_SIZE = 128
            base_model = VGG16(input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3), include_top=False, weights='imagenet')
            
            # Freeze all layers of the VGG16 base model
            for layer in base_model.layers:
                layer.trainable = False
            
            # Set the last few layers of the VGG16 base model to be trainable
            base_model.layers[-2].trainable = True
            base_model.layers[-3].trainable = True
            base_model.layers[-4].trainable = True
            
            # Build the final model
            model = Sequential()
            model.add(Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3)))  # Input layer
            model.add(base_model)  # Add VGG16 base model
            model.add(Flatten())  # Flatten the output of the base model
            model.add(Dropout(0.3))  # Dropout layer for regularization
            model.add(Dense(128, activation='relu'))  # Dense layer with ReLU activation
            model.add(Dropout(0.2))  # Dropout layer for regularization
            model.add(Dense(4, activation='softmax'))  # Output layer with softmax activation
            
            # Compile the model
            model.compile(optimizer=Adam(learning_rate=0.0001),
                          loss='sparse_categorical_crossentropy',
                          metrics=['sparse_categorical_accuracy'])
            
            # Try to load weights
            model.load_weights("models/model.h5")
            print("Model loaded from weights with VGG16 architecture!")
        except Exception as e3:
            print(f"Error loading model weights: {e3}")
            model = None


# Class labels - IMPORTANT: These must match the exact order from training
# Based on testing with sample images, the correct order is:
# Index 0: pituitary, Index 1: notumor, Index 2: meningioma, Index 3: glioma
class_labels = ['pituitary', 'notumor', 'meningioma', 'glioma']

# Define the uploads folder
UPLOAD_FOLDER = './uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Helper function to predict tumor type
def predict_tumor(image_path):
    if model is None:
        return "Model not loaded", 0.0
    
    IMAGE_SIZE = 128
    img = load_img(image_path, target_size=(IMAGE_SIZE, IMAGE_SIZE))
    img_array = img_to_array(img) / 255.0  # Normalize pixel values
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

    predictions = model.predict(img_array)
    predicted_class_index = np.argmax(predictions, axis=1)[0]
    confidence_score = np.max(predictions, axis=1)[0]
    
    # Debug: Print all prediction scores (remove this in production)
    # print(f"Debug - All prediction scores:")
    # for i, score in enumerate(predictions[0]):
    #     print(f"  {class_labels[i]}: {score*100:.2f}%")
    # print(f"Predicted class index: {predicted_class_index}")
    # print(f"Predicted class: {class_labels[predicted_class_index]}")

    if class_labels[predicted_class_index] == 'notumor':
        return "No Tumor", confidence_score
    else:
        return f"Tumor: {class_labels[predicted_class_index]}", confidence_score

# Route for the main page (index.html)
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Handle file upload
        file = request.files['file']
        if file:
            # Save the file
            file_location = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(file_location)

            # Predict the tumor
            result, confidence = predict_tumor(file_location)

            # Return result along with image path for display
            return render_template('index.html', result=result, confidence=f"{confidence*100:.2f}%", file_path=f'/uploads/{file.filename}')

    return render_template('index.html', result=None)

# Route to serve uploaded files
@app.route('/uploads/<filename>')
def get_uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=True)