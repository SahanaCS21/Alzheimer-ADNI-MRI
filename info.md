**Alzheimer's Disease Detection Using CNN & Transfer Learning (Detailed Explanation)**

## **1. Data Loading & Preprocessing**

### **1.1 Importing Required Libraries**
The script starts by importing essential Python libraries:
- `os` and `glob`: Used for file and directory handling.
- `matplotlib.pyplot`: For visualizing images and training metrics.
- `train_test_split` from `sklearn.model_selection`: Splits data into training and testing sets.
- `PIL.Image`: Handles image processing.
- `numpy`: Works with arrays and numerical computations.

### **1.2 Defining Dataset Paths and Classes**
The dataset is stored in the folder `Alzheimer_s Dataset/train`, where images are categorized into four classes:
- `MildDemented`
- `ModerateDemented`
- `NonDemented`
- `VeryMildDemented`

Each class name is mapped to a corresponding label, which is a numeric identifier (0 to 3).

### **1.3 Loading Image Paths and Labels**
- The script iterates through each class folder.
- Checks if the folder exists before proceeding.
- Reads images with extensions (`jpg`, `jpeg`, `png`).
- Appends image paths and labels to respective lists.
- Prints the number of files detected in each category.
- Ensures that at least one image is found before proceeding.

### **1.4 Splitting the Dataset**
- The dataset is split into 80% training and 20% testing.
- Uses `stratify=labels` to maintain class distribution.
- Prints the total number of training and testing images.

## **2. Dataset Preparation**

### **2.1 Normalizing Data and Encoding Labels**
- Converts lists to NumPy arrays for TensorFlow compatibility.
- One-hot encodes labels using `LabelBinarizer` from `sklearn.preprocessing`.

### **2.2 Defining an Image Preprocessing Function**
- Reads image files and decodes them as JPEG.
- Resizes them to `(224, 224)`.
- Normalizes pixel values to the range `[0, 1]`.

### **2.3 Creating TensorFlow Dataset Pipelines**
- Uses `tf.data.Dataset.from_tensor_slices` to handle image loading.
- Maps the preprocessing function to each image.
- Shuffles and batches the dataset using `AUTOTUNE` for performance optimization.

## **3. Model Architecture**

### **3.1 Implementing a CNN with Transfer Learning**
- Uses `InceptionV3` pretrained on ImageNet but removes the fully connected top layers.
- Adds custom CNN layers:
  - `Conv2D` layers with increasing filter sizes (32, 64, 128).
  - `MaxPooling2D` layers for downsampling.
  - `Flatten` layer to convert feature maps into a 1D vector.
  - `Dense(128, activation='relu')` to learn complex patterns.
  - `Dropout(0.5)` to prevent overfitting.
  - Final softmax layer for classification.

### **3.2 Compiling the Model**
- Optimizer: Adam with `learning_rate=0.0001`.
- Loss function: `categorical_crossentropy`.
- Metric: `accuracy`.

## **4. Training the Model**

### **4.1 Running the Training Process**
- Trains the model for 15 epochs.
- Uses `model.fit()` with training and validation datasets.
- Prints accuracy and loss for each epoch.

### **4.2 Observing Model Improvement**
- Accuracy improves progressively from 46.7% to 96.49%.
- Loss decreases over time, indicating better optimization.
- Validation accuracy reaches 96.49%, showing strong generalization.

## **5. Evaluating the Model**

### **5.1 Calculating Accuracy and Loss on Test Set**
- Uses `model.evaluate(test_dataset)`.
- Prints final test accuracy and loss.

### **5.2 Plotting Accuracy and Loss Curves**
- Plots training vs. validation accuracy.
- Plots training vs. validation loss.
- Helps visualize model performance and identify overfitting.

### **5.3 Generating a Classification Report**
- Uses `classification_report()` from `sklearn.metrics`.
- Computes precision, recall, and F1-score for each class.
- Weighted average accuracy is 96%.

### **5.4 Confusion Matrix**
- Displays true vs. predicted labels using `seaborn.heatmap`.
- Shows the distribution of correct and incorrect classifications.

## **6. Testing on a Single Image**

### **6.1 Loading and Preprocessing a New Image**
- Reads a test image from the dataset.
- Preprocesses it using the earlier defined function.
- Expands dimensions to fit the model input.

### **6.2 Making Predictions**
- Uses `model.predict()` on the preprocessed image.
- Converts one-hot encoded prediction back to class labels.

### **6.3 Displaying the Prediction**
- Uses `matplotlib.pyplot` to show the test image.
- Displays the predicted class label.

## **7. Saving and Using the Model**

### **7.1 Saving the Trained Model**
- Saves the model in HDF5 format (`.h5` file).
- A warning suggests using the newer `.keras` format.

### **7.2 Loading the Model for Future Use**
- The model can be reloaded with `load_model()`.
- Allows future predictions without retraining.

## **8. Key Takeaways**

1. **Efficient Data Handling**: The script efficiently loads images, labels, and manages dataset structure.
2. **Robust Preprocessing**: Implements resizing, normalization, and one-hot encoding for classification.
3. **Well-Designed CNN**: Uses both transfer learning (InceptionV3) and custom CNN layers.
4. **Effective Training**: Shows progressive improvement in accuracy and loss over epochs.
5. **Comprehensive Evaluation**: Provides insights via classification reports, confusion matrices, and accuracy/loss plots.
6. **Single Image Prediction**: Demonstrates practical inference capabilities.
7. **Model Persistence**: Saves and reloads the trained model for future use.

## **Conclusion**
This project successfully implements a deep learning approach for Alzheimer's disease classification using brain MRI scans. By leveraging CNNs and transfer learning, the model achieves high accuracy, making it a promising tool for medical image analysis.


app.py

**Alzheimer's Disease Prediction Using Streamlit and Deep Learning**

## **1. Overview**
This Streamlit-based web application allows users to upload an MRI scan for detecting Alzheimer's disease using a deep learning model. The model classifies images into four categories: **Mild Dementia, Moderate Dementia, Non-Demented, and Very Mild Dementia**. It includes a user authentication system and visualization tools for performance evaluation.

## **2. Application Interface**
The application is built using **Streamlit**, providing an intuitive UI with various sections:

### **2.1 Cover Page & Sidebar Styling**
- Displays a cover image (`Coverpage.png`).
- Customizes the sidebar background color.
- Provides a title and markdown description explaining the app's purpose.

### **2.2 Features Section**
- Lists key functionalities such as real-time MRI scan processing, deep learning-based classification, performance metrics visualization, and future enhancements like Explainable AI.

### **2.3 Sidebar User Instructions & Disclaimer**
- Provides step-by-step guidance on uploading MRI scans.
- Displays a disclaimer stating that the AI model is for research and educational purposes only and not a substitute for medical diagnosis.

## **3. User Authentication System**
The application includes a **user authentication system** with a SQLite database (`users.db`) for storing user details.

### **3.1 Database Initialization**
- Creates a `users` table with fields: `name`, `age`, `gender`, `place`, `doctor`, and `password`.
- Ensures the table exists before inserting records.

### **3.2 Registration Page**
- Users provide **name, age, gender, place, doctor's name, and password**.
- If all fields are filled, the data is inserted into the database.
- Prevents duplicate usernames.

### **3.3 Login Page**
- Users enter their **name and password** to log in.
- If credentials match a database record, authentication is successful.
- Displays a personalized welcome message.

## **4. Image Classification Workflow**

### **4.1 Model Initialization**
- The deep learning model (`alzheimers_detection_model.h5`) is loaded.
- Ensures the model file exists before proceeding.

### **4.2 Image Preprocessing**
- Resizes images to `224x224`.
- Converts them to **numpy arrays**.
- Normalizes pixel values to the range `[0,1]`.
- Expands dimensions to match model input shape.

### **4.3 Making Predictions**
- Uses the **InceptionV3-based hybrid CNN model** to predict the image category.
- Extracts the predicted class label and confidence score.
- Displays the results to the user.

## **5. Results & Interpretation**

### **5.1 Displaying the Prediction**
- The uploaded MRI scan is displayed with its predicted label.
- Shows the **confidence percentage** of the prediction.

### **5.2 Class Descriptions**
- Provides a detailed explanation of each class:
  - **Mild Dementia:** Early-stage memory loss.
  - **Moderate Dementia:** Significant decline in cognitive abilities.
  - **Non-Demented:** No signs of cognitive decline.
  - **Very Mild Dementia:** Slight forgetfulness, often mistaken for normal aging.

## **6. Model Performance Evaluation**

### **6.1 Displaying Performance Metrics**
- Users can view **accuracy, loss, and classification reports**.
- Training results:
  - **Training Accuracy:** 97.23%
  - **Test Accuracy:** 96.49%
  - **Test Loss:** 0.1111

### **6.2 Viewing Plots**
- If the **Plots directory** exists, it displays performance graphs.
- If no plots are found, an error message is displayed.

## **7. Conclusion**
This application provides an AI-powered approach for detecting Alzheimer's from MRI scans. The model achieves **high accuracy** and supports real-time predictions, making it a valuable tool for research and education in medical image analysis.

