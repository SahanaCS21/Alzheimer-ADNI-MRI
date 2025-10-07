# # import streamlit as st
# # import numpy as np
# # import tensorflow as tf
# # from tensorflow.keras.preprocessing.image import load_img, img_to_array
# # import os
# # import sqlite3
# # import matplotlib.pyplot as plt
# # st.image("Coverpage.png")
# # st.markdown(
# #         f"""
# #         <style>
# #         [data-testid="stSidebar"] {{
# #             background-color: {"#5683b3"};
# #             color: {"#FFFFFF"};
# #         }}
# #         </style>
# #         """,
# #         unsafe_allow_html=True
# # )
# # st.title("Multi-Stage Hybrid Deep Learning Approach for Alzheimer's Disease Prediction Using InceptionV3 and Custom Networks")
# #
# # st.markdown("""
# # # 🧠 Alzheimer's Detection System Using Deep Learning
# #
# # ## **Introduction**
# # Alzheimer's disease is a progressive neurological disorder that affects memory and cognitive functions. Early detection is crucial for better patient care and treatment. This **AI-powered Alzheimer's detection system** utilizes a deep learning model to classify brain scans into four categories:
# #
# # - **Mild Dementia**
# # - **Moderate Dementia**
# # - **Non-Demented**
# # - **Very Mild Dementia**
# #
# # The model is built using **InceptionV3-based hybrid CNN architecture** and trained on a labeled dataset of MRI images.
# #
# # ---
# #
# # ## **🔬 Features**
# # ✔ **Deep Learning Model:** Uses a **Hybrid CNN-InceptionV3** model trained on MRI images.
# # ✔ **Four-Class Classification:** Detects **Mild Dementia, Moderate Dementia, Non-Demented, and Very Mild Dementia** cases.
# # ✔ **Real-Time Image Processing:** Upload an MRI scan and get instant results.
# # ✔ **Performance Metrics:** Displays **accuracy, loss curves, classification report, and confusion matrix** for model evaluation.
# # ✔ **User-Friendly Interface:** Built using **Streamlit** for an intuitive and easy-to-use web experience.
# #
# # ---
# #
# # ## **📊 Model Performance**
# # - **Accuracy Achieved:** ~82% on validation data
# # - **Evaluation Metrics:** Loss, Accuracy, Classification Report, and Confusion Matrix
# # - **Training Epochs:** 15 epochs with **Adam optimizer and categorical cross-entropy loss**
# #
# # **Confusion Matrix & Model Performance graphs are displayed for better interpretability.**
# #
# # ---
# #
# # ## **📁 How It Works**
# # 1️⃣ **Upload an MRI scan** in JPG or PNG format.
# # 2️⃣ **AI Model processes** the image and classifies it.
# # 3️⃣ **Prediction is displayed** along with a confidence score.
# # 4️⃣ **Performance metrics** can be viewed in the dashboard.
# #
# # ---
# #
# # ## **💡 Future Enhancements**
# #  Integrating Explainable AI (XAI) for **model interpretability**
# #  Adding **Grad-CAM visualization** to highlight affected regions in MRI scans
# #  Deploying the model on **cloud platforms** for wider accessibility
# #
# #  **Get started by uploading an MRI scan on the sidebar!**
# # """)
# #
# # st.sidebar.markdown("""
# # # 🏥 **Alzheimer's Detection System**
# # Welcome to the **Alzheimer's Detection AI System**, where you can upload an **MRI scan** to detect potential signs of dementia.
# #
# # ---
# #
# # ### 📌 **Instructions**
# # 1️⃣ Click on **Browse files** to upload an MRI scan.
# # 2️⃣ AI will process the image and classify it into one of four categories:
# #    - **Mild Dementia**
# #    - **Moderate Dementia**
# #    - **Non-Demented**
# #    - **Very Mild Dementia**
# # 3️⃣ Prediction results will be displayed instantly.
# #
# #
# # ---
# #
# # ### ⚠ **Disclaimer**
# # This AI model is intended **for research and educational purposes only**. It is **not a substitute for medical diagnosis**. Always consult a **healthcare professional** for medical advice.
# #
# # """)
# #
# #
# # # Define Constants
# # IMG_HEIGHT, IMG_WIDTH = 224, 224
# # CLASSES = ["MildDemented", "ModerateDemented", "NonDemented", "VeryMildDemented"]
# # PLOTS_DIR = "Plots"
# #
# # # Initialize Database
# # conn = sqlite3.connect("users.db", check_same_thread=False)
# # c = conn.cursor()
# # c.execute(
# #     '''CREATE TABLE IF NOT EXISTS users (name TEXT PRIMARY KEY, age INTEGER, gender TEXT, place TEXT, doctor TEXT, password TEXT)''')
# # conn.commit()
# #
# # # User Authentication
# # if 'logged_in' not in st.session_state:
# #     st.session_state.logged_in = False
# #
# #
# # def register_page():
# #     st.title("📝 User Registration")
# #     username = st.text_input("Enter your Name")
# #     password = st.text_input("Enter your Password", type='password')
# #     age = st.number_input("Enter your Age", min_value=1, max_value=120, step=1)
# #     gender = st.selectbox("Select Gender", ["Male", "Female", "Other"])
# #     place = st.text_input("Enter your Place")
# #     doctor_name = st.text_input("Enter your Regular Doctor's Name")
# #
# #     if st.button("Register"):
# #         if username and password and age and gender and place and doctor_name:
# #             try:
# #                 c.execute("INSERT INTO users (name, age, gender, place, doctor, password) VALUES (?, ?, ?, ?, ?, ?)",
# #                           (username, age, gender, place, doctor_name, password))
# #                 conn.commit()
# #                 st.success("Registration successful! Please proceed to login.")
# #             except sqlite3.IntegrityError:
# #                 st.error("Username already exists. Please choose a different one.")
# #         else:
# #             st.error("Please fill in all fields to proceed.")
# #
# #
# # def login_page():
# #     st.title("🔑 User Login")
# #     username = st.text_input("Enter your Name")
# #     password = st.text_input("Enter your Password", type='password')
# #
# #     if st.button("Login"):
# #         c.execute("SELECT * FROM users WHERE name=? AND password=?", (username, password))
# #         user = c.fetchone()
# #         if user:
# #             st.session_state.logged_in = True
# #             st.session_state.user_info = {
# #                 "name": user[0],
# #                 "age": user[1],
# #                 "gender": user[2],
# #                 "place": user[3],
# #                 "doctor": user[4]
# #             }
# #             st.success(f"Welcome {username}! You are now logged in.")
# #         else:
# #             st.error("Invalid username or password. Please try again.")
# #
# #
# # # Choose between Login and Registration
# # option = st.sidebar.radio("Select Option", ["Login", "Register"])
# # if option == "Register":
# #     register_page()
# #     st.stop()
# # else:
# #     if not st.session_state.logged_in:
# #         login_page()
# #         st.stop()
# #
# # st.markdown(
# #     f"Welcome, **{st.session_state.user_info['name']}**! Upload an MRI scan to detect the stage of Alzheimer's Disease.")
# #
# # MODEL_PATH = "Final_alzheimers_detection_model.h5"
# # if not os.path.exists(MODEL_PATH):
# #     st.error(f"Model file '{MODEL_PATH}' not found! Please check the path.")
# #     st.stop()
# #
# # model = tf.keras.models.load_model(MODEL_PATH)
# #
# #
# # def preprocess_image(image):
# #     image = image.resize((IMG_HEIGHT, IMG_WIDTH))
# #     image = img_to_array(image) / 255.0  # Normalize
# #     image = np.expand_dims(image, axis=0)  # Add batch dimension
# #     return image
# #
# #
# # def predict_image(image):
# #     image = preprocess_image(image)
# #     prediction = model.predict(image)
# #     predicted_class = np.argmax(prediction)
# #     pred_label = CLASSES[predicted_class]
# #     confidence = prediction[0][predicted_class] * 100
# #     return pred_label, confidence
# #
# #
# # uploaded_file = st.file_uploader("Upload an MRI Scan Image", type=["jpg", "png", "jpeg"])
# # if uploaded_files:
# #     if len(uploaded_files) > 4:
# #         st.warning("⚠️ You can upload up to **4 images only**. Please remove extra files and try again.")
# #     else:
# #         for idx, uploaded_file in enumerate(uploaded_files):
# #             st.subheader(f"📌 MRI Scan {idx + 1}")
# #
# #             image = load_img(uploaded_file)
# #             st.image(image, caption="Uploaded Image", use_column_width=True)
# #
# #             with st.spinner("Analyzing Image..."):
# #                 pred_label, confidence = predict_image(image)
# #
# #             st.success(f"**Predicted Class:** {pred_label} ({confidence:.2f}%)")
# #             st.write(CLASS_DESCRIPTIONS[pred_label])  # Display the corresponding Alzheimer's description
# #
# # # if uploaded_file is not None:
# # #     image = load_img(uploaded_file)
# # #     st.image(image, caption="Uploaded Image", use_column_width=True)
# # #
# # #     with st.spinner("Analyzing Image..."):
# # #         pred_label, confidence = predict_image(image)
# # #
# # #     st.success(f"**Predicted Class:** {pred_label} ({confidence:.2f}%)")
# # #
# # #     CLASS_DESCRIPTIONS = {
# # #         "MildDemented": "Mild Dementia is the earliest stage of cognitive impairment in Alzheimer's disease, characterized by subtle memory loss and difficulty concentrating. Individuals may experience occasional forgetfulness, challenges in problem-solving, and mild confusion with time or location. However, these symptoms do not severely impact daily activities. Social engagement and cognitive exercises can help maintain mental function. Mild Dementia can progress over time, making early detection crucial for effective intervention. Lifestyle modifications, such as a balanced diet, regular physical activity, and mental stimulation, may help slow its progression. Consulting a healthcare professional for evaluation and monitoring is highly recommended.",
# # #         "ModerateDemented": "Moderate Dementia marks a significant decline in cognitive abilities, affecting memory, thinking, and reasoning skills. People at this stage struggle with recognizing familiar faces, recalling personal history, and performing complex tasks independently. They may also exhibit mood swings, confusion, and difficulty following conversations. Behavioral changes such as agitation, restlessness, or withdrawal from social activities become more evident. Individuals require increased supervision and assistance with daily tasks. Medical guidance, structured routines, and cognitive therapies can help manage symptoms. Caregivers play a crucial role in providing emotional and physical support to improve the quality of life for those affected.",
# # #         "NonDemented": "A Non-Demented individual does not show signs of cognitive decline and maintains normal memory, problem-solving, and reasoning abilities. They can perform daily activities without impairment and exhibit no significant behavioral or neurological changes. Maintaining a healthy lifestyle, including a balanced diet, physical exercise, and regular mental stimulation, is essential to preserving brain function. Regular medical checkups and cognitive assessments can help monitor any potential changes over time. While aging naturally affects memory, a sharp and active mind can be sustained with continuous learning, engaging in social interactions, and adopting stress-management techniques to promote long-term cognitive well-being.",
# # #         "VeryMildDemented": "Very Mild Dementia is an early indication of Alzheimer's disease, where individuals may experience occasional memory lapses or difficulty recalling recent events. Symptoms are subtle and often dismissed as normal aging-related forgetfulness. However, minor cognitive changes, such as misplacing objects, struggling to find words, or slight delays in processing information, may be noticeable. These changes do not significantly impact daily activities but may gradually progress over time. Early diagnosis and intervention can help slow cognitive decline. Engaging in mentally stimulating activities, maintaining a nutritious diet, and regular physical exercise can contribute to brain health and overall well-being."
# # #     }
# # #
# # #     st.subheader("📝About Alzheimer disease")
# # #     st.write(CLASS_DESCRIPTIONS[pred_label])
# #
# #     # Display images from Plots directory
# #
# #
# #     if st.button("📂 View Plots"):
# #         st.markdown("""
# #         ### Model Performance Summary
# #
# #         - **Training Accuracy:** 95.17%
# #         - **Training Loss:** 0.1318
# #         - **Test Accuracy:** 95%
# #         - **Test Loss:** 0.1398
# #
# #         **Overall Accuracy:** 95%
# #
# #         """)
# #
# #         if os.path.exists(PLOTS_DIR):
# #             image_files = [f for f in os.listdir(PLOTS_DIR) if f.endswith((".png", ".jpg", ".jpeg"))]
# #             if image_files:
# #                 for image_file in image_files:
# #                     image_path = os.path.join(PLOTS_DIR, image_file)
# #                     st.image(image_path, caption=image_file, use_column_width=True)
# #             else:
# #                 st.warning("No images found in the Plots directory.")
# #         else:
# #             st.error("Plots directory not found.")
# #
# #
# #
# import streamlit as st
# import numpy as np
# import tensorflow as tf
# from tensorflow.keras.preprocessing.image import load_img, img_to_array
# import os
# import sqlite3
#
# # Set Page Title and Sidebar Design
# st.image("Coverpage.png")
# st.markdown(
#     """
#     <style>
#     [data-testid="stSidebar"] {
#         background-color: #5683b3;
#         color: #FFFFFF;
#     }
#     </style>
#     """,
#     unsafe_allow_html=True
# )
#
# st.title("Multi-Stage Hybrid Deep Learning Approach for Alzheimer's Disease Prediction")
#
# st.markdown("""
# # 🧠 Alzheimer's Detection System Using Deep Learning
# This **AI-powered Alzheimer's detection system** classifies brain MRI scans into four categories:
#
# - **Mild Dementia**
# - **Moderate Dementia**
# - **Non-Demented**
# - **Very Mild Dementia**
# """)
#
# st.sidebar.markdown("""
# # 🏥 **Alzheimer's Detection System**
# Upload an **MRI scan** to detect potential signs of dementia.
#
# ### 📌 **Instructions**
# 1️⃣ Click **Browse files** to upload MRI scans.
# 2️⃣ AI processes the images and classifies them into one of four categories.
# 3️⃣ Prediction results are displayed instantly.
#
# ---
# ⚠ **Disclaimer**
# This AI model is intended **for research and educational purposes only**.
# It is **not a substitute for medical diagnosis**.
# Always consult a **healthcare professional** for medical advice.
# """)
#
# # Define Constants
# IMG_HEIGHT, IMG_WIDTH = 224, 224
# CLASSES = ["MildDemented", "ModerateDemented", "NonDemented", "VeryMildDemented"]
# MODEL_PATH = "Final_alzheimers_detection_model.h5"
#
# # Load the Model
# if not os.path.exists(MODEL_PATH):
#     st.error(f"Model file '{MODEL_PATH}' not found! Please check the path.")
#     st.stop()
#
# model = tf.keras.models.load_model(MODEL_PATH)
#
# # Image Preprocessing Function
# def preprocess_image(image):
#     image = image.resize((IMG_HEIGHT, IMG_WIDTH))
#     image = img_to_array(image) / 255.0  # Normalize
#     image = np.expand_dims(image, axis=0)  # Add batch dimension
#     return image
#
# # Prediction Function
# def predict_image(image):
#     image = preprocess_image(image)
#     prediction = model.predict(image)
#     predicted_class = np.argmax(prediction)
#     pred_label = CLASSES[predicted_class]
#     confidence = prediction[0][predicted_class] * 100
#     return pred_label, confidence
#
# # Descriptions of Alzheimer's Disease Stages
# CLASS_DESCRIPTIONS = {
#     "MildDemented": "Mild Dementia is the earliest stage of Alzheimer's disease, characterized by subtle memory loss and difficulty concentrating...",
#     "ModerateDemented": "Moderate Dementia marks a significant decline in cognitive abilities, affecting memory, thinking, and reasoning skills...",
#     "NonDemented": "A Non-Demented individual does not show signs of cognitive decline and maintains normal memory and reasoning abilities...",
#     "VeryMildDemented": "Very Mild Dementia is an early indication of Alzheimer's, where individuals experience occasional memory lapses or difficulty recalling recent events..."
# }
#
# # File Uploader (Supports up to 4 Files)
# uploaded_files = st.file_uploader("Upload up to 4 MRI Scan Images", type=["jpg", "png", "jpeg"], accept_multiple_files=True)
#
# # Process Each Uploaded Image
# if uploaded_files:
#     if len(uploaded_files) > 4:
#         st.warning("⚠️ You can upload up to **4 images only**. Please remove extra files and try again.")
#     else:
#         for idx, uploaded_file in enumerate(uploaded_files):
#             st.subheader(f"📌 MRI Scan {idx + 1}")
#
#             # Load Image
#             image = load_img(uploaded_file)
#             st.image(image, caption="Uploaded Image", use_column_width=True)
#
#             # Predict
#             with st.spinner("Analyzing Image..."):
#                 pred_label, confidence = predict_image(image)
#
#             # Display Results
#             st.success(f"**Predicted Class:** {pred_label} ({confidence:.2f}%)")
#             st.write(CLASS_DESCRIPTIONS[pred_label])  # Display description
import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import os
import sqlite3

# Set Page Title and Sidebar Design
st.image("Coverpage.png")
st.markdown(
    """
    <style>
    [data-testid="stSidebar"] {
        background-color: #5683b3;
        color: #FFFFFF;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("Multi-Stage Hybrid Deep Learning Approach for Alzheimer's Disease Prediction")

st.markdown("""
# 🧠 Alzheimer's Detection System Using Deep Learning
This **AI-powered Alzheimer's detection system** classifies brain MRI scans into four categories:

- **Mild Dementia**
- **Moderate Dementia**
- **Non-Demented**
- **Very Mild Dementia**
""")

st.sidebar.markdown("""
# 🏥 **Alzheimer's Detection System**
Upload an **MRI scan** to detect potential signs of dementia.

### 📌 **Instructions**
1️⃣ Click **Browse files** to upload MRI scans.  
2️⃣ AI processes the images and classifies them into one of four categories.  
3️⃣ Prediction results are displayed instantly.

---
⚠ **Disclaimer**  
This AI model is intended **for research and educational purposes only**.  
It is **not a substitute for medical diagnosis**.  
Always consult a **healthcare professional** for medical advice.
""")

# Define Constants
IMG_HEIGHT, IMG_WIDTH = 224, 224
CLASSES = ["MildDemented", "ModerateDemented", "NonDemented", "VeryMildDemented"]
MODEL_PATH = "Final_alzheimers_detection_model.h5"

# Load the Model
if not os.path.exists(MODEL_PATH):
    st.error(f"Model file '{MODEL_PATH}' not found! Please check the path.")
    st.stop()

model = tf.keras.models.load_model(MODEL_PATH)

# Image Preprocessing Function
def preprocess_image(image):
    image = image.resize((IMG_HEIGHT, IMG_WIDTH))
    image = img_to_array(image) / 255.0  # Normalize
    image = np.expand_dims(image, axis=0)  # Add batch dimension
    return image

# Prediction Function
def predict_image(image):
    image = preprocess_image(image)
    prediction = model.predict(image)
    predicted_class = np.argmax(prediction)
    pred_label = CLASSES[predicted_class]
    confidence = prediction[0][predicted_class] * 100
    return pred_label, confidence

# Descriptions of Alzheimer's Disease Stages
CLASS_DESCRIPTIONS = {
    "MildDemented": "Mild Dementia is the earliest stage of Alzheimer's disease, characterized by subtle memory loss and difficulty concentrating...",
    "ModerateDemented": "Moderate Dementia marks a significant decline in cognitive abilities, affecting memory, thinking, and reasoning skills...",
    "NonDemented": "A Non-Demented individual does not show signs of cognitive decline and maintains normal memory and reasoning abilities...",
    "VeryMildDemented": "Very Mild Dementia is an early indication of Alzheimer's, where individuals experience occasional memory lapses or difficulty recalling recent events..."
}

# File Uploader (Supports up to 4 Files)
uploaded_files = st.file_uploader("Upload up to 4 MRI Scan Images", type=["jpg", "png", "jpeg"], accept_multiple_files=True)

# Process and Display Uploaded Images in a Single Row
if uploaded_files:
    if len(uploaded_files) > 4:
        st.warning("⚠️ You can upload up to **4 images only**. Please remove extra files and try again.")
    else:
        cols = st.columns(len(uploaded_files))

        for idx, uploaded_file in enumerate(uploaded_files):
            with cols[idx]:
                st.subheader(f"📌 MRI Scan {idx + 1}")

                image = load_img(uploaded_file)
                st.image(image, caption="Uploaded Image", use_column_width=True)

                with st.spinner("Analyzing Image..."):
                    pred_label, confidence = predict_image(image)

                st.success(f"**Predicted Class:** {pred_label} ({confidence:.2f}%)")
                st.write(CLASS_DESCRIPTIONS[pred_label])
if st.button("📂 View Plots"):

    st.markdown("""
            ### Model Performance Summary

            - **Training Accuracy:** 95.17%
            - **Training Loss:** 0.1318
            - **Test Accuracy:** 95%
            - **Test Loss:** 0.1398

            **Overall Accuracy:** 95%

            """)


