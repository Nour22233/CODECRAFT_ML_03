 Cats vs Dogs Classification Using SVM and VGG16 Feature Extraction

 Overview
This project implements a Support Vector Machine (SVM) classifier to distinguish between images of cats and dogs. The features are extracted using a pre-trained VGG16 model (without the fully connected layers) on the Kaggle Dogs vs Cats dataset.

 Dataset
- Dataset source: [Kaggle Dogs vs Cats](https://www.kaggle.com/c/dogs-vs-cats/data)
- Dataset is organized into two folders for training: `cats` and `dogs`.
- There is also a separate `test` folder with unlabeled images.

 Project Steps

1. Data Preparation
   - Images are read separately from the `cats` and `dogs` folders.
   - Images are resized to 224x224 pixels.

2. Feature Extraction
   - Use the pre-trained VGG16 model with `include_top=False` and `pooling='avg'` to extract deep features from each image.
   - Flatten the features and store them along with corresponding labels (`0` for cats, `1` for dogs).

3. Model Training and Evaluation
   - Split the extracted features and labels into training and testing subsets (default 80% training, 20% testing).
   - Train an SVM classifier with a linear kernel on the extracted features.
   - Evaluate the model using accuracy, classification report, and confusion matrix.
   - Save the trained model using `joblib`.

4. Testing on Unlabeled Data
   - Load the saved SVM model.
   - Extract features from random images in the unlabeled test folder.
   - Predict if each test image is a cat or dog.
   - Display images alongside their predicted labels.

5. Optional Visualizations
   - Plot confusion matrix to visualize model performance.
   - Plot accuracy of the model against different numbers of training images to analyze the effect of dataset size on accuracy.

 Results
- The trained SVM model achieved approximately 96% accuracy on the test split.
- Confusion matrix and classification reports confirm balanced performance for both classes.
- The accuracy generally improves with increasing number of training images.

How to Run

1. Prepare your dataset folder structure as follows:
2. Run the feature extraction and training code.
3. Use the saved model to predict on new images.
4. Visualize results using the provided plotting functions.

 Dependencies
- Python 3.x
- TensorFlow / Keras
- scikit-learn
- matplotlib
- numpy
- tqdm
- joblib

 Files
- `extract_features.py` - Feature extraction from images using VGG16.
- `train_svm.py` - Training and evaluation of SVM model.
- `predict_test.py` - Predict on unlabeled test images.
- `plot_results.py` - Scripts to plot confusion matrix and accuracy vs dataset size.
- `svm_cat_dog_model.joblib` - Saved trained SVM model.

Notes
- Make sure to handle corrupted or unreadable images gracefully.
- Preprocessing of images includes resizing and VGG16 preprocessing.
- The model uses feature extraction; no fine-tuning of VGG16 was done.

---

Feel free to explore and extend this project with:
- Other classifiers (Random Forest, Neural Networks, etc.)
- Data augmentation
- Hyperparameter tuning
- More comprehensive testing on the test set with labels

---

Developed by [Nour Hesham]
Date: 2025-08-08

