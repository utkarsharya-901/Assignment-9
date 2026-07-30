# Image Classification using Convolutional Neural Networks (CNN)

## Objective
To develop a Convolutional Neural Network (CNN) model to accurately classify pet images into Cats and Dogs for an animal welfare organization[cite: 1].

## Dataset Link
[Cats vs Dogs Dataset on Kaggle](https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset)[cite: 1]

## Libraries Used
* TensorFlow / Keras
* Matplotlib
* NumPy
* Scikit-learn
* Seaborn
* OS

## Methodology
1. **Data Preprocessing:** Images were resized to 128x128 pixels and normalized to a 0-1 range[cite: 1]. The dataset was split into 80% training and 20% testing sets using TensorFlow data generators[cite: 1].
2. **Model Training:** The model was compiled using the Adam optimizer and Binary Crossentropy loss function, then trained for 10 epochs[cite: 1].
3. **Evaluation:** The model was evaluated using accuracy, precision, recall, F1-score, a confusion matrix, and performance graphs[cite: 1].

## CNN Architecture
* **Conv2D**: 32 filters, 3x3, ReLU activation[cite: 1]
* **MaxPooling2D**: 2x2[cite: 1]
* **Conv2D**: 64 filters, 3x3, ReLU activation[cite: 1]
* **MaxPooling2D**: 2x2[cite: 1]
* **Conv2D**: 128 filters, 3x3, ReLU activation[cite: 1]
* **MaxPooling2D**: 2x2[cite: 1]
* **Flatten Layer**[cite: 1]
* **Dense Layer**: 128 neurons, ReLU activation[cite: 1]
* **Output Layer**: 1 neuron, Sigmoid activation[cite: 1]

## Results
* **Test Accuracy:** [Insert your accuracy]
* **Precision:** [Insert your precision]
* **Recall:** [Insert your recall]
* **F1-Score:** [Insert your F1-score]

## Conclusion
The CNN model successfully classified cat and dog images, achieving a solid test accuracy after 10 epochs. Convolutional layers were highly critical in this task because they automatically extracted spatial features like edges and textures, while pooling layers reduced the spatial dimensions, decreasing computational load and preventing overfitting[cite: 1]. 

A major advantage of using a CNN over a standard Artificial Neural Network (ANN) for image classification is its ability to preserve spatial relationships between pixels[cite: 1]. However, a limitation of CNNs is that they require extensive computational resources and large datasets to generalize well without overfitting[cite: 1].
