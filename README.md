# Autism Spectrum Disorder Detection Using Facial Landmark Analysis

This project presents an implementation of an Autism Spectrum Disorder (ASD) detection system based on facial landmark analysis and artificial neural networks. The work is inspired by an academic research paper and aims to reproduce and extend its methodology using modern computer vision and machine learning tools.

---

## Reference Paper

**Autism Spectrum Disorder Detection using Facial Landmark Detection and Artificial Neural Network**  
Published in IOE Graduate Conference Proceedings, 2023  

Paper link:  
https://conference.ioe.edu.np/publications/ioegc14/IOEGC-14-168-PS1-030-836.pdf

---

## Project Description

The system analyzes facial images of children to detect autism by extracting facial landmarks and learning discriminative patterns using a neural network classifier. The workflow closely follows the referenced paper, which reported promising classification performance using landmark-based facial features.

---

## Methodology

The implemented pipeline consists of the following stages:

1. Facial image acquisition and loading
2. Facial landmark detection using Google MediaPipe
3. Feature dimensionality reduction using Principal Component Analysis (PCA)
4. Neural network training and classification
5. Model evaluation and result visualization

---

## Project Structure

```text
autism_detection_project/
│
├── main.py
├── README.md
├── requirements.txt
│
├── data_processing/
│   ├── image_loader.py
│   └── landmark_extractor.py
│
├── model/
│   ├── build_model.py
│   └── train_model.py
│
├── utils/
│   ├── pca_reducer.py
│   ├── eval_metrics.py
│   └── plot_results.py
│
├── config/
│   └── settings.py
│
├── data/
│   ├── images/
│   │   ├── autistic/
│   │   └── non_autistic/
│   └── labels.csv
│
└── results/


---

## Requirements

- Python 3.7 or higher (Python 3.8 recommended)
- pip

Install all required dependencies using:

```bash
pip install -r requirements.txt

#Dataset Preparation

##Organize the dataset as follows:

data/images/autistic/
data/images/non_autistic/
#Create a labels.csv file inside the data/ directory:

filename,label
kid1.jpg,1
kid2.jpg,0
kid3.jpg,1

#Train the Model
python main.py 
or
python main.py --train

#Predict on a Single Image
python main.py --predict path/to/image.jpg

#Test the Setup
python main.py --test

pip install -r requirements.txt
Out-of-memory errors

Reduce BATCH_SIZE in config/settings.py

Face detection failure

Ensure clear, frontal facial images

Avoid low-resolution or poorly lit images

#Expected Results

Performance varies depending on dataset quality.

Results reported in the reference paper:

Training accuracy: 88.19%

Testing accuracy: 80.92%

AUC score: 0.889
