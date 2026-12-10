# Continual Learning Using Memory Replay

## 1. Project Overview

This project focuses on Continual Learning using a Memory Replay mechanism with the Fashion-MNIST dataset.

The main objective is to investigate how a deep learning model can learn new tasks sequentially while retaining previously acquired knowledge.

A key challenge in Continual Learning is **Catastrophic Forgetting**, where a model forgets previously learned information after training on new tasks.

This project implements and evaluates a Memory Replay approach to reduce catastrophic forgetting.

## 2. Objectives

- Understand the problem of Catastrophic Forgetting.
- Implement sequential learning on multiple tasks.
- Develop a Memory Replay-based learning approach.
- Compare model performance across different tasks.
- Analyze accuracy and confidence results.
- Study knowledge retention in Continual Learning.

## 3. Dataset

**Fashion-MNIST**

- Total Classes: 10
- Image Dimensions: 28 × 28
- Image Type: Grayscale
- Dataset: Fashion-MNIST
- Learning Strategy: Sequential Task Learning

## 4. Methodology

Two learning approaches are investigated:

### A. Baseline Model
The model learns tasks sequentially without using previously stored training samples for replay.

### B. Memory Replay Model
The model uses previously stored samples during training on subsequent tasks to help retain previously acquired knowledge.

## 5. Experimental Results

### Memory Replay Accuracy

| Task | Accuracy |
|---|---:|
| Task 1 | 95.70% |
| Task 2 | 92.65% |

### Average Confidence

Task 1 average confidence: Approximately 92% (reported experimental value).

## 6. Technologies Used

- Python
- PyTorch
- NumPy
- Matplotlib
- Pandas
- Fashion-MNIST Dataset

## 7. Project Visualizations

The project includes experimental visualizations:

- Confidence and Accuracy Analysis
- Model Comparison
- Final Performance Comparison

## 8. Key Findings

- Memory Replay helps preserve previously learned information.
- The model achieved 95.70% accuracy on Task 1.
- The model achieved 92.65% accuracy on Task 2.
- Replay-based learning provides a practical approach to mitigating Catastrophic Forgetting.

## 9. Research Significance

This project provides an experimental foundation for understanding Continual Learning and Memory Replay.

It can be extended to explore more advanced replay strategies, memory selection techniques, and continual learning algorithms.

## 10. Future Scope

- Experiment with different memory buffer strategies.
- Evaluate additional Continual Learning datasets.
- Explore advanced replay-based algorithms.
- Investigate knowledge retention across more tasks.
- Compare different Continual Learning approaches.

## 11. Author

**Sudhanshu Tiwari**

Research Interests:
- Continual Learning
- Machine Learning
- Deep Learning
- Artificial Intelligence

---

**Project:** Continual Learning Using Memory Replay  
**Dataset:** Fashion-MNIST  
**Framework:** PyTorch
