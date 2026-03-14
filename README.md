# UCSF BIOE245 2026 Homework: Pathology Image Classification

In this assignment, we explore the task of using ResNet-18 to perform pathology image classification. We use the PathMNIST dataset from MedMNIST [1], which is included as a submodule in this repository.

## Setup Instructions

### 1. Environment Setup

**Note**: This tutorial assumes you are using conda on Ubuntu. If you are using macOS or another operating system, you may need to modify the commands accordingly.

You can either use an existing conda environment or create a new one. In this tutorial, we name the environment `ResNet`.

#### Create a New Environment (if needed):
```bash
conda create -n ResNet python=3.12.7
```

#### Activate the Environment:
```bash
conda activate ResNet
```

### 2. Install Dependencies

Choose the appropriate installation command depending on whether you are using CPU or GPU:

#### CPU-only:
```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

#### GPU (CUDA support):
```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu118
```

**Note**: For GPU installation, specify the CUDA version that matches your system. Common options include:
- `cu118` for CUDA 11.8
- `cu121` for CUDA 12.1

PyTorch includes its own CUDA runtime libraries, so you do not need to install the CUDA toolkit separately. Only compatible NVIDIA drivers are required on your system.

## Running the Experiment

### 1. Configure Parameters

Open `train_and_eval.sh` and modify the following parameters:

- **`DATASET_ROOT`**: Directory where the PathMNIST dataset will be downloaded
- **`OUTPUT_ROOT`**: Directory where model weights and training statistics will be saved
- **`gpu_ids`**: GPU device ID(s) to use (e.g., `0` for first GPU, or leave empty for CPU mode)

### 2. Start Training

Run the training script:
```bash
bash train_and_eval.sh
```

## Assignment Tasks

**Submission**: Complete this assignment as a markdown file (`.md`) and submit it to your GitHub account.

### Task 1: Run Training

Run the training steps outlined in the instructions above. You may use an AI assistant if needed.

### Task 2: Training Configuration Analysis

Answer the following questions about the training setup:

1. What learning rates are used in the training?
-> Its using 0.001 as initial learning rate and uses MultistepLR scheduler that reduces lr by a factor of 0.1 at two specific timepoints: at 50% of the total epoch and another at 75% of the total epochs.
2. What is the train/val/test split of the dataset (provide sample counts)?
->its using train:70% (89996 samples), validation:10% (10004), test:20% (7180 samples). 
3. What are the dimensions of the model input per batch?
->Dimension of model input per batch: 128 x 1 or 3 x 28x28 or 224 x 224
4. What is the dimension of the model output during training? What does it represent?
->Output dimension is 128 x no_classes
5. What type of task is this? What loss function is used?
->Its a classificatin problem, multi-label, binary class, for which Binary cross entropy is used as loss function. For multi-class task-cross entropy loss is used as loss function.
6. How many files are generated after training? Where are they located and what do they contain?
-> Total 6 files are generated in dataset/pathMNIST_ResNet18/pathmnist, where pathMNIST_ResNet18/pathmnist/260311_202026 contains best_model.pth which is a serialized dictionary containing the weights (state_dict) of the model that achieved the highest AUC on the validation set. pathmnist_log.txt file contains the final AUC and Accuracy scores for the train, validation, and test sets. Tensorboard_Results is a sub-folder containing event files for visualization of loss and metrics over time. And, .csv files contains standardized evaluation files containing the specific AUC/ACC scores for the run.
### Task 3: Training Statistics Visualization

Examine the training statistics and answer the following questions. **Include screenshots of the curves** to support your answers.

1. Where are the training statistics stored? Demonstrate how to visualize them.
->Training statistic is stored in Tensorbard_Results folder containing all the TensorBoaard Event files. Using TensorBoard tool to parse these binary files into visual graphs. By running "tensorboard --logdir=/Users/adebnath/Documents/Machine_Learning_bioe245/coding_hw/BIOE245_2026_CodingHW/dataset/PathMNIST_ResNet18" on terminal and once running going to http://localhost:6006 on browser.
2. How many curves are displayed? What do they represent and how are they calculated?
--> The SummaryWriter in the script tracks 10 different curves. They represent the model's performance from different angles:
Iteration-based (1 curve):
train_loss_logs: Calculated every batch (N=128). It shows the raw error for each individual step of the optimizer.
Epoch-based (9 curves):
Loss (train_loss, val_loss, test_loss): The average error across the entire dataset split. AUC (train_auc, val_auc, test_auc): Area Under the ROC Curve. This is calculated by the medmnist.Evaluator using the model’s probability outputs. It represents how well the model separates classes.
Accuracy (train_acc, val_acc, test_acc):the percentage of correct predictions.
3. How does the learning rate schedule correlate with the behavior of the curves?
->The code uses MultiStepLR with milestones at 50% and 75% of the total epochs. At Milestone 1 (Epoch 10 of 20): The lr drops from 0.001 to 0.0001 which makes a sharp, vertical drop in the train_loss_logs. This is because the smaller steps allow the model to "settle" into a sharper local minimum that it was previously jumping over. At Milestone 2 (Epoch 15 of 20): The lr drops again to 0.00001. The curves (Loss, AUC, ACC) usually enter a plateau phase here, where improvements become very marginal as the model reaches its maximum learning capacity for that architecture.
4. What observations can you make about the curve trends? Are they monotonically increasing, decreasing, or fluctuating? Explain why.
-> Training loss curve monotonically decreasing	as the optimizer updates the weights, the error on the training data steadily dropped. Large "spikes" here would indicate a learning rate that is too high.
Validation AUC/ACC: Trend is Fluctuating/Increasing.	These curves are generally increasing but fluctuate. Unlike training data, the model never "sees" the validation labels to update weights, so the performance varies as the model searches the weight space.
Train vs. Val Gap: Trend is diverging.	Usually, the train_acc will eventually become higher than val_acc. If the gap becomes too wide (Train at 99%, Val at 85%), it is a sign of overfitting, where the model memorizes the PathMNIST images rather than learning pathology features.

### Task 4: AUC Metric Analysis

According to this [Google ML Glossary post](https://developers.google.com/machine-learning/glossary#AUC), AUC (Area Under Curve) is a metric between 0.0 and 1.0 that represents a **binary** classification model's ability to separate positive classes from negative classes.

1. Is AUC used in this training script? If so, is it applied directly for binary classification, or are there adaptations for multi-class classification?
->Yes, AUC is used as the primary evaluation metric in this script, but as many MedMNIST datasets like PathMNIST are multi-class (9 classes), the script uses an adaptation. For a multi-class task, it treats each class as a binary classification problem (e.g., "Class 1 vs. All other classes"). It calculates the AUC for each class individually and then computes the macro-average or weighted average of those scores to provide a single value between 0.0 and 1.0.
2. What curve does "AUC" refer to? Plot this curve for the saved model evaluated on the test set.
->AUC refers specifically to the Area Under the ROC Curve (Receiver Operating Characteristic curve). The curve plots the True Positive Rate (Sensitivity) on the y-axis against the False Positive Rate (1 - Specificity) on the x-axis at various threshold settings.
The AUC plot is saved as /auc_curve.png file
3. From the test set, find examples for 5 classes of your choice:
   - One example where the model correctly predicts the class
   - One example where the model incorrectly predicts the class

   Include the images in your report (total: 10 images).
-> The subplots is saved as /targeted_five_class_images.png

### Task 5: Bonus Challenge

Adapt the code to train a classification model on the **DermaMNIST** dataset instead of PathMNIST.
->Tried, but limited coputing power.