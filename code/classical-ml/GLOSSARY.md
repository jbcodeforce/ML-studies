# Classical ML

Classical supervised and unsupervised machine learning: perceptrons, regression, classification, clustering and time-series models.

## Language

**Model**:
A learned function that maps **Features** to a prediction, produced by **Training** on a **Dataset**.
_Avoid_: algorithm, predictor

**Feature**:
One measured property of a sample that a **Model** uses to make a prediction.
_Avoid_: attribute

**Label**:
The known outcome attached to a sample in a **Training set**, such as a class or a numeric value.
_Avoid_: target, class

**Dataset**:
A collection of samples, each with **Features** and, when available, a **Label**.
_Avoid_: data set, corpus

**Training set**:
The part of a **Dataset** used to fit a **Model**.
_Avoid_: train data

**Test set**:
The part of a **Dataset** held back to measure how well a fitted **Model** performs on unseen samples.
_Avoid_: holdout set

**Validation set**:
A part of a **Dataset** used to compare **Models** or choose settings before final evaluation on the **Test set**.
_Avoid_: dev set

**Training**:
The process of adjusting a **Model** so its predictions match the **Labels** in the **Training set**.
_Avoid_: learning

**Fit**:
To run **Training** on a **Training set** and produce a fitted **Model**.
_Avoid_: build

**Prediction**:
The output a fitted **Model** produces for a sample, given only its **Features**.

**Supervised learning**:
Learning a **Model** from samples that carry **Labels**, so the **Model** learns to predict unseen **Labels**.
_Avoid_: labelled learning

**Unsupervised learning**:
Learning structure from samples without **Labels**, such as grouping them into **Clusters**.
_Avoid_: unlabelled learning

**Classification**:
A **Supervised learning** task whose **Prediction** is one of a finite set of classes.
_Avoid_: categorisation

**Regression**:
A **Supervised learning** task whose **Prediction** is a numeric value.
_Avoid_: prediction task

**Classifier**:
A **Model** for a **Classification** task.
_Avoid_: classifier model

**Cluster**:
A group of similar samples found by an **Unsupervised learning** method, without predefined **Labels**.
_Avoid_: segment

**Dimensionality reduction**:
Reducing the number of **Features** while keeping the variation that matters, such as with principal component analysis.
_Avoid_: feature reduction

**Overfitting**:
A **Model** that fits noise in the **Training set** and performs worse on the **Test set** than a simpler **Model**.
_Avoid_: memorisation

**Underfitting**:
A **Model** too simple to capture the pattern in the **Dataset**, performing poorly on both the **Training set** and the **Test set**.
_Avoid_: bias

**Generalization**:
How well a **Model** trained on one set of samples performs on new samples from the same source.
_Avoid_: generalisation

**Cross-validation**:
Evaluating a **Model** by repeatedly training on different parts of a **Dataset** and testing on the held-out part.
_Avoid_: k-fold split

**Train/test split**:
Dividing a **Dataset** into a **Training set** and a **Test set**.
_Avoid_: data split

**Metric**:
A number that measures **Model** performance on a set of samples, such as accuracy, precision or recall.
_Avoid_: score

**Precision**:
Of the samples a **Classifier** calls positive, the fraction that truly are.
_Avoid_: accuracy

**Recall**:
Of the truly positive samples, the fraction the **Classifier** calls positive.
_Avoid_: sensitivity

**Regularization**:
Penalising a **Model** for complexity so it favours simpler fits and better **Generalization**.
_Avoid_: regularisation

**Hyperparameter**:
A setting chosen before **Training**, such as the number of clusters or the strength of **Regularization**, rather than learned from the data.
_Avoid_: parameter

**Pipeline**:
A fixed sequence of preparation steps and a **Model**, applied in order to each sample.
_Avoid_: workflow, chain

**Normalization**:
Rescaling **Features** to a common range or scale so that **Features** do not dominate each other by their units.
_Avoid_: scaling

**Encoding**:
Converting categorical **Features** into numeric form a **Model** can use.
_Avoid_: conversion

**Imputation**:
Filling in missing **Feature** values so a sample can still be used.
_Avoid_: filling

**Anomaly**:
A sample that differs enough from the pattern of the **Dataset** to be worth flagging.
_Avoid_: outlier

**Time series**:
Samples ordered in time, where each value depends on earlier values.
_Avoid_: time-series data

**Forecast**:
A **Prediction** for a future point in a **Time series**.
_Avoid_: projection

## Relationships

- A **Dataset** is divided by a **Train/test split** into a **Training set** and a **Test set**; **Training** fits a **Model** on the former and a **Metric** measures it on the latter.
- **Classification** and **Regression** are the two main **Supervised learning** tasks; **Unsupervised learning** finds **Clusters** or reduces dimensionality without **Labels**.
- **Overfitting** and **Underfitting** are the two ways **Generalization** fails; **Regularization** and **Cross-validation** guard against **Overfitting**.

## Flagged ambiguities

- **Anomaly** vs **outlier**: resolved to **Anomaly** for anything flagged by a detection method; **outlier** remains a descriptive adjective for extreme values.
- **Parameter** vs **Hyperparameter**: a **Hyperparameter** is set before **Training**; a parameter is learned during **Training**.
- **Prediction** vs **Forecast**: **Forecast** is reserved for **Time series** predictions; other **Predictions** use the general term.
