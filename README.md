# model-ice-ML

This repository contains a dataset of added mass tensors of model ice floes of different geometries as well as machine learning models to predict them. If using the dataset or the machine learning models for scientific research, please cite the [related paper](https://www.sciencedirect.com/science/article/pii/S0165232X26001333):
```
Marius Seidl, Kevin A. Murrant, Bruce W.T. Quinton, Andrew Vardy,
"Predictive models for the added mass of model ice floes using supervised learning",
Cold Regions Science and Technology, Volume 248, 2026, 104951, doi: 10.1016/j.coldregions.2026.104951.
```

## dataset

The dataset maps polygonal prisms with properties selected according to that of model ice to their added mass tensors. A polygonal prism is defined by the vertices (x,y-pairs) of a convex polygon (n-gon with n in [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]) and its thickness. Added mass tensors are given at zero and infinite wave frequency and have been determined using the WAMIT computational package (WAMIT's density normalization was reversed for the provided data). 

For each n the datasets contains a folder that in turn contains 4 npy-files that can be loaded into numpy arrays. Each of the arrays contains the previously mentioned properties of exactly 10,000 prisms. Corresponding data of a single prism has the same index along the axis of size 10,000 in each of the 4 npy-files.

## machine learning models

Two families of machine learning models are available and use the pytorch package. Predictions with these models can be made using the functions in the predict.py file. 

A family of shallow feed-forward neural networks was created with different layer sizes for the different tensors and a separate model was trained for each n of the n-gons. These models take the vertex coordinates and thickness as input. 

Another family of models uses a CNN-based approach and takes 128x128 binary images of the floe as well as the image pixel size and the thickness as input. A separate model was trained for each output type (added mass at zero wave frequency and at infinite wave frequency). A method to turn polygon vertex coordinates into a valid input image is provided as well.
