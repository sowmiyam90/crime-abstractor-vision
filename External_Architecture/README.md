# Project Expo Main Module

## About
This directory acts as the core Research & Development (R&D) laboratory for the Corec framework. It contains the data science pipelines, model training environments, and simulated mappings.

## Contents
- **Jupyter Notebooks**: Files like `1.FinalModel.ipynb`, `Weapen objectdetection.ipynb`, and `Crimevisualisation.ipynb` are where the YOLO weapon detection and facial tracking logic was honed.
- **Pre-trained Models**: Keras (`.h5`) and TensorFlow (`.pb`) graph files representing the finalized AI networks.
- **Datasets**: Data subdirectories dedicated to specialized items, such as `Gun`, `MASK`, and `Sohas_weapon-Detection`.
- **Packet tracer.pkt**: Digital twin mapping or network modeling logic.

## How to Run
To view or retrain the models, you must initialize Jupyter Notebook:
```bash
jupyter notebook
```
From there, open `1.FinalModel.ipynb` to view the comprehensive training pipeline. 

*Note: Datasets and model blobs are stored locally and omitted from git control, ensure your local paths are correct.*
