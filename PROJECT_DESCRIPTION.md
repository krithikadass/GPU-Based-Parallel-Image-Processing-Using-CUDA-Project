# Project Description

## Project Title
GPU-Based Parallel Image Processing Using CUDA

## 1. Introduction
This project focuses on performing image-processing operations using NVIDIA CUDA and parallel computing. CUDA allows multiple image pixels to be processed simultaneously using GPU threads.

The project implements three important image-processing operations:
- Grayscale Conversion
- Gaussian Blur
- Sobel Edge Detection

## 2. Aim
To develop a CUDA-based image-processing application that uses GPU parallelism to process multiple image pixels efficiently.

## 3. Technologies Used
- Programming Language: CUDA C++
- Platform: Google Colab
- GPU: NVIDIA Tesla T4
- Compiler: NVIDIA NVCC
- Image Libraries: stb_image.h and stb_image_write.h
- Dataset: CIFAR-10

## 4. Methodology
1. Load input images from the dataset.
2. Read image pixel information.
3. Transfer image data to GPU memory.
4. Execute CUDA kernels for image processing.
5. Perform grayscale conversion, Gaussian blur, and Sobel edge detection.
6. Copy processed image data back to the CPU.
7. Save the processed images into separate output folders.

## 5. Algorithms Implemented

### Grayscale Conversion
Converts colour images into grayscale using the weighted average formula:

Gray = 0.299R + 0.587G + 0.114B

### Gaussian Blur
Applies a 3×3 Gaussian filter to reduce image noise and smooth the image.

### Sobel Edge Detection
Uses horizontal and vertical Sobel operators to identify edges in an image.

## 6. Dataset
The project uses 500 images from the CIFAR-10 dataset. Each image has a resolution of 32×32 pixels and contains RGB colour information.

## 7. Execution Results
The application successfully processed 500 images for each operation.

- Grayscale images: 500
- Gaussian blur images: 500
- Sobel edge detection images: 500
- Total output images: 1500

## 8. Challenges Faced
- Setting up the CUDA environment in Google Colab.
- Downloading and including the required image-processing header files.
- Configuring the Makefile for CUDA compilation.
- Understanding GPU memory management and CUDA kernel execution.

## 9. Learning Outcomes
- Learned the basics of CUDA programming.
- Understood GPU threads and parallel processing.
- Implemented image-processing algorithms using CUDA C++.
- Learned how to compile and execute CUDA programs using NVCC.
- Gained practical experience using an NVIDIA GPU in Google Colab.

## 10. Conclusion
This project demonstrates how CUDA parallel processing can be used for image-processing tasks. The application successfully performs grayscale conversion, Gaussian blur, and Sobel edge detection on 500 images. It provided practical experience in GPU programming and parallel computing.
