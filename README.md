# GPU-Based-Parallel-Image-Processing-Using-CUDA-Project

## 1. Project Overview

GPU-Based Parallel Image Processing Using CUDA is a GPU-accelerated image-processing application developed using CUDA C++.

Image processing is an important part of computer vision and artificial intelligence applications. Processing a large collection of images requires performing calculations on thousands of pixels. Performing these calculations sequentially can take considerable time.

To address this, this project uses NVIDIA CUDA technology to perform image-processing operations using multiple GPU threads simultaneously.

The application performs three major image-processing operations:

- Grayscale Conversion
- Gaussian Blur
- Sobel Edge Detection

The project demonstrates how GPU parallel computing can be used to process multiple images and perform pixel-level calculations efficiently.

## 2. Aim

To develop a GPU-accelerated image-processing application using NVIDIA CUDA that performs grayscale conversion, Gaussian blur and Sobel edge detection on a collection of images through parallel computation.

## 3. Objectives

- To understand CUDA programming and GPU architecture.
- To implement image-processing algorithms using CUDA kernels.
- To process 500 images using GPU acceleration.
- To convert RGB images into grayscale images.
- To apply Gaussian blur for image smoothing.
- To detect image boundaries using Sobel edge detection.
- To understand GPU memory allocation and data transfer.
- To demonstrate parallel execution using GPU threads.
- To compare original images with processed images.

## 4. Problem Statement

Image processing involves performing mathematical operations on individual pixels. When a large number of images are processed, these calculations can require considerable computational resources.

Traditional CPU-based processing may perform these operations sequentially or with limited parallelism.

This project addresses the problem by implementing CUDA-based parallel processing. CUDA allows multiple GPU threads to perform calculations on different image pixels simultaneously.

The application uses GPU kernels to perform grayscale conversion, Gaussian smoothing and edge detection on a collection of images.

## 5. Proposed Methodology

The project follows these steps:

1. Select and prepare the image dataset.
2. Load the images into the application.
3. Read the image dimensions and pixel information.
4. Allocate memory on the GPU.
5. Transfer image data from CPU memory to GPU memory.
6. Launch CUDA kernels for image processing.
7. Perform grayscale conversion, Gaussian blur and Sobel edge detection.
8. Transfer the processed image data back to CPU memory.
9. Save the processed images.
10. Compare the original and processed images.

## 6. Technologies Used

| Technology | Purpose |
|---|---|
| C++ | Main programming language |
| CUDA C++ | GPU parallel processing |
| NVIDIA NVCC | CUDA compilation |
| NVIDIA Tesla T4 GPU | Parallel computation |
| Google Colab | GPU development environment |
| CIFAR-10 | Image dataset |
| STB Image Library | Reading and writing image files |
| GitHub | Source code management |
| Makefile | Building the CUDA application |

## 7. Hardware and Software Requirements

### Hardware Requirements

- NVIDIA CUDA-compatible GPU.
- Sufficient GPU memory.
- Minimum 4 GB system RAM recommended.
- Storage space for input and output images.

### Software Requirements

- C++ compiler.
- NVIDIA CUDA Toolkit.
- NVIDIA GPU drivers.
- Google Colab or another CUDA-supported environment.
- Git and GitHub.
- STB image libraries.

### GPU Environment Used

The project was developed and executed using Google Colab with an NVIDIA Tesla T4 GPU.

## 8. Dataset Description

The project uses the CIFAR-10 image dataset.

CIFAR-10 is a commonly used image dataset containing small colour images belonging to ten different categories.

Dataset details:

| Property | Description |
|---|---|
| Dataset | CIFAR-10 |
| Image format | PNG |
| Image dimensions | 32 × 32 pixels |
| Image type | RGB colour images |
| Number of images used | 500 |
| Processing method | GPU parallel processing |

The selected 500 images were used as input for the CUDA image-processing application.

## 9. Algorithms Used

### Algorithm 1: Grayscale Conversion

**Aim:** Convert colour images into grayscale images.

Grayscale conversion changes an RGB image into a black-and-white intensity image.

Formula:

Gray = 0.299R + 0.587G + 0.114B

Where:

- R represents the red pixel value.
- G represents the green pixel value.
- B represents the blue pixel value.
- Gray represents the calculated grayscale intensity.

Steps:

1. Read the input RGB image.
2. Identify the red, green and blue values of each pixel.
3. Calculate the grayscale intensity.
4. Assign GPU threads to image pixels.
5. Calculate grayscale values in parallel.
6. Save the resulting grayscale image.

### Algorithm 2: Gaussian Blur

**Aim:** Reduce noise and smooth images.

Gaussian blur is an image-processing technique that applies a weighted filter to neighbouring pixels.

A 3 × 3 Gaussian filter can be represented as:

1  2  1

2  4  2

1  2  1

The weighted sum is divided by 16 to obtain the output pixel value.

Steps:

1. Load the input image.
2. Create a Gaussian filter.
3. Assign GPU threads to image pixels.
4. Calculate weighted averages of neighbouring pixels.
5. Apply the Gaussian filter.
6. Generate the blurred output image.

### Algorithm 3: Sobel Edge Detection

**Aim:** Identify edges and boundaries in images.

Sobel edge detection identifies changes in image intensity using horizontal and vertical gradient filters.

Steps:

1. Load the input image.
2. Calculate grayscale intensity.
3. Apply horizontal and vertical Sobel filters.
4. Calculate horizontal and vertical gradients.
5. Calculate the gradient magnitude.
6. Generate the edge-detected image.

Formula:

G = √(Gx² + Gy²)

Where:

- Gx represents the horizontal gradient.
- Gy represents the vertical gradient.
- G represents the gradient magnitude.

## 10. CUDA Parallel Processing

CUDA is used to distribute image-processing calculations across multiple GPU threads.

The application uses CUDA kernels to perform calculations on individual image pixels.

Processing steps:

1. CPU loads the image.
2. Image data is transferred to GPU memory.
3. CUDA launches multiple GPU threads.
4. Each thread processes an individual image pixel.
5. GPU performs image-processing calculations in parallel.
6. Processed data is transferred back to CPU memory.
7. Output images are saved.

### CUDA Components

- **Host:** CPU that controls the application.
- **Device:** GPU that performs parallel computation.
- **Kernel:** Function executed on the GPU.
- **Thread:** Performs pixel calculations.
- **Block:** Collection of CUDA threads.
- **Grid:** Collection of CUDA thread blocks.

The implementation uses two-dimensional thread blocks to cover the image pixels.

## 11. System Architecture

The overall processing architecture is:

Input Image Dataset

↓

Image Loading

↓

CPU to GPU Memory Transfer

↓

CUDA Kernel Execution

↓

Parallel Image Processing

↓

GPU to CPU Memory Transfer

↓

Output Image Generation

↓

Result Comparison

## 12. Project Implementation

The application is implemented using CUDA C++.

The program accepts command-line arguments to specify the input folder, output folder and image-processing operation.

Example command:

`./image_processor --input data/images --output results --operation all`

The available operations are:

- `all` – performs all three image-processing operations.
- `grayscale` – performs grayscale conversion.
- `blur` – performs Gaussian blur.
- `sobel` – performs Sobel edge detection.

The processed images are stored in separate output folders.

```text
results/
│
├── grayscale/
├── blur/
└── sobel/
```

## 13. Experimental Results

The application was executed using Google Colab with an NVIDIA Tesla T4 GPU.

A dataset containing 500 CIFAR-10 images was used for testing.

### Execution Results

| Processing Operation | Number of Images Generated |
|---|---:|
| Grayscale Conversion | 500 |
| Gaussian Blur | 500 |
| Sobel Edge Detection | 500 |
| Total Output Images | 1500 |

The program successfully generated three processed versions for each input image.

### Visual Result Comparison

The output images were compared with the original images to verify the processing operations.

The comparison demonstrates:

- Original RGB image.
- Grayscale image.
- Gaussian-blurred image.
- Sobel edge-detected image.

The generated output images demonstrate that the three CUDA image-processing operations were executed successfully.

## 14. Advantages

- Uses GPU parallel processing.
- Supports multiple image-processing operations.
- Demonstrates CUDA kernel execution.
- Processes a collection of images.
- Uses GPU threads for pixel-level calculations.
- Generates separate outputs for each processing operation.
- Provides practical experience with GPU programming.

## 15. Applications

- Computer vision.
- Medical image processing.
- Satellite image analysis.
- Image enhancement.
- Object detection preprocessing.
- Face recognition preprocessing.
- Industrial image inspection.

## 16. Limitations

- Requires a CUDA-compatible NVIDIA GPU.
- Processing performance depends on GPU hardware.
- GPU memory allocation and data transfers affect execution.
- The current implementation processes images one at a time, while pixels within each image are processed in parallel.
- The dataset uses small 32 × 32 images.

## 17. Future Enhancements

- Process larger image datasets.
- Support high-resolution images.
- Add more image-processing algorithms.
- Implement video frame processing.
- Compare CPU and GPU execution times.
- Optimize GPU memory allocation and data transfers.
- Improve the overall processing performance.

## 18. Conclusion

This project demonstrates the implementation of GPU-based image processing using NVIDIA CUDA.

Three major image-processing operations, namely grayscale conversion, Gaussian blur and Sobel edge detection, were implemented using CUDA kernels.

The application successfully processed 500 CIFAR-10 images and generated 1500 output images across the three operations.

Through this project, practical knowledge was gained in CUDA programming, GPU threads, thread blocks, memory allocation, data transfer and parallel execution.

Overall, the project demonstrates how GPU parallel computing can be applied to image-processing tasks and provides a foundation for developing more advanced GPU-based applications.

## 19. References

1. NVIDIA CUDA C++ Programming Guide: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
2. NVIDIA CUDA Toolkit: https://developer.nvidia.com/cuda-toolkit
3. CIFAR-10 Dataset: https://www.cs.toronto.edu/~kriz/cifar.html
4. STB Image Library: https://github.com/nothings/stb
5. Google C++ Style Guide: https://google.github.io/styleguide/cppguide.html

## 20. Program:

```py

!nvidia-smi

!nvcc --version

from google.colab import files
uploaded = files.upload()

!unzip -q GPU-Based-Parallel-Image-Processing-Capstone-Starter.zip -d /content/
%cd /content/CUDA-Image-Capstone

!mkdir -p include

!wget -O include/stb_image.h https://raw.githubusercontent.com/nothings/stb/master/stb_image.h
!wget -O include/stb_image_write.h https://raw.githubusercontent.com/nothings/stb/master/stb_image_write.h

!ls -lh include/

from tensorflow.keras.datasets import cifar10
from PIL import Image
import os

os.makedirs("data/images", exist_ok=True)

(x_train, y_train), (x_test, y_test) = cifar10.load_data()

for i in range(500):
    image = Image.fromarray(x_train[i])
    image.save(f"data/images/image_{i:04d}.png")

print("500 images saved successfully!")

import os

images = os.listdir("data/images")

print("Total images:", len(images))
print("First five images:", images[:5])

import matplotlib.pyplot as plt
from PIL import Image

img = Image.open("data/images/image_0000.png")

plt.imshow(img)
plt.title("Sample CIFAR-10 Image")
plt.axis("off")
plt.show()

import os
import glob

for file in glob.glob("data/images/*.png"):
    os.remove(file)

print("Old images cleared!")

from tensorflow.keras.datasets import cifar10
from PIL import Image
import os

os.makedirs("data/images", exist_ok=True)

(x_train, y_train), (x_test, y_test) = cifar10.load_data()

for i in range(500):
    image = Image.fromarray(x_train[i])
    image.save(f"data/images/image_{i:04d}.png")

print("500 images generated successfully!")

import glob

images = glob.glob("data/images/*.png")

print("Total PNG images:", len(images))
print("First image:", images[0])
print("Last image:", images[-1])

!make clean
!make

!ls -lh image_processor

!find results/grayscale -type f | wc -l
!find results/blur -type f | wc -l
!find results/sobel -type f | wc -l

from PIL import Image
import matplotlib.pyplot as plt

original = Image.open("data/images/image_0000.png")
gray = Image.open("results/grayscale/image_0000.png")
blur = Image.open("results/blur/image_0000.png")
sobel = Image.open("results/sobel/image_0000.png")

images = [original, gray, blur, sobel]
titles = ["Original", "Grayscale", "Gaussian Blur", "Sobel Edge"]

plt.figure(figsize=(14, 5))

for i in range(4):
    plt.subplot(1, 4, i + 1)
    plt.imshow(images[i], cmap="gray" if i > 0 else None)
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.show()

```

## 21. Output:

<img width="648" height="530" alt="image" src="https://github.com/user-attachments/assets/21ed6c8d-fb02-4099-9973-4b1422c55715" />

<img width="1325" height="837" alt="image" src="https://github.com/user-attachments/assets/8da960b9-8ffb-4862-95e7-705987165a36" />

## 22. Result:

The GPU-Based Parallel Image Processing Using CUDA project was successfully implemented and executed using Google Colab with an NVIDIA Tesla T4 GPU.

The application performed three image-processing operations:

Grayscale Conversion: Successfully converted 500 RGB images into grayscale images.

Gaussian Blur: Successfully applied Gaussian filtering to 500 images to reduce noise and smooth image details.

Sobel Edge Detection: Successfully detected edges in 500 images using horizontal and vertical Sobel operators.
