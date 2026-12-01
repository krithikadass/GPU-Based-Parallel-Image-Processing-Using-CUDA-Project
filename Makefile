NVCC = nvcc
NVCC_FLAGS = -O2 -std=c++17
TARGET = image_processor

all: $(TARGET)

$(TARGET): src/main.cu include/stb_image.h include/stb_image_write.h
	$(NVCC) $(NVCC_FLAGS) -Iinclude src/main.cu -o $(TARGET)

clean:
	rm -f $(TARGET)
