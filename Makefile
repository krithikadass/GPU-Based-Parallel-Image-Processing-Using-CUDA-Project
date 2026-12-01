NVCC = nvcc
NVCC_FLAGS = -O2 -std=c++17
TARGET = image_processor

all: $(TARGET)

$(TARGET): main.cu stb_image.h stb_image_write.h
	$(NVCC) $(NVCC_FLAGS) -I. main.cu -o $(TARGET)

clean:
	rm -f $(TARGET)
