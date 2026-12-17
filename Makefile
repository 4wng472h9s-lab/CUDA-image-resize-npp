CUDA_PATH ?= /usr/local/cuda
COMMON_DIR ?= /home/coder/project/Common
UTIL_NPP_DIR ?= /home/coder/project/Common/UtilNPP

NVCC := $(CUDA_PATH)/bin/nvcc
NVCC_FLAGS := -std=c++17 -O2
INCLUDES := -I$(CUDA_PATH)/include -I$(COMMON_DIR) -I$(UTIL_NPP_DIR)
LDFLAGS := -L$(CUDA_PATH)/lib64 -lnppig -lnppisu -lnppicc -lnppif -lnppidei -lnppc -lfreeimage

TARGET := resize_npp
SRC := resize_npp.cpp

.PHONY: all run format clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCC_FLAGS) $(SRC) -o $(TARGET) $(INCLUDES) $(LDFLAGS)

run: $(TARGET)
	./$(TARGET)

format:
	clang-format -style=Google -i $(SRC)

clean:
	rm -f $(TARGET) ./output_images/*.tiff
