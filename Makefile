CC = /usr/bin/g++
NVCC = /usr/local/cuda-12.4/bin/nvcc

GENCODE_FLAGS = -arch=compute_80 -gencode arch=compute_80,code=sm_80

EXTRA_GLOBAL_FLAGS = -O2

# Uses OpenCV 4.10
OPENCV = /home/guest/tests/conda_env/include/opencv4/
OPENCV_LIB = /home/guest/tests/conda_env/lib
INCLUDE = ./include
BUILD = ./build
SRC = ./src
TARGET = exec
OCCUPANCY = occ

$(TARGET): $(BUILD)/main.o $(BUILD)/globalQueue.o $(BUILD)/MorphologicalReconstruction.o
	$(NVCC) -lineinfo $(GENCODE_FLAGS) $(BUILD)/*.o  $(EXTRA_GLOBAL_FLAGS) -o $(TARGET) -I $(INCLUDE) -L${OPENCV_LIB} -lcurand -lopencv_core -lopencv_imgcodecs

$(OCCUPANCY): $(BUILD)/occ.o $(BUILD)/globalQueue.o $(BUILD)/MorphologicalReconstruction.o
	$(NVCC) -lineinfo $(GENCODE_FLAGS) $(BUILD)/*.o  $(EXTRA_GLOBAL_FLAGS) -o $(OCCUPANCY) -I $(INCLUDE) -L${OPENCV_LIB} 

$(BUILD)/occ.o: $(SRC)/occupancy.cu
	$(NVCC) -x cu -lineinfo $(GENCODE_FLAGS)  $(EXTRA_GLOBAL_FLAGS) -dc $(SRC)/occupancy.cu -ccbin $(CC) -o $(BUILD)/occ.o -I $(INCLUDE) -I$(OPENCV)

$(BUILD)/main.o: $(SRC)/main.cu
	$(NVCC) -x cu -lineinfo $(GENCODE_FLAGS)  $(EXTRA_GLOBAL_FLAGS) -dc $(SRC)/main.cu -ccbin $(CC) -o $(BUILD)/main.o -I $(INCLUDE) -I$(OPENCV)

$(BUILD)/globalQueue.o: $(SRC)/globalQueue.cu $(INCLUDE)/globalQueue.cuh
	$(NVCC) -x cu -lineinfo $(GENCODE_FLAGS) $(EXTRA_GLOBAL_FLAGS) -dc $(SRC)/globalQueue.cu -ccbin $(CC) -o $(BUILD)/globalQueue.o -I $(INCLUDE) 

$(BUILD)/MorphologicalReconstruction.o: $(SRC)/MorphologicalReconstruction.cu $(INCLUDE)/MorphologicalReconstruction.cuh
	$(NVCC) -x cu --ptxas-options=-v -lineinfo $(GENCODE_FLAGS) $(EXTRA_GLOBAL_FLAGS) -dc $(SRC)/MorphologicalReconstruction.cu -ccbin $(CC) -o $(BUILD)/MorphologicalReconstruction.o -I $(INCLUDE) 

clean:
	rm -rf $(TARGET)
	rm -rf $(OCCUPANCY)
	rm -rf $(BUILD)/*.o 
