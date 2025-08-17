#ifndef GLOBAL_QUEUE_CUH
#define GLOBAL_QUEUE_CUH

#include <stdio.h>

#define DEVICE_MALLOC_LIMIT 1024*1024*1024
// Enough memory to store the queue of megapixels for a 100k image
#define GLOBAL_QUEUE_SIZE (5*10250000+10)

#define GQ_SUCCESS 0
#define GQ_FAILED 1

#define FILL_BLOCK_SIZE 16

struct GlobalQueue {
    // Queue pointers
    ushort2* readQueue;
    ushort2* writeQueue;

    // The size variables point to the first avaiable position in their respective arrays
    int readQueueSize;
    int writeQueueSize;
};

// Increases heap size
void configureHeapSize();

// gq must point to device memory
void initGlobalQueue(GlobalQueue* gq);

// amount is the number of registers to be inserted in the queue
// The operation can fail if there is not enough avaiable space in the GPU
// Returns the number of registers that were actually written in the queue
__device__ int insertIntoGlobalQueue(ushort2* queue, int* queueSize, int maxQueueSize, ushort2* buffer, int amount);

// This procedure initializes the queue with all MPs of the image
__global__ void initFillGlobalQueue(GlobalQueue* gq);
// __global__ void initFillGlobalQueue(GlobalQueue* gq, const int megapixelGridSize);

// The procedure updates the read offset
// The procedure expects that offset is stored in shared memory
// amount is the number of registers to be readed from the queue
// Returns the number of registers that were actually readed from the queue
__device__ int readFromGlobalQueue(ushort2* queue, int& offset, int maxQueueSize, ushort2* buffer, int amount);

__global__ void allocGlobalQueue(GlobalQueue* gq);

__global__ void freeGlobalQueue(GlobalQueue* gq);

__global__ void swapQueues(GlobalQueue* gq);

__global__ void resetReadQueue(GlobalQueue* gq);

__global__ void debugQueue(GlobalQueue* gq);

__global__ void verifyQueue(GlobalQueue* gq, int* queueCounter, int lateralSize);

void __global__ compareKernel(int* queueCounter, int lateralSide, int toCompare);

void testGlobalQueue();

#endif
