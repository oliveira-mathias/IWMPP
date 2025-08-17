#include "globalQueue.cuh"

void configureHeapSize() {
    // We increase the heap size to fit the megapixels queue
    cudaDeviceSetLimit(cudaLimitMallocHeapSize, DEVICE_MALLOC_LIMIT);
}

void initGlobalQueue(GlobalQueue* gq) {
    // Alloc the megapixels queue
    allocGlobalQueue<<<1,1>>>(gq);
    //cudaDeviceSynchronize();
}

__device__ int insertIntoGlobalQueue(ushort2* queue, int* queueSize, int maxQueueSize, ushort2* buffer, int amount) {
    __shared__ int offset;
    __shared__ int realWrittenAmount;
    int tid = threadIdx.x * blockDim.y + threadIdx.y;
    int blockSize = blockDim.x*blockDim.y;

    int i;

    __syncthreads();

    if(tid==0) {
        // Get write offset
        offset = atomicAdd(queueSize, amount);

        // Compute how many registers will actually be written in the queue
        realWrittenAmount = amount;
        // Check for overflow on the queue size
        if(offset + amount -1 >= maxQueueSize) {
          realWrittenAmount = max(maxQueueSize - offset, 0);
        }

    }

    __syncthreads();

    for(i=0; blockSize*i + tid < realWrittenAmount; i++){
      queue[offset + blockSize*i + tid] = buffer[blockSize*i + tid];
    }

    // Return how many registers were actually written
    return realWrittenAmount;
}

// Kernel that initialize the megapixels queue in a row-wise pattern
// __global__ void initFillGlobalQueue(GlobalQueue* gq, const int megapixelGridSize) {
//     const int tid = threadIdx.x * blockDim.y + threadIdx.y;
//     
//     const int blockSize = blockDim.x*blockDim.y;
// 
//     const int megapixelOffset = blockIdx.x*blockSize;
//     
//     const int xCoord = (megapixelOffset + tid)/megapixelGridSize;
//     const int yCoord = (megapixelOffset + tid)%megapixelGridSize;
// 
//     const ushort2 megapixelRegister = make_ushort2(xCoord, yCoord);
// 
//     __shared__ int writeOffset;
// 
//     if(tid==0) {
//       writeOffset = atomicAdd(&(gq->readQueueSize), blockSize);
//     }
// 
//     __syncthreads();
// 
//     gq->readQueue[writeOffset + tid] = megapixelRegister;
//     
//     // __shared__ ushort2 writeData[FILL_BLOCK_SIZE*FILL_BLOCK_SIZE];
// 
//     // writeData[tid] = make_ushort2(xCoord, yCoord);
// 
//     // Note that we write directly into read queue to avoid an unecessary queue swap
//     // insertIntoGlobalQueue(gq->readQueue, &(gq->readQueueSize), GLOBAL_QUEUE_SIZE, writeData, FILL_BLOCK_SIZE*FILL_BLOCK_SIZE);
// }

// Kernel that initialize the megapixels queue in a tile-wise pattern
__global__ void initFillGlobalQueue(GlobalQueue* gq) {
    const int xCoord = blockDim.x * blockIdx.x + threadIdx.x;
    const int yCoord = blockDim.y * blockIdx.y + threadIdx.y;

    const int tid = threadIdx.x * blockDim.y + threadIdx.y;

    const int blockSize = blockDim.x*blockDim.y;

    const ushort2 megapixelRegister = make_ushort2(xCoord, yCoord);

    __shared__ int writeOffset;

    if(tid==0) {
      writeOffset = atomicAdd(&(gq->readQueueSize), blockSize);
    }

    __syncthreads();

    gq->readQueue[writeOffset + tid] = megapixelRegister;
    
    // __shared__ ushort2 writeData[FILL_BLOCK_SIZE*FILL_BLOCK_SIZE];

    // writeData[tid] = make_ushort2(xCoord, yCoord);

    // Note that we write directly into read queue to avoid an unecessary queue swap
    // insertIntoGlobalQueue(gq->readQueue, &(gq->readQueueSize), GLOBAL_QUEUE_SIZE, writeData, FILL_BLOCK_SIZE*FILL_BLOCK_SIZE);
}

__device__ int readFromGlobalQueue(ushort2* queue, int& offset, int maxQueueSize, ushort2* buffer, int amount) {
    __shared__ int realReadAmount;

    int tid = threadIdx.x * blockDim.y + threadIdx.y;
    int blockSize = blockDim.x*blockDim.y;
    int i;

    __syncthreads();

    if(tid==0) {
        realReadAmount = amount;

        // Checking how many registers we can actually read from the queue
        if(offset + realReadAmount -1 >= maxQueueSize) {
          realReadAmount = maxQueueSize - offset;
        }

    }

    __syncthreads();

    for(i=0; blockSize*i + tid < realReadAmount; i++) {
      buffer[blockSize*i + tid] = queue[offset + blockSize*i + tid];
    }

    // Every thread must finish its reading process
    __syncthreads();

    if(tid==0) {
        // Update the reading offset
        offset += realReadAmount;
    }

    // Return how many registers were actually readed from the queue
    return realReadAmount;
}

// Must be executed by a single thread
__global__ void allocGlobalQueue(GlobalQueue* gq) {
    cudaError_t err;

    // Allocating the queues
    err = cudaMalloc(&(gq->readQueue), GLOBAL_QUEUE_SIZE*sizeof(ushort2));
    if(err) {
      printf("%s\n", cudaGetErrorString(err));
    }
    
    err = cudaMalloc(&(gq->writeQueue), GLOBAL_QUEUE_SIZE*sizeof(ushort2));
    if(err) {
      printf("%s\n", cudaGetErrorString(err));
    }

    // Initializing the queues size
    gq->readQueueSize = 0;
    gq->writeQueueSize = 0;

}

// Must be executed by a single thread
__global__ void freeGlobalQueue(GlobalQueue* gq) {
    cudaFree(gq->readQueue);
    cudaFree(gq->writeQueue);
}

__global__ void debugQueue(GlobalQueue* gq) {
  printf("Read Queue  Address: %p\n", gq->readQueue);
  printf("Read Queue Size: %d\n", gq->readQueueSize);
  printf("Write Queue Address: %p\n", gq->writeQueue);
  printf("Write Queue Size: %d\n", gq->writeQueueSize);
  printf("-------------------------------------\n");
}

__global__ void swapQueues(GlobalQueue* gq) {
  ushort2* ptrAux;
        
  // Checking for overflows
  if(gq->writeQueueSize > GLOBAL_QUEUE_SIZE) {
     gq->writeQueueSize = GLOBAL_QUEUE_SIZE;
  }

  // Swap queue sizes and reset write queue
  gq->readQueueSize = gq->writeQueueSize;
  gq->writeQueueSize = 0;

  // Swap queues content
  ptrAux = gq->readQueue;
  gq->readQueue = gq->writeQueue;
  gq->writeQueue = ptrAux;

}

__global__ void resetReadQueue(GlobalQueue* gq) {
  // Checking for overflows
  if(gq->writeQueueSize > GLOBAL_QUEUE_SIZE) {
     gq->writeQueueSize = GLOBAL_QUEUE_SIZE;
  }


  // Reseting read queue
  gq->readQueueSize = 0;
}

// --------------------------------------------------
// Queue Debug Functions
// --------------------------------------------------
__global__ void verifyQueue(GlobalQueue* gq, int* queueCounter, int lateralSize) {
  const int tid = threadIdx.x*blockDim.y + threadIdx.y;
  const int blockId = blockIdx.x*gridDim.y + blockIdx.y;
  const int numBlocks = gridDim.x*gridDim.y;
  const int blockSize = blockDim.x*blockDim.y;
        
  // Logical splitting of read queue
  const int quotient = (gq->readQueueSize)/numBlocks;
  const int remainder = (gq->readQueueSize)%numBlocks;

  // Compute the size of the queue
  int readQueueSize = quotient;
  if(blockId < remainder) {
    readQueueSize++;
  }

  // Compute the offset
  int offset = min(remainder, blockId)*(quotient + 1);
  if(blockId > remainder) {
    offset += (blockId - remainder)*quotient;
  }

  ushort2* readGlobalQueue = &(gq->readQueue[offset]);

  __shared__ ushort2 readBuffer[64];
  __shared__ int readIndex;
  int readAmount;

  if(tid==0) {
    readIndex = 0;
  }

  __syncthreads();

  while(readIndex < readQueueSize) {
    readAmount = readFromGlobalQueue(readGlobalQueue, readIndex, readQueueSize, readBuffer, blockSize);
    
    if(tid < readAmount) {
      atomicAdd(&(queueCounter[readBuffer[tid].x*lateralSize + readBuffer[tid].y]), 1);
    }
  }

  
}

void __global__ compareKernel(int* queueCounter, int lateralSide, int toCompare) {
  int myRow = blockIdx.x*blockDim.x + threadIdx.x;
  int myCol = blockIdx.y*blockDim.y + threadIdx.y;

  if(queueCounter[myRow*lateralSide + myCol] != toCompare) {
    printf("Erro na Verificacao de Queue: (%d, %d)\n", myRow, myCol);
  }
}

void testGlobalQueue() {
  GlobalQueue* gq;

  // Allocating a consistency table
  int *queueCounter;

  // Time measuring variables
  cudaEvent_t start, stop;
  float buildQueueTime;

  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  // Megapixel grid parameters
  int megapixelGridSize = 3200;

  cudaError_t err = cudaMalloc(&queueCounter, megapixelGridSize*megapixelGridSize*sizeof(int));
  if(err) {
    printf("%s\n", cudaGetErrorString(err));;
  }
  cudaMemset(queueCounter, 0, megapixelGridSize*megapixelGridSize*sizeof(int));

  // Allocate a queue
  cudaMalloc(&gq, sizeof(GlobalQueue));

  initGlobalQueue(gq);

  // Inserting some registers in the queue
  cudaEventRecord(start);
  initFillGlobalQueue<<<dim3(megapixelGridSize/16, megapixelGridSize/16), dim3(16, 16)>>>(gq);
  // initFillGlobalQueue<<<(megapixelGridSize*megapixelGridSize)/256, 256>>>(gq, megapixelGridSize);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  cudaEventElapsedTime(&buildQueueTime, start, stop);
  
  debugQueue<<<1,1>>>(gq);
  
  printf("Build Queue Time: %f\n", buildQueueTime);
  

  verifyQueue<<<2048,32>>>(gq, queueCounter, megapixelGridSize);
  printf("========Inicio da Verificação da Fila Gerada===========\n");
  compareKernel<<<dim3(megapixelGridSize/16, megapixelGridSize/16), dim3(16,16)>>>(queueCounter, megapixelGridSize, 1);
  cudaDeviceSynchronize();
  printf("========Fim da Verificação da Fila Gerada===========\n");

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(gq);
  cudaFree(queueCounter);
}
