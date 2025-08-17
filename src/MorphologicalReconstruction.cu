#include "MorphologicalReconstruction.cuh"

bool __device__ XForwardPropagation(unsigned char mp_marker[MEGAPIXEL_SIZE+2][MEGAPIXEL_SIZE+2], 
                                unsigned char mp_mask[MEGAPIXEL_SIZE+2][MEGAPIXEL_SIZE+2]) 
{
    int tid = threadIdx.x;
    int elementsUpdated = 0;
    int j;

    for(j=0; j<MEGAPIXEL_SIZE+1; j++){
        if((mp_marker[tid+1][j] > mp_marker[tid+1][j+1]) and (mp_marker[tid+1][j+1] < mp_mask[tid+1][j+1])) {
            mp_marker[tid+1][j+1] = min(mp_marker[tid+1][j], mp_mask[tid+1][j+1]);
            elementsUpdated = 1;
        }
    }

    // Check if any pixel was updated
    elementsUpdated = __syncthreads_or(elementsUpdated);

    return (elementsUpdated != 0);
}

bool __device__ XBackwardPropagation(unsigned char mp_marker[MEGAPIXEL_SIZE+2][MEGAPIXEL_SIZE+2], 
                                unsigned char mp_mask[MEGAPIXEL_SIZE+2][MEGAPIXEL_SIZE+2]) 
{
    int tid = threadIdx.x;
    int elementsUpdated = 0;
    int j;

    for(j=MEGAPIXEL_SIZE+1; j>0; j--){
        if(mp_marker[tid+1][j] > mp_marker[tid+1][j-1] and mp_marker[tid+1][j-1] < mp_mask[tid+1][j-1]) {
            mp_marker[tid+1][j-1] = min(mp_marker[tid+1][j], mp_mask[tid+1][j-1]);
            elementsUpdated = 1;
        }
    }

    // Check if any pixel was updated
    elementsUpdated = __syncthreads_or(elementsUpdated);

    return (elementsUpdated != 0);
}

bool __device__ YUpwardPropagation(unsigned char mp_marker[MEGAPIXEL_SIZE+2][MEGAPIXEL_SIZE+2], 
                                unsigned char mp_mask[MEGAPIXEL_SIZE+2][MEGAPIXEL_SIZE+2])
{
    int tid = threadIdx.x;
    int elementsUpdated = 0;
    int i;

    for(i=MEGAPIXEL_SIZE+1; i>0; i--){
        if(mp_marker[i][tid+1] > mp_marker[i-1][tid+1] and mp_marker[i-1][tid+1] < mp_mask[i-1][tid+1]) {
            mp_marker[i-1][tid+1] = min(mp_marker[i][tid+1], mp_mask[i-1][tid+1]);
            elementsUpdated = 1;
        }
    }

    // Check if any pixel was updated
    elementsUpdated = __syncthreads_or(elementsUpdated);

    return (elementsUpdated != 0);   
}

bool __device__ YDownwardPropagation(unsigned char mp_marker[MEGAPIXEL_SIZE+2][MEGAPIXEL_SIZE+2], 
                                unsigned char mp_mask[MEGAPIXEL_SIZE+2][MEGAPIXEL_SIZE+2])
{
    int tid = threadIdx.x;
    int elementsUpdated = 0;
    int i;

    for(i=0; i<MEGAPIXEL_SIZE+1; i++){
        if(mp_marker[i][tid+1] > mp_marker[i+1][tid+1] and mp_marker[i+1][tid+1] < mp_mask[i+1][tid+1]) {
            mp_marker[i+1][tid+1] = min(mp_marker[i][tid+1], mp_mask[i+1][tid+1]);
            elementsUpdated = 1;
        }
    }

    // Check if any pixel was updated
    elementsUpdated = __syncthreads_or(elementsUpdated);

    return (elementsUpdated != 0);
}

// An overflow may happe if the image being processd has height or width of at least 65536 megapixels
void __global__ MorphologicalReconstructionKernel(GlobalQueue* gq, volatile unsigned char* marker, unsigned char* mask, 
            size_t pitchMarker, size_t pitchMask, int size, int* memLeak, char* bitmap, size_t pitchBitmap)
{
    // Assume a thread block of shape (1,32)
    int tid = threadIdx.x;
    int blockId = blockIdx.x;
    int numBlocks = gridDim.x;

    volatile unsigned char* markerRow;
    unsigned char* maskRow;
    __shared__ unsigned char mp_marker[MEGAPIXEL_SIZE+2][MEGAPIXEL_SIZE+2];
    __shared__ unsigned char mp_mask[MEGAPIXEL_SIZE+2][MEGAPIXEL_SIZE+2];

    // Global queue variables
    __shared__ ushort2 readBuffer[BUFFER_SIZE];
    
    // Auxiliary variables
    __shared__ int readOffset;
    int readedAmount;
    char* bitmapRow;
    int currentRegister;

    // Read queue
    ushort2* readGlobalQueue;
    int readQueueSize;

    int i, j;

    // Propagation flag
    int elementsUpdated;


    // Write back to memory variables
    int rowOffset = tid/(MEGAPIXEL_SIZE/4); 
    int wordOffset = (tid%(MEGAPIXEL_SIZE/4))*4;
    unsigned int val, assumed;
    unsigned char* valAsChar = (unsigned char*) &val;

    int countElementsUpdated;

    // Initializing TB queue
    if(tid==0) {
        readOffset = 0;
    }

    const int quotient = (gq->readQueueSize)/numBlocks;
    const int remainder = (gq->readQueueSize)%numBlocks;
    
    readQueueSize = quotient;
    if(blockId < remainder) {
        readQueueSize++;
    }

    int offset = min(remainder, blockId)*(quotient + 1);
    if(blockId > remainder) {
        offset += (blockId - remainder)*quotient;
    }

    readGlobalQueue = &(gq->readQueue[offset]);

    __syncthreads();

    
    // Porcessing global read queue's megapixels
    while(readedAmount = readFromGlobalQueue(readGlobalQueue, readOffset, readQueueSize, readBuffer, BUFFER_SIZE)) {

        // Processing the registers in TB read queue
        for(currentRegister=0; currentRegister<readedAmount; currentRegister++) {


            // Fecthing MP content
            #pragma unroll
            for(i=0; i<MEGAPIXEL_SIZE; i++) {
                markerRow = (volatile unsigned char*)((char*)marker + (MEGAPIXEL_SIZE*readBuffer[currentRegister].x + i) * pitchMarker);
                maskRow = (unsigned char*)((char*)mask + (MEGAPIXEL_SIZE*readBuffer[currentRegister].x + i) * pitchMask);

                mp_marker[i+1][tid+1] = markerRow[MEGAPIXEL_SIZE*readBuffer[currentRegister].y + tid];
                mp_mask[i+1][tid+1] = maskRow[MEGAPIXEL_SIZE*readBuffer[currentRegister].y + tid];

            }

            // Fetching superior lateral
            if(readBuffer[currentRegister].x > 0) {
                // Pointer to above MP
                markerRow = (volatile unsigned char*)((char*)marker + (MEGAPIXEL_SIZE*readBuffer[currentRegister].x - 1) * pitchMarker);
                maskRow = (unsigned char*)((char*)mask + (MEGAPIXEL_SIZE*readBuffer[currentRegister].x - 1) * pitchMask);

                mp_marker[0][tid+1] = markerRow[MEGAPIXEL_SIZE*readBuffer[currentRegister].y + tid];
                mp_mask[0][tid+1] = maskRow[MEGAPIXEL_SIZE*readBuffer[currentRegister].y + tid];
            }
            else {
                // Setting a neutral value
                mp_marker[0][tid+1] = 0;
                mp_mask[0][tid+1] = 0;
            }

            // Fetching inferior lateral
            if(readBuffer[currentRegister].x < (size/MEGAPIXEL_SIZE)-1) {
                markerRow = (volatile unsigned char*)((char*)marker + (MEGAPIXEL_SIZE*(readBuffer[currentRegister].x + 1)) * pitchMarker);
                maskRow = (unsigned char*)((char*)mask + (MEGAPIXEL_SIZE*(readBuffer[currentRegister].x + 1)) * pitchMask);

                mp_marker[MEGAPIXEL_SIZE+1][tid+1] = markerRow[MEGAPIXEL_SIZE*readBuffer[currentRegister].y + tid];
                mp_mask[MEGAPIXEL_SIZE+1][tid+1] = maskRow[MEGAPIXEL_SIZE*readBuffer[currentRegister].y + tid];
            }
            else {
                mp_marker[MEGAPIXEL_SIZE+1][tid+1] = 0;
                mp_mask[MEGAPIXEL_SIZE+1][tid+1] = 0;
            }

            // Fetching right lateral
            if(readBuffer[currentRegister].y < (size/MEGAPIXEL_SIZE)-1) {
                markerRow = (volatile unsigned char*)((char*)marker + (MEGAPIXEL_SIZE*readBuffer[currentRegister].x + tid) * pitchMarker);
                maskRow = (unsigned char*)((char*)mask + (MEGAPIXEL_SIZE*readBuffer[currentRegister].x + tid) * pitchMask);

                mp_marker[tid+1][MEGAPIXEL_SIZE+1] = markerRow[MEGAPIXEL_SIZE*(readBuffer[currentRegister].y+1)];
                mp_mask[tid+1][MEGAPIXEL_SIZE+1] = maskRow[MEGAPIXEL_SIZE*(readBuffer[currentRegister].y+1)];
            }
            else {
                mp_marker[tid+1][MEGAPIXEL_SIZE+1] = 0;
                mp_mask[tid+1][MEGAPIXEL_SIZE+1] = 0;
            }

            // Fetching left lateral
            if(readBuffer[currentRegister].y > 0) {
                markerRow = (volatile unsigned char*)((char*)marker + (MEGAPIXEL_SIZE*readBuffer[currentRegister].x + tid) * pitchMarker);
                maskRow = (unsigned char*)((char*)mask + (MEGAPIXEL_SIZE*readBuffer[currentRegister].x + tid) * pitchMask);

                mp_marker[tid+1][0] = markerRow[MEGAPIXEL_SIZE*readBuffer[currentRegister].y - 1];
                mp_mask[tid+1][0] = maskRow[MEGAPIXEL_SIZE*readBuffer[currentRegister].y - 1];
            }
            else {
                mp_marker[tid+1][0] = 0;
                mp_mask[tid+1][0] = 0;
            }

            // Setting MP corners to a neutral value
            if(tid==0) {
                mp_marker[0][0] = 0;
                mp_marker[0][MEGAPIXEL_SIZE+1] = 0;
                mp_marker[MEGAPIXEL_SIZE+1][0] = 0;
                mp_marker[MEGAPIXEL_SIZE+1][MEGAPIXEL_SIZE+1] = 0;
            }
            if(tid==1) {
                mp_mask[0][0] = 0;
                mp_mask[0][MEGAPIXEL_SIZE+1] = 0;
                mp_mask[MEGAPIXEL_SIZE+1][0] = 0;
                mp_mask[MEGAPIXEL_SIZE+1][MEGAPIXEL_SIZE+1] = 0;
            }

            
	    // Syncing for shared memory consistency
	    __syncthreads();

            // Analogue to SR propagation paradigm
            do{
                elementsUpdated = XForwardPropagation(mp_marker, mp_mask);
                elementsUpdated = YDownwardPropagation(mp_marker, mp_mask) or elementsUpdated;
                elementsUpdated = XBackwardPropagation(mp_marker, mp_mask) or elementsUpdated;
                elementsUpdated = YUpwardPropagation(mp_marker, mp_mask) or elementsUpdated;
            }while(elementsUpdated);


            // Writing the result back to global memory
            // Main block of MP
            countElementsUpdated = 0;
            #pragma unroll
            for(i=0; i<MEGAPIXEL_SIZE; i+=4) {
                markerRow = (volatile unsigned char*)((char*)marker + (MEGAPIXEL_SIZE*readBuffer[currentRegister].x + i + rowOffset) * pitchMarker);

                // Read current content of global memory
                val = *((unsigned int*)(&(markerRow[readBuffer[currentRegister].y*MEGAPIXEL_SIZE + wordOffset])));
                do{
                    elementsUpdated = 0;
                    assumed = val;
                    // We check if any pixel was updated
                    // We assume that an int can hold 4 chars
                    for(j=0; j<4; j++) {
                        if(mp_marker[i+rowOffset+1][wordOffset +j+1] > valAsChar[j]) {
                            valAsChar[j] = mp_marker[i+rowOffset+1][wordOffset +j+1];
                            elementsUpdated = 1;
                        }
                    }
 
                    if(!elementsUpdated) {
                        break;
                    }

                    // Write atomically the pixels in global memory
                    val = atomicCAS((unsigned int*)(&(markerRow[readBuffer[currentRegister].y*MEGAPIXEL_SIZE + wordOffset])), assumed, val);
                } while(val != assumed);
                countElementsUpdated += elementsUpdated;
            }


            // Check if this MP must be reinserted in global queue
            countElementsUpdated = __syncthreads_or(countElementsUpdated);
            // if(tid==0 and countElementsUpdated) {
            if(countElementsUpdated) {
                // writeBuffer[writeSize++] = readBuffer[currentRegister];
                bitmapRow = (bitmap + pitchBitmap*readBuffer[currentRegister].x);
                bitmapRow[readBuffer[currentRegister].y] = 1;
            }

            // Superior Lateral
            elementsUpdated = 0;
            if(tid<(MEGAPIXEL_SIZE/4) and readBuffer[currentRegister].x > 0) {
                // Pointer to the row above the MP
                markerRow = (volatile unsigned char*)((char*)marker + (MEGAPIXEL_SIZE*readBuffer[currentRegister].x - 1) * pitchMarker);

                val = *((unsigned int*)(&(markerRow[readBuffer[currentRegister].y*MEGAPIXEL_SIZE + wordOffset])));
                do{
                    elementsUpdated = 0;
                    assumed = val;
                    
		    for(j=0; j<4; j++) {
                        if(mp_marker[0][wordOffset +j+1] > valAsChar[j]) {
                            valAsChar[j] = mp_marker[0][wordOffset +j+1];
                            elementsUpdated = 1;
                        }
                    }

                    if(!elementsUpdated) {
                        break;
                    }

                    val = atomicCAS((unsigned int*)(&(markerRow[readBuffer[currentRegister].y*MEGAPIXEL_SIZE + wordOffset])), assumed, val);
                } while(val != assumed);

            }


            countElementsUpdated = __syncthreads_or(elementsUpdated);
            // if(tid==0 and countElementsUpdated) {
            if(countElementsUpdated) {
                // writeBuffer[writeSize++] = readBuffer[currentRegister];
                // writeBuffer[writeSize - 1].x -= 1;
                bitmapRow = (bitmap + pitchBitmap*(readBuffer[currentRegister].x - 1));
                bitmapRow[readBuffer[currentRegister].y] = 1;
                // globalQueueWriteBuffer[totalToWrite++] = make_int2(globalQueueReadBuffer.x-1, globalQueueReadBuffer.y);
            }

                  
            // Inferior Lateral
            elementsUpdated = 0;
            if(tid<(MEGAPIXEL_SIZE/4) and readBuffer[currentRegister].x < (size/MEGAPIXEL_SIZE)-1) {
                // Pointer to the row below the MP
                markerRow = (volatile unsigned char*)((char*)marker + (MEGAPIXEL_SIZE*(readBuffer[currentRegister].x+1)) * pitchMarker);

                val = *((unsigned int*)(&(markerRow[readBuffer[currentRegister].y*MEGAPIXEL_SIZE + wordOffset])));
                do{
                    elementsUpdated = 0;
                    assumed = val;
                    
		    for(j=0; j<4; j++) {
                        if(mp_marker[MEGAPIXEL_SIZE+1][wordOffset +j+1] > valAsChar[j]) {
                            valAsChar[j] = mp_marker[MEGAPIXEL_SIZE+1][wordOffset +j+1];
                            elementsUpdated = 1;
                        }
                    }

                    if(!elementsUpdated) {
                        break;
                    }

                    val = atomicCAS((unsigned int*)(&(markerRow[readBuffer[currentRegister].y*MEGAPIXEL_SIZE + wordOffset])), assumed, val);
                } while(val != assumed);

            }

            countElementsUpdated = __syncthreads_or(elementsUpdated);

            // if(tid==0 and countElementsUpdated) {
            if(countElementsUpdated) {
                // writeBuffer[writeSize++] = readBuffer[currentRegister];
                // writeBuffer[writeSize - 1].x += 1;
                bitmapRow = (bitmap + pitchBitmap*(readBuffer[currentRegister].x + 1));
                bitmapRow[readBuffer[currentRegister].y] = 1;
                // globalQueueWriteBuffer[totalToWrite++] = make_int2(globalQueueReadBuffer.x+1, globalQueueReadBuffer.y);
            }

            // Left lateral
            if(readBuffer[currentRegister].y > 0) {
                // Pointer to threads row
                markerRow = (volatile unsigned char*)((char*)marker + (MEGAPIXEL_SIZE*readBuffer[currentRegister].x + tid) * pitchMarker);
                
                val = *((unsigned int*)(&(markerRow[readBuffer[currentRegister].y*MEGAPIXEL_SIZE - 4])));
                do {
                    elementsUpdated = 0;
                    assumed = val;
                    
		    if(mp_marker[tid+1][0] > valAsChar[3]) {
                        valAsChar[3] = mp_marker[tid+1][0];
                        elementsUpdated = 1;
                    }
                    else {
                        break;
                    }

                    val = atomicCAS((unsigned int*)(&(markerRow[readBuffer[currentRegister].y*MEGAPIXEL_SIZE - 4])), assumed, val);
                } while(assumed != val);

                countElementsUpdated = __syncthreads_or(elementsUpdated);

                // if(tid==0 and countElementsUpdated) {
                if(countElementsUpdated) {
                    // writeBuffer[writeSize++] = readBuffer[currentRegister];
                    // writeBuffer[writeSize - 1].y -= 1;
                    bitmapRow = (bitmap + pitchBitmap*readBuffer[currentRegister].x);
                    bitmapRow[readBuffer[currentRegister].y - 1] = 1;
                    // globalQueueWriteBuffer[totalToWrite++] = make_int2(globalQueueReadBuffer.x, globalQueueReadBuffer.y-1);
                }
            }

            // Right Lateral
            if(readBuffer[currentRegister].y < (size/MEGAPIXEL_SIZE)-1) {
                // Pointer to threads row
                markerRow = (volatile unsigned char*)((char*)marker + (MEGAPIXEL_SIZE*readBuffer[currentRegister].x + tid) * pitchMarker);
                
                val = *((unsigned int*)(&(markerRow[(readBuffer[currentRegister].y+1)*MEGAPIXEL_SIZE])));
                do {
                    elementsUpdated = 0;
                    assumed = val;
                    
		    if(mp_marker[tid+1][MEGAPIXEL_SIZE+1] > valAsChar[0]) {
                        valAsChar[0] = mp_marker[tid+1][MEGAPIXEL_SIZE+1];
                        elementsUpdated = 1;
                    }
                    else {
                        break;
                    }

                    val = atomicCAS((unsigned int*)(&(markerRow[(readBuffer[currentRegister].y+1)*MEGAPIXEL_SIZE])), assumed, val);
                } while(assumed != val);

                countElementsUpdated = __syncthreads_or(elementsUpdated);

                // if(tid==0 and countElementsUpdated) {
                if(countElementsUpdated) {
                    // writeBuffer[writeSize++] = readBuffer[currentRegister];
                    // writeBuffer[writeSize - 1].y += 1;
                    bitmapRow = (bitmap + pitchBitmap*readBuffer[currentRegister].x);
                    bitmapRow[readBuffer[currentRegister].y + 1] = 1;
                    // globalQueueWriteBuffer[totalToWrite++] = make_int2(globalQueueReadBuffer.x, globalQueueReadBuffer.y+1);
                }
            }


            // Everybody must finish the loop iteration
            __syncthreads();
        }

    }


}

// Debug Kernel: Must be executed by a single thread
void __global__ printReadQueueu(GlobalQueue* gq) {
    int i;


    // Print the size of the queue
    printf("%d\n", gq->readQueueSize);

    // Print the content of the queue
    for(i=0; i<gq->readQueueSize; i++) {
        printf("(%d, %d) ", gq->readQueue[i].x, gq->readQueue[i].y);
    }

    printf("\n");
}

// Debug Kernel
void __global__ verifyConstantMatrix(int* matrix, size_t matrix_pitch, int constant, int* result) {
  int myRow = blockIdx.x*blockDim.x + threadIdx.x;
  int myCol = blockIdx.y*blockDim.y + threadIdx.y;

  int* matrixRow = (int*) ((char*)matrix + myRow*matrix_pitch);

  if(matrixRow[myCol] != constant) {
    atomicAdd(result, 1);
  }

}

// Function that performs in-place prefix sum on an array
void __device__ prefixSum(unsigned short buffer[PS_BLOCK_SIZE]) {
  int tid = threadIdx.x * blockDim.y + threadIdx.y;

  int i;
  int currPow;
  unsigned short aux;

  // UP-Sweep phase
  for(i=1, currPow=2; i<LOG_PS_BLOCK_SIZE; i++, currPow <<= 1) {
    // Check if the thread is active in this iteration
    if((tid & (currPow-1)) == currPow-1) {
      buffer[tid] = buffer[tid] + buffer[tid - currPow/2];
    }

    // Syncing for shared memory consistency
    __syncthreads();
  }

  // Reseting array's last position
  if(tid==PS_BLOCK_SIZE-1) {
    buffer[PS_BLOCK_SIZE-1] = 0;
  }

  //__syncthreads();

  // DOWN-Sweep phase
  for(i=LOG_PS_BLOCK_SIZE, currPow=(1<<LOG_PS_BLOCK_SIZE); i>0; i--, currPow >>= 1) {
    if((tid & (currPow-1)) == currPow-1) {
      aux = buffer[tid - currPow/2];
      buffer[tid - currPow/2] = buffer[tid];
      buffer[tid] = buffer[tid] + aux; 
    }
      
    // Syncing for shared memory consistency
    __syncthreads();
  }
}

// Assumes that read queue is empty
// Assumes that the bitmap is properly filled
// direction argument indicates whether the queue will be built using raster (direction=0) 
// or anti-raster (direction=1) propagation pattern
void __global__ buildReadQueueFromBitmap(GlobalQueue* gq, char* bitmap, size_t bitmap_pitch, int direction) {
  
  const int xCoord = blockDim.x * blockIdx.x + threadIdx.x;
  const int yCoord = blockDim.y * blockIdx.y + threadIdx.y;
  const ushort2 megapixelRegister = make_ushort2(xCoord, yCoord);

  const int tid = threadIdx.x * blockDim.y + threadIdx.y;
  int PS_id = tid;

  if(direction) {
    PS_id = blockDim.x*blockDim.y -1 - tid;
  }

  int registerCount;

  __shared__ int writeOffset;
  __shared__ unsigned short PS_buffer[PS_BLOCK_SIZE];
  __shared__ ushort2 writeBuffer[PS_BLOCK_SIZE];

  // All threads read from the bitmap its corresponding MP
  char* bitmap_row = (bitmap + xCoord*bitmap_pitch);
  const short MP_result = bitmap_row[yCoord];

  // Building the prefix sum buffer
  PS_buffer[PS_id] = MP_result;
  
  // Check if any megapixel of this tile must be written in the read queue
  registerCount = __syncthreads_count(MP_result);

  if(!registerCount) {
    return;
  }

  // Thread 0 allocates the necessary memory positions in the read queue
  if(tid==0) {
    writeOffset = atomicAdd(&(gq->readQueueSize), registerCount);
  }

  __syncwarp(0xffffffff);
  // __syncthreads();

  prefixSum(PS_buffer);

  // Writing contiguously on write buffer
  if(MP_result) {
    writeBuffer[PS_buffer[PS_id]] = megapixelRegister; 
  }

  // Syncing for shared memory consistency
  __syncthreads();
  
  // Writing contiguously on read queue
  if(tid < registerCount) {
    gq->readQueue[writeOffset + tid] = writeBuffer[tid];
  }

  // __syncwarp(0xffffffff);
  // Reseting the bitmap
  // if(__reduce_or_sync(0xffffffff, MP_result)) {
  bitmap_row[yCoord] = 0;
  // }
}

// Debug function
void testBuildQueueKernel() {
  int size = 3200;

  GlobalQueue *gq;

  char *bitmap;
  size_t bitmap_pitch;

  cudaEvent_t start, stop;
  float time;

  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  // Bitmap's initialization
  cudaMallocPitch(&bitmap, &bitmap_pitch, size, size);
  cudaMemset2DAsync(bitmap, bitmap_pitch, 1, size, size);
  
  // Queue's initialization
  cudaMalloc(&gq, sizeof(GlobalQueue));
  initGlobalQueue(gq);

  
  // Allocating a counter for consistency checking
  int *queueCounter;
  
  cudaError_t err = cudaMalloc(&queueCounter, size*size*sizeof(int));
  if(err) {
    printf("%s\n", cudaGetErrorString(err));;
  }
  cudaMemset(queueCounter, 0, size*size*sizeof(int));

  debugQueue<<<1,1>>>(gq);
  
  cudaEventRecord(start);
  // buildReadQueueFromBitmap<<<dim3(size/8, size/32), dim3(8, 32)>>>(gq, bitmap, bitmap_pitch, 1);
  initFillGlobalQueue<<<dim3(size/16,size/16), 
               dim3(16, 16)>>>(gq);
  // buildReadQueueFromBitmap<<<dim3(size/4, size/4), dim3(4, 4)>>>(gq, bitmap, bitmap_pitch, 0);
  // clearHashAndResetWriteQueue<<<2048, 32>>>(gq, flags, flags_pitch);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  cudaEventElapsedTime(&time, start, stop);

  debugQueue<<<1,1>>>(gq);
  cudaDeviceSynchronize();


  verifyQueue<<<2048,32>>>(gq, queueCounter, size);
  printf("========Starting Verification===========\n");
  compareKernel<<<dim3(size/16, size/16), dim3(16,16)>>>(queueCounter, size, 1);
  cudaDeviceSynchronize();
  printf("========Finished Verification===========\n");
  
  printf("buildQueueTime = %f\n", time);
  
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
}

// Assumes the image is square
// Assume that the dimensions of the image are multiples of MEGAPIXEL_SIZE
void MorphologicalReconstruction(unsigned char* marker, unsigned char* mask, 
            size_t pitchMarker, size_t pitchMask, int size)
{
    int blockSize = MEGAPIXEL_SIZE;
    int maximumBlockOccupancy = 3456;
    int gridSize = maximumBlockOccupancy;
    

    int iteracao = 1;

    // Allocating the bitmap for the megapixel grid
    char* flags;
    size_t flags_pitch;
    cudaMallocPitch(&flags, &flags_pitch, (size/MEGAPIXEL_SIZE)*sizeof(char), (size/MEGAPIXEL_SIZE));
    cudaMemset2DAsync(flags, flags_pitch, 0, (size/MEGAPIXEL_SIZE)*sizeof(char), (size/MEGAPIXEL_SIZE));

    int megapixelGridSize = size/MEGAPIXEL_SIZE;
    
    GlobalQueue *gq;
    int readQueueSize;

    int hMemLeak;
    int* dMemLeak;

    // Initializing queue overflow mechanisms
    cudaMalloc(&dMemLeak, sizeof(int)); 

    // Initializing the global queue
    cudaMalloc(&gq, sizeof(GlobalQueue));

    initGlobalQueue(gq);


    do{
        // Initializing the queue content, overflow variable and queue size
	cudaMemset(dMemLeak, 0, sizeof(int));
        initFillGlobalQueue<<<dim3(megapixelGridSize/PS_BLOCK_SIZE_ROOT,megapixelGridSize/PS_BLOCK_SIZE_ROOT), 
                     dim3(PS_BLOCK_SIZE_ROOT, PS_BLOCK_SIZE_ROOT)>>>(gq);
        readQueueSize = megapixelGridSize*megapixelGridSize; 
        
        // Computing the Morphological Reconstruction
        while(readQueueSize > 0) {
            gridSize = min(readQueueSize, maximumBlockOccupancy);
            
            MorphologicalReconstructionKernel<<<gridSize, blockSize>>>(gq, marker, mask, pitchMarker, pitchMask, size, dMemLeak, flags, flags_pitch);
            
	    cudaMemsetAsync(&(gq->readQueueSize), 0, sizeof(int));
            
	    buildReadQueueFromBitmap<<<dim3(megapixelGridSize/PS_BLOCK_SIZE_ROOT, megapixelGridSize/PS_BLOCK_SIZE_ROOT), dim3(PS_BLOCK_SIZE_ROOT, PS_BLOCK_SIZE_ROOT)>>>(gq, flags, flags_pitch, iteracao%2);
            
            iteracao ^= 1;
            
	    cudaMemcpy(&readQueueSize, &(gq->readQueueSize), sizeof(int), cudaMemcpyDeviceToHost);
        }


        // Checking for overflow
        cudaMemcpy(&hMemLeak, dMemLeak, sizeof(int), cudaMemcpyDeviceToHost);
        printf("MemLeak: %d\n", hMemLeak);

    } while(hMemLeak);
    
    // Freeing device memory
    freeGlobalQueue<<<1,1>>>(gq);
    cudaDeviceSynchronize();

}


// Kernel used to ensure that for every pixel p, marker[p] <= mask[p]
void __global__ clipImage(unsigned char* marker, unsigned char* mask, size_t pitchMarker, size_t pitchMask) {
    int myRow = blockIdx.x * blockDim.x + threadIdx.x;
    int myCol = blockIdx.y * blockDim.y + threadIdx.y;

    unsigned char* markerRow =  (unsigned char*)((char*)marker + (myRow) * pitchMarker);
    unsigned char* maskRow =  (unsigned char*)((char*)mask + (myRow) * pitchMask);

    markerRow[myCol] = min(markerRow[myCol], maskRow[myCol]);

}
