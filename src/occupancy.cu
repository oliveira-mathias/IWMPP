#include <iostream>
#include <cuda.h>
#include <cuda_runtime.h>

#include "globalQueue.cuh"
#include "MorphologicalReconstruction.cuh"

int main() {
  int deviceId = 0;
  cudaDeviceProp dev;

  cudaError_t err;

  err = cudaGetDeviceProperties(&dev, deviceId);
  if(err) {
    std::cout << cudaGetErrorString(err) << std::endl;
    exit(1);
  }

  std::cout << "Device Data" << std::endl;
  std::cout << "Device: " << dev.name << std::endl;;
  std::cout << "Compute Capability: " << dev.major << "." << dev.minor << std::endl;
  std::cout << "Multiprocessor count: " << dev.multiProcessorCount << std::endl;
  std::cout << "Max threads per SM: " << dev.maxThreadsPerMultiProcessor << std::endl;
  std::cout << "Warp size: " << dev.warpSize << std::endl;
  std::cout << "------------------------------------------------" << std::endl;

  cudaFuncAttributes kernelData;
  int maxActiveBlocks;

  std::cout << "Kernel: MorphologicalReconstructionKernel" << std::endl;
  int blocksize = MEGAPIXEL_SIZE;
  int dynamicSharedMemory = 0;

  err = cudaFuncGetAttributes(&kernelData, (const void*) MorphologicalReconstructionKernel);
  if(err) {
    std::cout << cudaGetErrorString(err) << std::endl;
    exit(1);
  }

  std::cout << "Registers per thread: " << kernelData.numRegs << std::endl; 
  std::cout << "Static Shared Memory per block (bytes): " << kernelData.sharedSizeBytes << std::endl; 
  std::cout << "Const memory per block (bytes): " << kernelData.constSizeBytes << std::endl; 
  
  err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxActiveBlocks, MorphologicalReconstructionKernel,
            blocksize, dynamicSharedMemory);
  if(err) {
    std::cout << cudaGetErrorString(err) << std::endl;
    exit(1);
  }

  std::cout << "------------------------------------------------" << std::endl;
  std::cout << "Occupancy Report" << std::endl;
  std::cout << "Max Active Blocks per SM: " << maxActiveBlocks << std::endl;
  return 0;
}
