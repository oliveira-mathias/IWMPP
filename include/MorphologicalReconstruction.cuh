#ifndef MORPHOLOGICAL_RECONSTRUCTION_HPP
#define MORPHOLOGICAL_RECONSTRUCTION_HPP

#include <stdio.h>
#include <chrono>
#include "globalQueue.cuh"

#define MEGAPIXEL_SIZE 32
#define BUFFER_SIZE 256

// Prefix Sum
#define PS_BLOCK_SIZE_ROOT 32
#define PS_BLOCK_SIZE 1024
#define LOG_PS_BLOCK_SIZE 10


// Returns whether any pixel value was updated
bool __device__ XForwardPropagation(unsigned char mp_marker[MEGAPIXEL_SIZE+2][MEGAPIXEL_SIZE+2], 
                                unsigned char mp_mask[MEGAPIXEL_SIZE+2][MEGAPIXEL_SIZE+2]);

bool __device__ XBackwardPropagation(unsigned char mp_marker[MEGAPIXEL_SIZE+2][MEGAPIXEL_SIZE+2], 
                                unsigned char mp_mask[MEGAPIXEL_SIZE+2][MEGAPIXEL_SIZE+2]);

bool __device__ YUpwardPropagation(unsigned char mp_marker[MEGAPIXEL_SIZE+2][MEGAPIXEL_SIZE+2], 
                                unsigned char mp_mask[MEGAPIXEL_SIZE+2][MEGAPIXEL_SIZE+2]);

bool __device__ YDownwardPropagation(unsigned char mp_marker[MEGAPIXEL_SIZE+2][MEGAPIXEL_SIZE+2], 
                                unsigned char mp_mask[MEGAPIXEL_SIZE+2][MEGAPIXEL_SIZE+2]);


void __global__ MorphologicalReconstructionKernel(GlobalQueue* gq, volatile unsigned char* marker, unsigned char* mask, 
            size_t pitchMarker, size_t pitchMask, int size, int* memLeak, char* bitmap, size_t pitchBitmap);

// Synchronous procedure
void MorphologicalReconstruction(unsigned char* marker, unsigned char* mask, 
            size_t pitchMarker, size_t pitchMask, int size);

// Kernel used to ensure that for every pixel p, marker[p] <= mask[p]
void __global__ clipImage(unsigned char* marker, unsigned char* mask, size_t pitchMarker, size_t pitchMask);

void testBuildQueueKernel();

void __global__ buildReadQueueFromBitmap(GlobalQueue* gq, char* bitmap, size_t bitmap_pitch, int direction);

#endif
