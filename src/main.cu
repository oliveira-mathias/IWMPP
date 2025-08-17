#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>
#include <cuda.h>
#include <cuda_runtime.h>
#include <opencv2/imgcodecs.hpp>

#include "globalQueue.cuh"
#include "MorphologicalReconstruction.cuh"
//#include "testCaseGenerator.cuh"

// Helper image reading debug function
bool verifica_iguais(uchar* ptr1, uchar* ptr2, int n) {
  int i;

  for(i=0; i<n; i++) {
    if(ptr1[i] != ptr2[i]) {
      return false;
    }
  }

  return true;
}

// filename must refer to a pgm image file
// Returns a pointer to GPU memory
unsigned char* loadPGMToDevice(char* filename, int& width, int &height, size_t &pitch) {
  if(strcmp(&(filename[strlen(filename)-3]), "pgm")) {
    printf("Imagem inválida\n");
    exit(1);
  }

  int i;
  unsigned char* d_imagem_row;

  // Opening the image
  FILE* imagem;
  imagem = fopen(filename, "rb");
  if(imagem==NULL) {
    printf("Falha ao ler a imagem\n");
    exit(1);
  }

  // reading buffers
  char header_buffer[1024];

  char file_type[50];
  unsigned short max_val;

  // Reading image header
  memset(header_buffer, 0, 1024);
  fgets(header_buffer, 1024, imagem);
  sscanf(header_buffer, "%s\n", file_type);

  // Reading image shape
  memset(header_buffer, 0, strlen(header_buffer));
  fgets(header_buffer, 1024, imagem);
  if(sscanf(header_buffer, "%d %d\n", &height, &width) < 2) {
    printf("Falha ao ler dimsnesões da imagem\n");
    exit(1);
  }

  // Reading the largest pixel value stored in the image 
  memset(header_buffer, 0, strlen(header_buffer));
  fgets(header_buffer, 1024, imagem);
  sscanf(header_buffer, "%hu\n", &max_val); 

  if(max_val != 255) {
    printf("16-bits pixels are not supported\n");
    exit(1);
  }

  unsigned char* d_imagem;

  cudaError_t err = cudaMallocPitch(&d_imagem, &pitch, width*sizeof(uchar), height);
  if(err) {
    printf("Error: %s\n", cudaGetErrorString(err));
    exit(1);
  }

  uchar* buffer = (unsigned char*) malloc(width*sizeof(uchar)+32);
  
  // memset(buffer, 0, width*sizeof(uchar)+32);
  // cv::Mat image = cv::imread(filename, cv::IMREAD_GRAYSCALE);

  // if(image.empty()) {
  //   printf("Falaha oa ler a imagem com opencv\n");
  // }

  // int bytes_readed = 0;
  for(i=0; i<height; i++) {
    if(fread(buffer, sizeof(unsigned char), width, imagem) < width) {
      printf("Failure while reading image content (iteration=%d)\n", i);
      exit(1);
    }
    
    d_imagem_row = (uchar*)((char*)d_imagem + i*pitch);
    err = cudaMemcpy(d_imagem_row, buffer, width*sizeof(unsigned char), cudaMemcpyHostToDevice);
    if(err) {
      printf("Error: %s\n", cudaGetErrorString(err));
      exit(1);
    }

    // if(verifica_iguais(buffer, image.data + i*image.step, width)) {
    //   printf("Linha %d lida incorretamente\n", i);
    //   break;
    // }
    //printf("Bytes readed: %d\n", bytes_readed);

  }

  // if(feof(imagem)) {
  // 	printf("O arquivo acabou\n");
  // }

  // printf("%s\n", file_type);
  // printf("%d %d\n", width, height);
  // printf("%hu\n", max_val);
  // printf("%lu\n", pitch);
  

  fclose(imagem);
  free(buffer);

  return d_imagem;
}

// This kernel should be executed by a single thread
void __global__ addWhiteBorderToMask(unsigned char* mask, size_t pitch, int size) {
  int i;

  unsigned char* line;

  // Arrumando a primeira linha
  line = (unsigned char*)(mask + 0*pitch);
  for(i=0; i<size; i++) {
    line[i] = 255;
  }
  
  // Arrumando a ultima linha
  line = (unsigned char*)(mask + (size-1)*pitch);
  for(i=0; i<size; i++) {
    line[i] = 255;
  }

  // Arrumando as colunas
  for(i=0; i<size; i++) {
    line = (unsigned char*)(mask + i*pitch);
    line[0] = 255;
    line[size-1] = 255;
  }
}


int main(int argc, char** argv) {

    // |---------------------------------------- 
    // | Queue testing
    // |----------------------------------------

    // Configurando o heap
    // configureHeapSize();
    
    // Testando a fila
    // testGlobalQueue();
    // testBuildQueueKernel();

    // |---------------------------------------- 
    // | Morphological Reconstruction execution
    // |----------------------------------------
    
    if(argc < 5) {
      printf("Insuficient number of arguments (%d/4)\n", argc-1);
      return 1;
    }

    char* marker_filename = argv[1];
    char* mask_filename = argv[2];
    const char* output_filename = argv[3];
    int usePGMLoader = atoi(argv[4]);
    int isFillHoles;

    if(argc < 6) {
      isFillHoles = 0;
    }
    else {
      isFillHoles = atoi(argv[5]);
    }

    // Image shape
    int size;
    int height;

    // Opencv image container
    cv::Mat marker_img, mask_img;
    
    // Device image pointers
    unsigned char* d_marker;
    size_t pitchMarker;
    unsigned char* d_mask;
    size_t pitchMask;
    
    // setting up device heap
    configureHeapSize();
    
    // Reading images
    // Using custom pgm image reader
    if(usePGMLoader) {
      d_marker = loadPGMToDevice(marker_filename, size, height, pitchMarker);
    }
    // Using opencv image reader
    else {
      marker_img = cv::imread(marker_filename, cv::IMREAD_GRAYSCALE);
      
      if(marker_img.empty()) {
          printf("Failed while reading marker\n");
          exit(1);
      }
      
      size = marker_img.size().width;
    
      cudaMallocPitch(&d_marker, &pitchMarker, size*sizeof(unsigned char), size);

      cudaMemcpy2D(d_marker, pitchMarker, marker_img.data, marker_img.step, size*sizeof(unsigned char), size, cudaMemcpyHostToDevice);

      // cudaMemset2D(d_marker, pitchMarker, 0, size*sizeof(unsigned char), size);
    }

    // Using custom pgm image reader
    if(usePGMLoader) {
      d_mask = loadPGMToDevice(mask_filename, size, height, pitchMask);
    }
    // Using opencv image reader
    else {
	    mask_img = cv::imread(mask_filename, cv::IMREAD_GRAYSCALE);

      if(mask_img.empty()) {
          printf("Failed while reading mask\n");
          exit(1);
      }

      cudaMallocPitch(&d_mask, &pitchMask, size*sizeof(unsigned char), size);

      cudaMemcpy2D(d_mask, pitchMask, mask_img.data, mask_img.step, size*sizeof(unsigned char), size, cudaMemcpyHostToDevice);
    }


    // For debug: Increases printf buffer size
    //cudaDeviceSetLimit(cudaLimitPrintfFifoSize, 128*1024*1024);

    // Checking whether we are performing fill holes operation
    if(isFillHoles) {
      addWhiteBorderToMask<<<1,1>>>(d_mask, pitchMask, size);
      addWhiteBorderToMask<<<1,1>>>(d_marker, pitchMarker, size);
    }
    
    // This kernel ensures that every pixel has a marker less than or equal to its mask
    clipImage<<<dim3(size/FILL_BLOCK_SIZE,size/FILL_BLOCK_SIZE), dim3(FILL_BLOCK_SIZE,FILL_BLOCK_SIZE)>>>(d_marker, d_mask, pitchMarker, pitchMask);
    cudaDeviceSynchronize();
   
    // Executing the Morphological reconstruction operation
    auto tStart = std::chrono::high_resolution_clock::now();
    MorphologicalReconstruction(d_marker, d_mask, pitchMarker, pitchMask, size);
    auto tEnd = std::chrono::high_resolution_clock::now();

    auto ms_int = std::chrono::duration_cast<std::chrono::milliseconds>(tEnd - tStart);
    printf("%ld\n", ms_int.count());
    // printf("Tempo de execução: %ld\n", ms_int.count());
    // printf("%ld\n", ms_int.count());

    // Output image container
    cv::Mat output_img(cv::Size(size, size), CV_8UC1);

    // Copy the result back from device
    cudaMemcpy2D(output_img.data, output_img.step, d_marker, pitchMarker, size*sizeof(unsigned char), size, cudaMemcpyDeviceToHost);

    // Writing the result image in disk
    cv::imwrite(output_filename, output_img);

    // Freeing malloced memory
    cudaFree(d_marker);
    cudaFree(d_mask);

}
