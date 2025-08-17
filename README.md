# IWMPP

This repository contains the code of the Irregular Wavefront Megapixel Propagation Pattern - IWMPP.

- To compile this project is necessary to manually update the Makefile. More preciselly, it is necessary to manually set the path to OpenCV, nvcc, g++ and specify the compute capability of the target device.
- It is also necessary to manually set the maximum occupancy for the target device. This can be done by updating the variable ``maximumBlockOccupancy`` (of the procedure **MorphologicalReconstruction** that is contained in the file ``src/MorphologicalReconstruction.cu``) to the maximum number of active thread blocks that the target device can comport simultaneously. 
- The executable built with ``make occ`` wil help to compute this occupancy. Note that the variable ``maximumBlockOccupancy`` corresponds to the total number of thread blocks that will be dispatched in the execution and not to the number of active thread blocks per SM.
- If the makefile presents an error try to clean the enviroment using ``make clean`` before building occ or exec.
