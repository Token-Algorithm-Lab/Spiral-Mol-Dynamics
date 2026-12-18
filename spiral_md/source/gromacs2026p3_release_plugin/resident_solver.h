#pragma once
#include <cuda_runtime_api.h>
#include "resident_map.h"

struct SpiralResident;
struct SpiralResidentConfig {
    int atoms,order,mesh[3],nw,nd,ns,nsd;
    float splitC;
    const float *window,*derivative,*split,*splitDerivative,*moduli;
};
// Setup is synchronous. Coefficients/dimensions are immutable until destroy/recreate.
// Context and stream are owned by one host thread, on one CUDA device.
extern "C" int spiralResidentCreate(const SpiralResidentConfig*,cudaStream_t,SpiralResident**,
                                     char*,int);
// Input mesh positions/charges and output force must be device buffers on that device.
// Caller supplies finite mesh coordinates and charges, owns input/consumer event ordering,
// and keeps buffers live until ready. Ready covers forces, energy, virial, and device error.
// Consumer must finish before the next enqueue (including reuse of borrowed scalar buffers).
extern "C" int spiralResidentEnqueue(SpiralResident*,const float*,const float*,const float*,float*,
                                      cudaEvent_t,cudaEvent_t,char*,int);
extern "C" int spiralResidentEnqueuePhysical(SpiralResident*,const float*,const float*,const float*,float*,
    const esp::ResidentMap*,cudaEvent_t,cudaEvent_t,char*,int);
// Native GROMACS uses these two phases so the solve workload controls scalar work.
extern "C" int spiralResidentBeginPhysical(SpiralResident*,const float*,const float*,
    const float*,const esp::ResidentMap*,cudaEvent_t,char*,int);
extern "C" int spiralResidentFinish(SpiralResident*,float*,const float*,bool,cudaEvent_t,char*,int);
extern "C" int spiralResidentOutputs(SpiralResident*,const double**,const double**,const int**);
// Caller first finishes all consumers. Destroy waits on only this context's stream.
extern "C" int spiralResidentDestroy(SpiralResident*,char*,int);
