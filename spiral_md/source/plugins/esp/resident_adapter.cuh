#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include "resident_map.h"

namespace esp {
// Borrowed device buffers; caller owns lifetime and cross-stream events.
// Single-rank orthorhombic mapping only. Tables come from GROMACS, not a new PBC rule.

__global__ void residentCoordinates(int n,const float* xyz,float* meshPosition,
                                    ResidentMap map,int* error,bool checkFastWrap) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=3*n)return;
    int axis=i%3;
    float t=__fmul_rn(float(map.mesh[axis]),
                     __fadd_rn(__fmul_rn(xyz[i],map.reciprocalBox[axis]),map.shift));
    if(!isfinite(t) || t<0 || t>=map.tableSize[axis]){
        atomicExch(error,1);meshPosition[i]=0;return;
    }
    int k=int(t),anchor=map.index[axis][k];
    float fraction=__fsub_rn(t,float(k));
    if(axis!=2){
        float correction=map.fractionShift[axis][k];
        if(checkFastWrap && (!isfinite(correction) || fabsf(correction)>=1.f)){
            atomicExch(error,1);meshPosition[i]=0;return;
        }
        fraction=__fadd_rn(fraction,correction);
    }
    if(anchor<0 || anchor>=map.mesh[axis] || !isfinite(fraction)){
        atomicExch(error,1);meshPosition[i]=0;return;
    }
    meshPosition[i]=__fadd_rn(float(anchor),fraction);
}

// Write a dedicated reciprocal buffer, never overwrite total MD forces.
__global__ void residentForces(int n,const float* scaledForce,float* reciprocalForce,
                              float bx,float by,float bz,int* error) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=3*n)return;
    float box=i%3==0?bx:(i%3==1?by:bz);
    float value=__fdiv_rn(scaledForce[i],box);
    if(!isfinite(value)){atomicExch(error,1);value=0;}
    reciprocalForce[i]=value;
}

inline cudaError_t enqueueResidentCoordinates(int n,const float* xyz,float* output,
                                              const ResidentMap& map,int* error,cudaStream_t stream,
                                              bool checkFastWrap=false) {
    if(n<1 || n>500000 || !xyz || !output || !error || !stream || !std::isfinite(map.shift))
        return cudaErrorInvalidValue;
    for(int a=0;a<3;++a)
        if(map.mesh[a]<4 || map.mesh[a]>256 || map.tableSize[a]<map.mesh[a]
           || !map.index[a] || (a!=2 && !map.fractionShift[a])
           || !std::isfinite(map.reciprocalBox[a]) || map.reciprocalBox[a]<=0)
            return cudaErrorInvalidValue;
    residentCoordinates<<<(3*n+127)/128,128,0,stream>>>(n,xyz,output,map,error,checkFastWrap);
    return cudaGetLastError();
}

inline cudaError_t enqueueResidentForces(int n,const float* input,float* output,
                                        const float* box,int* error,cudaStream_t stream) {
    if(n<1 || n>500000 || !input || !output || !box || !error || !stream)
        return cudaErrorInvalidValue;
    for(int a=0;a<3;++a)if(!std::isfinite(box[a]) || box[a]<=0)return cudaErrorInvalidValue;
    residentForces<<<(3*n+127)/128,128,0,stream>>>(n,input,output,box[0],box[1],box[2],error);
    return cudaGetLastError();
}
}
