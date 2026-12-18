#pragma once
#include <cuda_runtime.h>

namespace esp {
constexpr int maxOrder = 8;

__device__ inline float polynomial(const float* c, int n, float x)
{
    float v = c[0];
    for (int j = 1; j < n; ++j) v = fmaf(v, x, c[j]);
    return v;
}

__device__ inline int wrap(int x, int n) { return (x % n + n) % n; }

template<bool boundedAnchor>
__device__ inline int wrapStencil(int x, int n)
{
    if constexpr (boundedAnchor)
    {
        // Native PME bounds the anchor to one cell outside [0, n); the stencil is shorter than n.
        if (x < 0) x += n;
        if (x >= n) x -= n;
        return x;
    }
    else
    {
        return wrap(x, n);
    }
}

// Input positions are mesh coordinates in the CPU anchor/fraction convention.
// Orthorhombic only; full GROMACS coordinate preprocessing is not implemented here.
template<bool differentiateWindow = false>
__global__ void weights(int count, int p, int nw, int nd, const float* cw,
                        const float* cd, const float* position, int* anchor,
                        float* w, float* d)
{
    int a = blockIdx.x*blockDim.x + threadIdx.x;
    if (a >= count*3) return;
    float x = position[a];
    int base = static_cast<int>(floorf(x));
    anchor[a] = base;
    x -= base;
    for (int k = 0; k < p; ++k) {
        w[a*p+k] = polynomial(cw+k*nw, nw, x);
        if constexpr (differentiateWindow) {
            float value = cw[k*nw], derivative = 0;
            for (int j=1; j<nw; ++j) {
                derivative = fmaf(derivative, x, value);
                value = fmaf(value, x, cw[k*nw+j]);
            }
            d[a*p+k] = derivative;
        } else {
            d[a*p+k] = polynomial(cd+k*nd, nd, x);
        }
    }
}

__global__ void spread(int count, int p, int nx, int ny, int nz, const float* q,
                       const int* anchor, const float* w, float* grid)
{
    int a = blockIdx.x*blockDim.x + threadIdx.x;
    if (a >= count || q[a] == 0) return;
    for (int i=0; i<p; ++i) for (int j=0; j<p; ++j) for (int k=0; k<p; ++k) {
        int ix = wrap(anchor[a*3]+i, nx), iy = wrap(anchor[a*3+1]+j, ny);
        int iz = wrap(anchor[a*3+2]+k, nz);
        atomicAdd(grid+(ix*ny+iy)*nz+iz,
                  q[a]*w[(a*3)*p+i]*w[(a*3+1)*p+j]*w[(a*3+2)*p+k]);
    }
}

// Preserve atomic grid accumulation while distributing each atom's stencil.
template<int P, bool boundedAnchor = false>
__global__ void spreadWarp(int count, int nx, int ny, int nz, const float* q,
                          const int* anchor, const float* w, float* grid)
{
    int lane=threadIdx.x%32,a=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(a>=count || q[a]==0)return;
    for(int index=lane;index<P*P*P;index+=32){
        int i=index/(P*P),j=(index/P)%P,k=index%P;
        int ix=wrapStencil<boundedAnchor>(anchor[a*3]+i,nx);
        int iy=wrapStencil<boundedAnchor>(anchor[a*3+1]+j,ny);
        int iz=wrapStencil<boundedAnchor>(anchor[a*3+2]+k,nz);
        atomicAdd(grid+(ix*ny+iy)*nz+iz,
                  q[a]*w[a*3*P+i]*w[(a*3+1)*P+j]*w[(a*3+2)*P+k]);
    }
}

// One warp owns one atom; all lanes participate in the final reduction.
template<int P, bool boundedAnchor = false>
__global__ void gatherWarp(int count, int nx, int ny, int nz, const float* q,
                          const int* anchor, const float* w, const float* d,
                          const float* potential, float* force, float* interpolated)
{
    int lane=threadIdx.x%32, a=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(a>=count)return;
    float fx=0,fy=0,fz=0,v=0;
    for(int index=lane;index<P*P*P;index+=32){
        int i=index/(P*P),j=(index/P)%P,k=index%P;
        int ix=wrapStencil<boundedAnchor>(anchor[a*3]+i,nx);
        int iy=wrapStencil<boundedAnchor>(anchor[a*3+1]+j,ny);
        int iz=wrapStencil<boundedAnchor>(anchor[a*3+2]+k,nz);
        float phi=potential[(ix*ny+iy)*nz+iz];
        float wx=w[a*3*P+i],wy=w[(a*3+1)*P+j],wz=w[(a*3+2)*P+k];
        v+=wx*wy*wz*phi;
        fx+=d[a*3*P+i]*wy*wz*phi;
        fy+=wx*d[(a*3+1)*P+j]*wz*phi;
        fz+=wx*wy*d[(a*3+2)*P+k]*phi;
    }
    for(int offset=16;offset>0;offset/=2){
        fx+=__shfl_down_sync(0xffffffff,fx,offset);
        fy+=__shfl_down_sync(0xffffffff,fy,offset);
        fz+=__shfl_down_sync(0xffffffff,fz,offset);
        v+=__shfl_down_sync(0xffffffff,v,offset);
    }
    if(lane==0){
        force[a*3]=-q[a]*nx*fx;
        force[a*3+1]=-q[a]*ny*fy;
        force[a*3+2]=-q[a]*nz*fz;
        interpolated[a]=v;
    }
}

template<class Accumulator = float>
__global__ void gather(int count, int p, int nx, int ny, int nz, const float* q,
                       const int* anchor, const float* w, const float* d,
                       const float* potential, float* force, float* interpolated)
{
    int a = blockIdx.x*blockDim.x + threadIdx.x;
    if (a >= count) return;
    Accumulator fx=0, fy=0, fz=0, v=0;
    for (int i=0; i<p; ++i) for (int j=0; j<p; ++j) for (int k=0; k<p; ++k) {
        int ix=wrap(anchor[a*3]+i,nx), iy=wrap(anchor[a*3+1]+j,ny);
        int iz=wrap(anchor[a*3+2]+k,nz);
        Accumulator phi=potential[(ix*ny+iy)*nz+iz];
        Accumulator wx=w[a*3*p+i], wy=w[(a*3+1)*p+j], wz=w[(a*3+2)*p+k];
        v += wx*wy*wz*phi;
        fx += d[a*3*p+i]*wy*wz*phi;
        fy += wx*d[(a*3+1)*p+j]*wz*phi;
        fz += wx*wy*d[(a*3+2)*p+k]*phi;
    }
    // Unit-box convention: d(mesh)/d(position) = mesh dimension.
    force[a*3]=-q[a]*nx*fx;
    force[a*3+1]=-q[a]*ny*fy;
    force[a*3+2]=-q[a]*nz*fz;
    interpolated[a]=v;
}
}
