#include "pswf_kernels.cuh"
#include "host_timing.h"
#include "lean_host.h"
#include <cufft.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <cstdio>
#include <cmath>
#include <memory>
#include <cstdlib>

void ck(cudaError_t e) { if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
void fftck(cufftResult e) { if(e!=CUFFT_SUCCESS) throw std::runtime_error("cuFFT error"); }
// Borrowed inputs remain valid until the synchronous reciprocal call returns.
struct FloatInput {
    std::vector<float> owned;
    const float* pointer=nullptr;
    size_t count=0;
    FloatInput()=default;
    FloatInput(const std::vector<float>& v):pointer(v.data()),count(v.size()){}
    FloatInput(const float* p,int n,bool borrow):pointer(p),count(n){
        if(!borrow)owned.assign(p,p+n);
    }
    const float* data()const{return owned.empty()?pointer:owned.data();}
    size_t size()const{return count;}
    bool empty()const{return count==0;}
};
template<class T> struct Buffer {
    T* p=nullptr; int n;
    Buffer(int count):n(count) { ck(cudaMalloc(&p,n*sizeof(T))); }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    ~Buffer(){cudaFree(p);}
    template<class Input> void put(const Input& v){if(v.size()!=size_t(n))throw std::runtime_error("Buffer size mismatch");ck(cudaMemcpy(p,v.data(),n*sizeof(T),cudaMemcpyHostToDevice));}
    void save(std::ofstream& f){std::vector<T> v(n);ck(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));f.write(reinterpret_cast<char*>(v.data()),n*sizeof(T));}
    std::vector<T> get(){std::vector<T> v(n);ck(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));return v;}
};
__global__ void pack(int n,const float* real,cufftComplex* z) {
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) z[i]=make_cuFloatComplex(real[i],0);
}
__device__ float chebValue(int n,const float* coeff,float x) {
    float y=2*x-1,b0=0,b1=0;
    for(int j=n-1;j>0;--j){float t=coeff[j]+2*y*b0-b1;b1=b0;b0=t;}
    return coeff[0]+y*b0-b1;
}
__device__ float chebScaledDerivative(int n,const float* coeff,float x) {
    float y=2*x-1,b0=0,b1=0,d0=0,d1=0;
    for(int j=n-1;j>0;--j){
        float t=coeff[j]+2*y*b0-b1,dt=2*b0+2*y*d0-d1;
        b1=b0;b0=t;d1=d0;d0=dt;
    }
    return 2*x*(b0+y*d0-d1);
}
__global__ void solve(int n,int ns,float c,const float* coeff,const float* mod,cufftComplex* z,float* influence,
                      int nsd,const float* derivative,double* virialTerms,
                      int nx,int ny,int nz,int spectralNz,bool realFft,float bx,float by,float bz,int order) {
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    int iz=i%spectralNz,iy=(i/spectralNz)%ny,ix=i/(ny*spectralNz);
    int mx=ix<(nx+1)/2?ix:ix-nx,my=iy<(ny+1)/2?iy:iy-ny,mz=iz<(nz+1)/2?iz:iz-nz;
    float m2=(mx/bx)*(mx/bx)+(my/by)*(my/by)+(mz/bz)*(mz/bz);
    float arg=2.f*3.14159265358979323846f*sqrtf(m2)/c;
    float factor=0;
    float derivativeFactor=0;
    if(i!=0 && arg<=1) {
        float y=2*arg-1,b0=0,b1=0;
        for(int j=ns-1;j>0;--j){float t=coeff[j]+2*y*b0-b1;b1=b0;b0=t;}
        float splitting=0.5f*(coeff[0]+y*b0-b1);
        float halfOrder=order*.5f,normalization=halfOrder*halfOrder*halfOrder;
        float denom=3.14159265358979323846f*(bx*by*bz)*m2*mod[ix]*mod[nx+iy]*mod[nx+ny+iz]*normalization*normalization;
        factor=138.93545764438198f*splitting/denom;
        if(nsd>0) derivativeFactor=138.93545764438198f*.5f*chebValue(nsd,derivative,arg)/denom;
        if(nsd<0) derivativeFactor=138.93545764438198f*.5f*chebScaledDerivative(ns,coeff,arg)/denom;
    }
    if(virialTerms) {
        double structure=double(z[i].x)*z[i].x+double(z[i].y)*z[i].y;
        double multiplicity=realFft && iz!=0 && !(nz%2==0 && iz==nz/2) ? 2.0 : 1.0;
        double m[3]={mx/double(bx),my/double(by),mz/double(bz)};
        const int axes[6][2]={{0,0},{1,1},{2,2},{0,1},{0,2},{1,2}};
        for(int component=0;component<6;++component){
            int a=axes[component][0],b=axes[component][1];
            virialTerms[component*n+i]=m2>0 ? multiplicity*.25*structure*((2*double(factor)-derivativeFactor)*m[a]*m[b]/m2-(a==b?factor:0)) : 0;
        }
    }
    influence[i]=factor;
    z[i].x*=factor; z[i].y*=factor;
}
__global__ void reduceVirial(const double* terms,double* result,int n) {
    __shared__ double values[256];
    int component=blockIdx.x,t=threadIdx.x;
    double sum=0;
    for(int i=t;i<n;i+=256)sum+=terms[component*n+i];
    values[t]=sum;__syncthreads();
    for(int stride=128;stride>0;stride/=2){if(t<stride)values[t]+=values[t+stride];__syncthreads();}
    if(t==0)result[component]=values[0];
}
__global__ void unpack(int n,const cufftComplex* z,float* real,float* imag) {
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){real[i]=z[i].x;imag[i]=z[i].y;}
}
__global__ void energyPartials(int n,const float* rho,const float* phi,double* partials) {
    __shared__ double values[256];
    int t=threadIdx.x,i=blockIdx.x*blockDim.x+t;
    values[t]=i<n ? .5*double(rho[i])*double(phi[i]) : 0;
    __syncthreads();
    for(int stride=128;stride>0;stride/=2){if(t<stride)values[t]+=values[t+stride];__syncthreads();}
    if(t==0)partials[blockIdx.x]=values[0];
}
struct ReciprocalResult {
    std::vector<float> rho,factor,phi,imag,force,potential;
    std::vector<double> virial;
    double energy=0;
};
struct FftPlan {
    cufftHandle forward=0,inverse=0;
    FftPlan(int nx,int ny,int nz,bool realFft){
        fftck(cufftCreate(&forward));
        size_t work=0;
        auto status=cufftMakePlan3d(forward,nx,ny,nz,realFft?CUFFT_R2C:CUFFT_C2C,&work);
        if(status!=CUFFT_SUCCESS){cufftDestroy(forward);forward=0;fftck(status);}
        if(realFft){
            try{
                fftck(cufftCreate(&inverse));
                fftck(cufftMakePlan3d(inverse,nx,ny,nz,CUFFT_C2R,&work));
            }catch(...){
                if(inverse)cufftDestroy(inverse);
                cufftDestroy(forward);forward=0;inverse=0;
                throw;
            }
        }
    }
    ~FftPlan(){if(inverse)cufftDestroy(inverse);if(forward)cufftDestroy(forward);}
    FftPlan(const FftPlan&)=delete;
    FftPlan& operator=(const FftPlan&)=delete;
};
struct ReciprocalContext {
    int nx,ny,nz,ng,spectralNz,ngSpectrum;
    bool realFft;
    int atoms,order,nw,nd,ns,nsd,device;
    Buffer<float> wc,dc,sc,mc,x,charge,w,d;
    Buffer<int> anchor;
    Buffer<float> rho,phi,imag,factor,force,potential;
    Buffer<cufftComplex> spectrum;
    Buffer<float> der;
    Buffer<double> virialTerms,virialResult;
    Buffer<double> energyPartial,energyResult;
    FftPlan plan;
    ReciprocalContext(int n,int p,int a,int b,int c,int e,int dev,int gx,int gy,int gz,bool useRealFft=false):
        nx(gx),ny(gy),nz(gz),ng(gx*gy*gz),spectralNz(useRealFft?gz/2+1:gz),
        ngSpectrum(gx*gy*spectralNz),realFft(useRealFft),atoms(n),order(p),nw(a),nd(b),ns(c),nsd(e),device(dev),
        wc(p*a),dc(p*b),sc(c),mc(gx+gy+gz),x(n*3),charge(n),w(n*3*p),d(n*3*p),anchor(n*3),
        rho(ng),phi(ng),imag(ng),factor(ngSpectrum),force(n*3),potential(n),spectrum(ngSpectrum),
        der(std::max(1,e)),virialTerms(6*ngSpectrum),virialResult(6),energyPartial((ng+255)/256),energyResult(1),plan(gx,gy,gz,useRealFft){}
    bool matches(int n,int p,int a,int b,int c,int e) const {
        return atoms==n && order==p && nw==a && nd==b && ns==c && nsd==e;
    }
};
struct ContextCache {
    std::unique_ptr<ReciprocalContext> context;
    unsigned long long created=0,calls=0,released=0;
};
static void enqueueReciprocalSpread(ReciprocalContext& s,const float* position,const float* charge,
    bool direct,bool warpSpread,cudaStream_t stream,bool fastWrap=false) {
    const int n=s.atoms,p=s.order,ng=s.ng,blocks=(ng+127)/128;
    if(warpSpread && p!=4 && p!=6)throw std::runtime_error("Warp spread supports orders 4 and 6 only");
    if(direct)esp::weights<true><<<(3*n+127)/128,128,0,stream>>>(n,p,s.nw,s.nd,s.wc.p,s.dc.p,position,s.anchor.p,s.w.p,s.d.p);
    else esp::weights<false><<<(3*n+127)/128,128,0,stream>>>(n,p,s.nw,s.nd,s.wc.p,s.dc.p,position,s.anchor.p,s.w.p,s.d.p);
    ck(cudaGetLastError());ck(cudaMemsetAsync(s.rho.p,0,ng*sizeof(float),stream));
    if(warpSpread && p==4) {
        if(fastWrap)esp::spreadWarp<4,true><<<(n+3)/4,128,0,stream>>>(n,s.nx,s.ny,s.nz,charge,s.anchor.p,s.w.p,s.rho.p);
        else esp::spreadWarp<4><<<(n+3)/4,128,0,stream>>>(n,s.nx,s.ny,s.nz,charge,s.anchor.p,s.w.p,s.rho.p);
    }
    else if(warpSpread && p==6) {
        if(fastWrap)esp::spreadWarp<6,true><<<(n+3)/4,128,0,stream>>>(n,s.nx,s.ny,s.nz,charge,s.anchor.p,s.w.p,s.rho.p);
        else esp::spreadWarp<6><<<(n+3)/4,128,0,stream>>>(n,s.nx,s.ny,s.nz,charge,s.anchor.p,s.w.p,s.rho.p);
    }
    else esp::spread<<<(n+127)/128,128,0,stream>>>(n,p,s.nx,s.ny,s.nz,charge,s.anchor.p,s.w.p,s.rho.p);
    if(s.realFft){
        fftck(cufftSetStream(s.plan.forward,stream));
        fftck(cufftExecR2C(s.plan.forward,s.rho.p,s.spectrum.p));
    }else{
        pack<<<blocks,128,0,stream>>>(ng,s.rho.p,s.spectrum.p);ck(cudaGetLastError());
        fftck(cufftSetStream(s.plan.forward,stream));
        fftck(cufftExecC2C(s.plan.forward,s.spectrum.p,s.spectrum.p,CUFFT_FORWARD));
    }
}
static void enqueueReciprocalSolveGather(ReciprocalContext& s,const float* charge,float splitC,
    float bx,float by,float bz,bool differentiateSplit,bool warpGather,
    bool computeEnergyAndVirial,cudaStream_t stream,bool fastWrap=false) {
    const int n=s.atoms,p=s.order,ng=s.ng,ngSpectrum=s.ngSpectrum,blocks=(ngSpectrum+127)/128;
    if(warpGather && p!=4 && p!=6)throw std::runtime_error("Warp gather supports orders 4 and 6 only");
    solve<<<blocks,128,0,stream>>>(ngSpectrum,s.ns,splitC,s.sc.p,s.mc.p,s.spectrum.p,s.factor.p,
        computeEnergyAndVirial?(differentiateSplit?-1:s.nsd):0,s.der.p,
        computeEnergyAndVirial && s.nsd?s.virialTerms.p:nullptr,
        s.nx,s.ny,s.nz,s.spectralNz,s.realFft,bx,by,bz,p);ck(cudaGetLastError());
    if(computeEnergyAndVirial && s.nsd){reduceVirial<<<6,256,0,stream>>>(s.virialTerms.p,s.virialResult.p,ngSpectrum);ck(cudaGetLastError());}
    if(s.realFft){
        fftck(cufftSetStream(s.plan.inverse,stream));
        fftck(cufftExecC2R(s.plan.inverse,s.spectrum.p,s.phi.p));
    }else{
        fftck(cufftExecC2C(s.plan.forward,s.spectrum.p,s.spectrum.p,CUFFT_INVERSE));
        unpack<<<(ng+127)/128,128,0,stream>>>(ng,s.spectrum.p,s.phi.p,s.imag.p);
    }
    if(warpGather && p==4) {
        if(fastWrap)esp::gatherWarp<4,true><<<(n+3)/4,128,0,stream>>>(n,s.nx,s.ny,s.nz,charge,s.anchor.p,s.w.p,s.d.p,s.phi.p,s.force.p,s.potential.p);
        else esp::gatherWarp<4><<<(n+3)/4,128,0,stream>>>(n,s.nx,s.ny,s.nz,charge,s.anchor.p,s.w.p,s.d.p,s.phi.p,s.force.p,s.potential.p);
    }
    else if(warpGather && p==6) {
        if(fastWrap)esp::gatherWarp<6,true><<<(n+3)/4,128,0,stream>>>(n,s.nx,s.ny,s.nz,charge,s.anchor.p,s.w.p,s.d.p,s.phi.p,s.force.p,s.potential.p);
        else esp::gatherWarp<6><<<(n+3)/4,128,0,stream>>>(n,s.nx,s.ny,s.nz,charge,s.anchor.p,s.w.p,s.d.p,s.phi.p,s.force.p,s.potential.p);
    }
    else esp::gather<float><<<(n+127)/128,128,0,stream>>>(n,p,s.nx,s.ny,s.nz,charge,s.anchor.p,s.w.p,s.d.p,s.phi.p,s.force.p,s.potential.p);
    if(computeEnergyAndVirial){
        energyPartials<<<s.energyPartial.n,256,0,stream>>>(ng,s.rho.p,s.phi.p,s.energyPartial.p);
        reduceVirial<<<1,256,0,stream>>>(s.energyPartial.p,s.energyResult.p,s.energyPartial.n);
    }
    ck(cudaGetLastError());
}
// Shared arithmetic for synchronous diagnostics and caller-stream device execution.
static void enqueueReciprocal(ReciprocalContext& s,const float* position,const float* charge,
    float splitC,float bx,float by,float bz,bool direct,bool differentiateSplit,
    bool warpSpread,bool warpGather,cudaStream_t stream) {
    enqueueReciprocalSpread(s,position,charge,direct,warpSpread,stream);
    enqueueReciprocalSolveGather(s,charge,splitC,bx,by,bz,differentiateSplit,warpGather,true,stream);
}
static ContextCache& contextCache(){static thread_local ContextCache cache;return cache;}
// Only the calling host thread owns the cache. Device changes require explicit reset.
extern "C" int spiralEspContextReset(){
    auto& cache=contextCache();
    if(!cache.context)return 0;
    int device=-1;
    if(cudaGetDevice(&device)!=cudaSuccess || device!=cache.context->device)return 1;
    if(cudaDeviceSynchronize()!=cudaSuccess)return 1;
    cache.context.reset();++cache.released;return 0;
}
extern "C" void spiralEspContextStats(unsigned long long* created,unsigned long long* calls,
                                       unsigned long long* released,int* active){
    const auto& cache=contextCache();
    *created=cache.created;*calls=cache.calls;*released=cache.released;*active=bool(cache.context);
}
static ReciprocalResult calculate(int n,int p,int nw,int nd,int ns,float splitC,
    const FloatInput& cw,const FloatInput& cd,const FloatInput& split,
    const FloatInput& mod,const FloatInput& pos,const FloatInput& q,bool direct,
    const FloatInput& splitDerivative={},bool differentiateSplit=false,bool persistent=false,
    int nx=32,int ny=32,int nz=32,float bx=3,float by=3,float bz=3,bool diagnosticReadback=true) {
    SpiralHostTimer hostTimer("bridge.context");
    const int ng=nx*ny*nz,blocks=(ng+127)/128;
    int device;ck(cudaGetDevice(&device));
    auto& cache=contextCache();
    std::unique_ptr<ReciprocalContext> temporary;
    if(persistent){
        if(cache.context && cache.context->device!=device)
            throw std::runtime_error("Reset reciprocal context on owning device before switching devices");
        if(cache.context && (!cache.context->matches(n,p,nw,nd,ns,int(splitDerivative.size()))
           || cache.context->nx!=nx || cache.context->ny!=ny || cache.context->nz!=nz))
            throw std::runtime_error("Reset reciprocal context before changing dimensions");
        if(!cache.context){cache.context=std::make_unique<ReciprocalContext>(n,p,nw,nd,ns,splitDerivative.size(),device,nx,ny,nz);++cache.created;}
    }else temporary=std::make_unique<ReciprocalContext>(n,p,nw,nd,ns,splitDerivative.size(),device,nx,ny,nz);
    auto& state=persistent?*cache.context:*temporary;
    auto &wc=state.wc,&dc=state.dc,&sc=state.sc,&mc=state.mc,&x=state.x,&charge=state.charge,
         &w=state.w,&d=state.d,&rho=state.rho,&phi=state.phi,&imag=state.imag,&factor=state.factor,
         &force=state.force,&potential=state.potential,&der=state.der;
    auto& anchor=state.anchor;auto& spectrum=state.spectrum;
    auto& virialTerms=state.virialTerms;auto& virialResult=state.virialResult;
    hostTimer.next("bridge.upload");
    if(!splitDerivative.empty())der.put(splitDerivative);
    wc.put(cw);dc.put(cd);sc.put(split);mc.put(mod);x.put(pos);charge.put(q);
    hostTimer.next("bridge.enqueue");
    const char* warpSpread=std::getenv("SPIRAL_GPU_WARP_SPREAD");
    if(warpSpread && std::string(warpSpread)!="1")throw std::runtime_error("Invalid warp spread flag");
    const char* warp=std::getenv("SPIRAL_GPU_WARP_GATHER");
    if(warp && std::string(warp)!="1")throw std::runtime_error("Invalid warp gather flag");
    enqueueReciprocal(state,x.p,charge.p,splitC,bx,by,bz,direct,differentiateSplit,
                      warpSpread!=nullptr,warp!=nullptr,nullptr);
    hostTimer.next("bridge.synchronize");
    ck(cudaDeviceSynchronize());
    hostTimer.next("bridge.readback");
    if(persistent)++cache.calls;
    ReciprocalResult result;
    result.force=force.get();
    result.energy=state.energyResult.get()[0];
    if(!splitDerivative.empty())result.virial=virialResult.get();
    if(diagnosticReadback){
        result.rho=rho.get();result.factor=factor.get();result.phi=phi.get();
        result.imag=imag.get();result.potential=potential.get();
    }
    if(persistent && cache.calls==1)
        std::fprintf(stderr,"SPIRAL reciprocal readback: mode=%s bytes_per_call=%llu energy=GPU-double-reduction\n",
                     diagnosticReadback?"full":"compact",
                     static_cast<unsigned long long>((3ULL*n+(diagnosticReadback?4ULL*ng+n:0))*sizeof(float)
                                                      +(1+(splitDerivative.empty()?0:6))*sizeof(double)));
    return result;
}

#ifdef SPIRAL_ESP_RESIDENT
#include "resident_solver_impl.cuh"
#endif

extern "C" int spiralEspReciprocalBox(int n,int p,const int* mesh,const float* box,int nw,int nd,int ns,int nsd,float splitC,
    const float* cw,const float* cd,const float* split,const float* splitDerivative,
    const float* mod,const float* pos,const float* q,float* force,double* energy,double* virial,char* error,int capacity) {
    SpiralHostTimer apiTimer("api.total");
    try {
        if(n<1 || n>500000 || p<4 || p>8 || nw<1 || nw>20 || nd<1 || nd>20 || ns<1 || ns>30 || nsd<1 || nsd>30)
            throw std::runtime_error("Unsupported diagnostic reciprocal dimensions");
        for(int a=0;a<3;++a)if(mesh[a]<p || mesh[a]>256 || !std::isfinite(box[a]) || box[a]<=0)
            throw std::runtime_error("Unsupported reciprocal box or mesh");
        const int ng=mesh[0]*mesh[1]*mesh[2];
        if(ng>4194304)throw std::runtime_error("Diagnostic mesh exceeds memory bound");
        const bool lean=spiralLeanHost();
        auto v=[lean](const float* p,int count){return FloatInput(p,count,lean);};
        const char* mode=std::getenv("SPIRAL_GPU_VIRIAL_DERIVATIVE");
        bool consistent=mode && std::string(mode)=="energy";
        if(mode && !consistent && std::string(mode)!="author")throw std::runtime_error("Unknown virial derivative mode");
        const char* full=std::getenv("SPIRAL_GPU_FULL_READBACK");
        if(full && std::string(full)!="1")throw std::runtime_error("Invalid full-readback diagnostic flag");
        const bool diagnostics=full || std::getenv("SPIRAL_GPU_TRACE_DIR");
        auto r=calculate(n,p,nw,nd,ns,splitC,v(cw,p*nw),v(cd,p*nd),v(split,ns),v(mod,mesh[0]+mesh[1]+mesh[2]),v(pos,3*n),v(q,n),false,v(splitDerivative,nsd),consistent,true,
                         mesh[0],mesh[1],mesh[2],box[0],box[1],box[2],diagnostics);
        *energy=r.energy;
        if(diagnostics){
            double host=0;
            for(int i=0;i<ng;++i)host+=.5*double(r.rho[i])*r.phi[i];
            if(!std::isfinite(host) || !std::isfinite(*energy)
               || std::abs(host-*energy)>1e-9*std::max(1.0,std::abs(host)))
                throw std::runtime_error("GPU energy reduction disagrees with diagnostic host sum");
        }
        if(const char* directory=std::getenv("SPIRAL_GPU_TRACE_DIR")) {
            std::string path=std::string(directory)+"/gpu.bin";
            if(std::ifstream(path).good())throw std::runtime_error("Existing GPU trace");
            std::ofstream out(path,std::ios::binary);
            for(const auto* a:{&r.rho,&r.factor,&r.phi,&r.imag,&r.force,&r.potential})
                out.write(reinterpret_cast<const char*>(a->data()),a->size()*sizeof(float));
            if(!out)throw std::runtime_error("Cannot write GPU trace");
            std::ofstream meta(std::string(directory)+"/gpu-meta.txt");
            meta.precision(17);
            meta<<n<<' '<<p<<' '<<mesh[0]<<' '<<mesh[1]<<' '<<mesh[2]<<' '
                <<box[0]<<' '<<box[1]<<' '<<box[2]<<' '<<*energy<<'\n';
            if(!meta)throw std::runtime_error("Cannot write GPU trace metadata");
        }
        for(int i=0;i<3*n;++i){force[i]=r.force[i]/box[i%3];if(!std::isfinite(force[i]))throw std::runtime_error("Nonfinite force");}
        for(int i=0;i<6;++i){virial[i]=r.virial[i];if(!std::isfinite(virial[i]))throw std::runtime_error("Nonfinite virial");}
        if(!std::isfinite(*energy))throw std::runtime_error("Nonfinite energy");
        return 0;
    }catch(const std::exception& e){if(capacity>0)std::snprintf(error,capacity,"%s",e.what());return 1;}
}

extern "C" int spiralEspReciprocalVirial(int n,int nw,int nd,int ns,int nsd,float splitC,
    const float* cw,const float* cd,const float* split,const float* derivative,
    const float* mod,const float* pos,const float* q,float* force,double* energy,double* virial,char* error,int capacity){
    const int mesh[3]={32,32,32};const float box[3]={3,3,3};
    return spiralEspReciprocalBox(n,6,mesh,box,nw,nd,ns,nsd,splitC,cw,cd,split,derivative,mod,pos,q,force,energy,virial,error,capacity);
}

extern "C" int spiralEspReciprocal(int n,int nw,int nd,int ns,float splitC,
    const float* cw,const float* cd,const float* split,const float* mod,const float* pos,
    const float* q,float* force,double* energy,char* error,int capacity) {
    try {
        if(n!=2652 || nw<1 || nw>20 || nd<1 || nd>20 || ns<1 || ns>30)
            throw std::runtime_error("Unsupported diagnostic reciprocal dimensions");
        const bool lean=spiralLeanHost();
        auto v=[lean](const float* p,int count){return FloatInput(p,count,lean);};
        auto r=calculate(n,6,nw,nd,ns,splitC,v(cw,6*nw),v(cd,6*nd),v(split,ns),v(mod,96),v(pos,3*n),v(q,n),false);
        *energy=0;
        for(int i=0;i<32*32*32;++i) *energy+=0.5*double(r.rho[i])*r.phi[i];
        for(int i=0;i<3*n;++i) {force[i]=r.force[i]/3.f;if(!std::isfinite(force[i])) throw std::runtime_error("Nonfinite GPU force");}
        if(!std::isfinite(*energy)) throw std::runtime_error("Nonfinite GPU energy");
        return 0;
    } catch(const std::exception& e) { if(capacity>0)std::snprintf(error,capacity,"%s",e.what());return 1; }
}

#ifndef SPIRAL_ESP_LIBRARY_ONLY
int main(int argc,char** argv) try {
    if(argc!=4) return 2;
    std::ifstream input(argv[1]);
    int n,p,nw,nd,ns; float splitC;
    input>>n>>p>>nw>>nd>>ns>>splitC;
    if(!input || n!=2652 || p!=6 || nw<1 || nw>20 || nd<1 || nd>20 || ns<1 || ns>30) return 2;
    auto read=[&](int count){std::vector<float> v(count);for(auto& x:v)input>>x;return v;};
    auto cw=read(p*nw),cd=read(p*nd),split=read(ns),mod=read(96),pos=read(n*3),q=read(n);
    if(!input) return 2;
    const bool direct=std::string(argv[3])=="direct";
    if(!direct && std::string(argv[3])!="author") return 2;
    auto r=calculate(n,p,nw,nd,ns,splitC,cw,cd,split,mod,pos,q,direct);
    std::ofstream out(argv[2],std::ios::binary);
    for(const auto* array:{&r.rho,&r.factor,&r.phi,&r.imag,&r.force,&r.potential})
        out.write(reinterpret_cast<const char*>(array->data()),array->size()*sizeof(float));
    // Gather reports unit-box forces; the comparison runner divides by box length 3 nm.
    return out ? 0 : 2;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 2;}
#endif
