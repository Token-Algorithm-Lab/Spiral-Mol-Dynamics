#pragma once
#include "native_resident_gate.h"
#include "resident_solver.h"
#include "pme.cuh"
#include "pme_gpu_types_host_impl.h"
#include "gromacs/gpu_utils/device_stream.h"
#include "gromacs/simd/simd.h"
#include <fstream>
#include <iomanip>
#include <chrono>
#include <vector>

namespace {
struct NativeEspState {
    const gmx_pme_t* owner=nullptr;
    SpiralResident* solver=nullptr;
    cudaEvent_t input=nullptr,done=nullptr;
    cudaStream_t stream=nullptr;
    esp::ResidentMap map{};
    int* indices[3]={};
    float* shifts[3]={};
    int count=0,limit=0,deviceForceSteps=0,hostForceSteps=0,scalarSteps=0,forceOnlySteps=0;
    bool stageTiming=false;
    cudaEvent_t stageEvents[4]={};
    int stageSamples=0;
    double spreadForwardMs=0,solveGatherForceMs=0,hostWaitMs=0;
    bool computeEnergyAndVirial=false;
    double energy=0,virial[6]={};
};
NativeEspState nativeEsp;
void nativeCheck(cudaError_t code){if(code!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(code));}
void nativeApi(int code,const char* error){if(code)throw std::runtime_error(error);}
}

void spiralNativeRegister(const gmx_pme_t* pme,int limit){
    if(nativeEsp.owner)throw std::runtime_error("Only one native ESP owner supported");
    nativeEsp.owner=pme;nativeEsp.limit=limit;
    const char* timing=std::getenv("SPIRAL_GPU_STAGE_TIMING");
    if(timing && std::string(timing)!="1")throw std::runtime_error("Invalid stage timing flag");
    nativeEsp.stageTiming=timing!=nullptr;
    if(nativeEsp.stageTiming){
        for(auto& event:nativeEsp.stageEvents){
            const auto status=cudaEventCreate(&event);
            if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
        }
    }
}
void spiralNativeDestroy(const gmx_pme_t* pme){
    auto& s=nativeEsp;if(s.owner!=pme)return;
    char error[1024]={};int status=spiralResidentDestroy(s.solver,error,sizeof(error));
    for(int a=0;a<3;++a){if(s.indices[a])cudaFree(s.indices[a]);if(s.shifts[a])cudaFree(s.shifts[a]);}
    if(s.input)cudaEventDestroy(s.input);if(s.done)cudaEventDestroy(s.done);
    for(auto event:s.stageEvents)if(event)cudaEventDestroy(event);
    std::fprintf(stderr,"SPIRAL native destroy: calls=%d limit=%d status=%d %s\n",s.count,s.limit,status,error);
    s=NativeEspState{};
}
static void spiralNativeStart(gmx_pme_t* pme,GpuEventSynchronizer* ready,bool direct,bool graph){
    auto& s=nativeEsp;auto* gpu=pme->gpu;auto& k=*gpu->kernelParams;
    if(s.owner!=pme || !ready || direct || graph || pme->nnodes!=1 || pme->nthread!=1
       || pme->bFEP || pme->doLJ
       || (spiralNativeGeneralRequested() ? (k.atoms.nAtoms<1 || k.atoms.nAtoms>500000)
                                          : k.atoms.nAtoms!=116766)
       || !spiralNativeLayoutSupported(pme->pme_order,pme->nkx,pme->nky,pme->nkz) || s.count>=s.limit)
        throw std::runtime_error("Unsupported native ESP runtime configuration");
    static_assert(sizeof(gmx::RVec)==3*sizeof(float),"Native ESP needs packed single precision RVec");
    float box[3];
    for(int a=0;a<3;++a){
        for(int b=0;b<3;++b)if(a!=b && k.current.recipBox[a][b]!=0)
            throw std::runtime_error("Native ESP requires orthorhombic box");
        s.map.reciprocalBox[a]=k.current.recipBox[a][a];
        box[a]=float(gpu->common->previousBox[a][a]);
    }
    if(!s.solver){
        s.stream=gpu->archSpecific->pmeStream_.stream();
        const int order=pme->pme_order;
        auto w=spiralNativeUnpack(pme->spread_pswf,order,GMX_SIMD_REAL_WIDTH);
        auto d=spiralNativeUnpack(pme->spread_pswf_derivative,order,GMX_SIMD_REAL_WIDTH);
        const int nw=w.size()/order,nd=d.size()/order;
        std::vector<float> mod;
        for(int a=0;a<3;++a)mod.insert(mod.end(),pme->bsp_mod[a].begin(),pme->bsp_mod[a].end());
        SpiralResidentConfig c{k.atoms.nAtoms,order,{pme->nkx,pme->nky,pme->nkz},nw,nd,
            int(pme->pswf_split_fun_fourier.size()),int(pme->pswf_split_fun_fourier_der.size()),
            float(pme->pswf_split_coeff_q),w.data(),d.data(),pme->pswf_split_fun_fourier.data(),
            pme->pswf_split_fun_fourier_der.data(),mod.data()};
        char error[1024]={};nativeApi(spiralResidentCreate(&c,s.stream,&s.solver,error,sizeof(error)),error);
        const decltype(pme->nnx)* idx[3]={&pme->nnx,&pme->nny,&pme->nnz};
        const decltype(pme->fshx)* shifts[3]={&pme->fshx,&pme->fshy,&pme->fshz};
        for(int a=0;a<3;++a){
            s.map.mesh[a]=c.mesh[a];s.map.tableSize[a]=idx[a]->size();
            nativeCheck(cudaMalloc(&s.indices[a],idx[a]->size()*sizeof(int)));
            nativeCheck(cudaMalloc(&s.shifts[a],shifts[a]->size()*sizeof(float)));
            nativeCheck(cudaMemcpy(s.indices[a],idx[a]->data(),idx[a]->size()*sizeof(int),cudaMemcpyHostToDevice));
            nativeCheck(cudaMemcpy(s.shifts[a],shifts[a]->data(),shifts[a]->size()*sizeof(float),cudaMemcpyHostToDevice));
            s.map.index[a]=s.indices[a];s.map.fractionShift[a]=s.shifts[a];
        }
        s.map.shift=c_pmeMaxUnitcellShift;
        nativeCheck(cudaEventCreateWithFlags(&s.input,cudaEventDisableTiming));
        nativeCheck(cudaEventCreateWithFlags(&s.done,cudaEventDisableTiming));
        std::fprintf(stderr,"SPIRAL native: device coordinates -> staged ESP solve -> native device forces\n");
    }
    if(s.stream!=gpu->archSpecific->pmeStream_.stream())throw std::runtime_error("Native ESP stream changed");
    ready->enqueueWaitEvent(gpu->archSpecific->pmeStream_);
    if(s.stageTiming)nativeCheck(cudaEventRecord(s.stageEvents[0],s.stream));
    nativeCheck(cudaEventRecord(s.input,s.stream));
    char error[1024]={};
    nativeApi(spiralResidentBeginPhysical(s.solver,reinterpret_cast<const float*>(k.atoms.d_coordinates),
        k.atoms.d_coefficients[0],box,&s.map,s.input,error,sizeof(error)),error);
    if(s.stageTiming)nativeCheck(cudaEventRecord(s.stageEvents[1],s.stream));
    ++s.count;
}
static void spiralNativeSolve(gmx_pme_t* pme,bool computeEnergyAndVirial){
    auto& s=nativeEsp;auto* gpu=pme->gpu;auto& k=*gpu->kernelParams;
    if(s.owner!=pme || !s.solver)throw std::runtime_error("Native ESP solve before spread");
    float box[3];for(int a=0;a<3;++a)box[a]=float(gpu->common->previousBox[a][a]);
    char error[1024]={};
    if(s.stageTiming)nativeCheck(cudaEventRecord(s.stageEvents[2],s.stream));
    nativeApi(spiralResidentFinish(s.solver,reinterpret_cast<float*>(k.atoms.d_forces),box,
        computeEnergyAndVirial,s.done,error,sizeof(error)),error);
    if(s.stageTiming)nativeCheck(cudaEventRecord(s.stageEvents[3],s.stream));
    s.computeEnergyAndVirial=computeEnergyAndVirial;
    if(computeEnergyAndVirial)++s.scalarSteps;else ++s.forceOnlySteps;
}
static void spiralNativeGather(gmx_pme_t* pme){
    auto& s=nativeEsp;auto* gpu=pme->gpu;
    const double *energy,*virial;const int* status;
    if(spiralResidentOutputs(s.solver,&energy,&virial,&status))throw std::runtime_error("Missing native outputs");
    // Diagnostic gate before publishing forces; intentionally not an asynchronous performance path yet.
    const auto waitStart=std::chrono::steady_clock::now();
    nativeCheck(cudaStreamSynchronize(s.stream));
    const auto waitEnd=std::chrono::steady_clock::now();
    if(s.stageTiming){
        float spread=0,solve=0;
        nativeCheck(cudaEventElapsedTime(&spread,s.stageEvents[0],s.stageEvents[1]));
        nativeCheck(cudaEventElapsedTime(&solve,s.stageEvents[2],s.stageEvents[3]));
        s.spreadForwardMs+=spread;s.solveGatherForceMs+=solve;
        s.hostWaitMs+=std::chrono::duration<double,std::milli>(waitEnd-waitStart).count();
        ++s.stageSamples;
    }
    int error=-1;
    nativeCheck(cudaMemcpy(&error,status,sizeof(int),cudaMemcpyDeviceToHost));
    if(error)throw std::runtime_error("Native ESP device numerical error");
    if(s.computeEnergyAndVirial){
        nativeCheck(cudaMemcpy(&s.energy,energy,sizeof(double),cudaMemcpyDeviceToHost));
        nativeCheck(cudaMemcpy(s.virial,virial,6*sizeof(double),cudaMemcpyDeviceToHost));
    }
    if(gpu->settings.useGpuForceReduction){
        ++s.deviceForceSteps;
        gpu->archSpecific->pmeForcesReady.markEvent(gpu->archSpecific->pmeStream_);
    }else{
        ++s.hostForceSteps;
        nativeCheck(cudaMemcpyAsync(gpu->staging.h_forces.data(),gpu->kernelParams->atoms.d_forces,
            gpu->kernelParams->atoms.nAtoms*sizeof(gmx::RVec),cudaMemcpyDeviceToHost,s.stream));
    }
    if(s.count==1 || s.count==s.limit){
        std::ofstream out(std::string(std::getenv("SPIRAL_GPU_NATIVE_DIR"))+"/native-"+std::to_string(s.count)+".json");
        out<<std::setprecision(17)<<"{\"frame\":"<<s.count<<",\"limit\":"<<s.limit
           <<",\"configured_step_limit\":"<<spiralNativeStepLimit()
           <<",\"order\":"<<pme->pme_order<<",\"mesh\":["<<pme->nkx<<','<<pme->nky<<','<<pme->nkz<<']'
           <<",\"native_gpu_force_reduction\":"<<(gpu->settings.useGpuForceReduction?"true":"false")
           <<",\"device_force_steps\":"<<s.deviceForceSteps<<",\"host_force_steps\":"<<s.hostForceSteps
           <<",\"scalar_steps\":"<<s.scalarSteps<<",\"force_only_steps\":"<<s.forceOnlySteps
           <<",\"energy\":"<<s.energy<<",\"compute_energy_virial\":"<<(s.computeEnergyAndVirial?"true":"false")
           <<",\"diagnostic_scalar_sync\":true";
        if(s.computeEnergyAndVirial){
            out<<",\"reciprocal_virial\":[";
            for(int k=0;k<6;++k)out<<(k?",":"")<<s.virial[k];
            out<<']';
        }
        if(s.stageTiming && s.stageSamples>0){
            const double n=s.stageSamples;
            out<<",\"stage_timing\":{\"samples\":"<<s.stageSamples
               <<",\"spread_forward_ms_avg\":"<<s.spreadForwardMs/n
               <<",\"solve_gather_force_ms_avg\":"<<s.solveGatherForceMs/n
               <<",\"host_wait_ms_avg\":"<<s.hostWaitMs/n<<'}';
        }
        out<<"}\n";
        if(!out)throw std::runtime_error("Native receipt failed");
    }
}
static PmeOutput spiralNativeGetOutput(gmx_pme_t* pme,bool energyAndVirial,real lambda){
    if(!spiralNativeRequested())return pme_gpu_getOutput(pme,energyAndVirial,lambda);
    auto output=pme_gpu_getOutput(pme,false,lambda);
    if(energyAndVirial){
        output.coulombEnergy_=nativeEsp.energy;
        const int axes[6][2]={{0,0},{1,1},{2,2},{0,1},{0,2},{1,2}};
        for(int k=0;k<6;++k){int a=axes[k][0],b=axes[k][1];output.coulombVirial_[a][b]=output.coulombVirial_[b][a]=nativeEsp.virial[k];}
    }
    return output;
}
