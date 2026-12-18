#include "resident_solver.h"
#include "resident_adapter.cuh"

struct SpiralResident {
    std::unique_ptr<ReciprocalContext> state;
    Buffer<int> error{1};
    cudaStream_t stream;
    float splitC;
    bool fastWrap=false;
    bool realFft=false;
    const float* charge=nullptr;
};
__global__ void residentCheckScalars(const double* energy,const double* virial,int* error){
    if(!isfinite(*energy))atomicExch(error,1);
    for(int k=0;k<6;++k)if(!isfinite(virial[k]))atomicExch(error,1);
}
static int residentFailure(const std::exception& e,char* error,int capacity){
    if(error && capacity>0)std::snprintf(error,capacity,"%s",e.what());
    return 1;
}
static int residentBegin(SpiralResident*,const float*,const float*,const float*,
                         const esp::ResidentMap*,cudaEvent_t,char*,int);
extern "C" int spiralResidentCreate(const SpiralResidentConfig* c,cudaStream_t stream,
                                     SpiralResident** result,char* error,int capacity){
    if(result)*result=nullptr;
    try{
        if(!c || !result || !stream || c->atoms<1 || c->atoms>500000 || (c->order!=4 && c->order!=6)
           || c->nw<1 || c->nw>20 || c->nd<1 || c->nd>20 || c->ns<1 || c->ns>30
           || c->nsd<1 || c->nsd>30 || !std::isfinite(c->splitC) || c->splitC<=0
           || !c->window || !c->derivative || !c->split || !c->splitDerivative || !c->moduli)
            throw std::runtime_error("Unsupported resident configuration (orders 4 and 6 only)");
        for(int a=0;a<3;++a)if(c->mesh[a]<c->order || c->mesh[a]>256)
            throw std::runtime_error("Unsupported resident mesh");
        if(c->mesh[0]*c->mesh[1]*c->mesh[2]>4194304)throw std::runtime_error("Resident mesh bound");
        int device;ck(cudaGetDevice(&device));
        auto handle=std::make_unique<SpiralResident>();
        handle->stream=stream;handle->splitC=c->splitC;
        if(const char* fastWrap=std::getenv("SPIRAL_GPU_FAST_WRAP")){
            if(std::string(fastWrap)!="1")throw std::runtime_error("Invalid fast-wrap flag");
            handle->fastWrap=true;
        }
        if(const char* realFft=std::getenv("SPIRAL_GPU_REAL_FFT")){
            if(std::string(realFft)!="1")throw std::runtime_error("Invalid real-FFT flag");
            handle->realFft=true;
        }
        handle->state=std::make_unique<ReciprocalContext>(c->atoms,c->order,c->nw,c->nd,c->ns,c->nsd,
            device,c->mesh[0],c->mesh[1],c->mesh[2],handle->realFft);
        auto& s=*handle->state;
        s.wc.put(FloatInput(c->window,c->order*c->nw,true));s.dc.put(FloatInput(c->derivative,c->order*c->nd,true));
        s.sc.put(FloatInput(c->split,c->ns,true));s.der.put(FloatInput(c->splitDerivative,c->nsd,true));
        s.mc.put(FloatInput(c->moduli,c->mesh[0]+c->mesh[1]+c->mesh[2],true));
        if(handle->fastWrap)std::fprintf(stderr,"SPIRAL native fast-wrap enabled; PME shifts checked on device\n");
        if(handle->realFft)std::fprintf(stderr,"SPIRAL native real-FFT enabled; Hermitian half-spectrum\n");
        *result=handle.release();return 0;
    }catch(const std::exception& e){return residentFailure(e,error,capacity);}
}
static int residentSubmit(SpiralResident* h,const float* position,const float* charge,
    const float* box,float* output,const esp::ResidentMap* map,
    cudaEvent_t inputReady,cudaEvent_t resultReady,char* error,int capacity){
    try{
        if(!h || !position || !charge || !box || !output || !inputReady || !resultReady)
            throw std::runtime_error("Null resident input or event");
        int device;ck(cudaGetDevice(&device));
        if(device!=h->state->device)throw std::runtime_error("Resident device mismatch");
        for(int a=0;a<3;++a)if(!std::isfinite(box[a]) || box[a]<=0)
            throw std::runtime_error("Invalid resident box");
        int status=residentBegin(h,position,charge,box,map,inputReady,error,capacity);
        if(status)return status;
        status=spiralResidentFinish(h,output,box,true,resultReady,error,capacity);
        if(status)return status;
        return 0;
    }catch(const std::exception& e){return residentFailure(e,error,capacity);}
}
static int residentBegin(SpiralResident* h,const float* position,const float* charge,
    const float* box,const esp::ResidentMap* map,cudaEvent_t inputReady,char* error,int capacity){
    try{
        if(!h || !position || !charge || !box || !inputReady)
            throw std::runtime_error("Null resident input or event");
        int device;ck(cudaGetDevice(&device));
        if(device!=h->state->device)throw std::runtime_error("Resident device mismatch");
        for(int a=0;a<3;++a)if(!std::isfinite(box[a]) || box[a]<=0)
            throw std::runtime_error("Invalid resident box");
        ck(cudaStreamWaitEvent(h->stream,inputReady,0));
        ck(cudaMemsetAsync(h->error.p,0,sizeof(int),h->stream));
        h->charge=charge;
        if(map){
            for(int a=0;a<3;++a)if(map->mesh[a]!=(a==0?h->state->nx:(a==1?h->state->ny:h->state->nz)))
                throw std::runtime_error("Resident mapping mesh mismatch");
            ck(esp::enqueueResidentCoordinates(h->state->atoms,position,h->state->x.p,*map,
                                               h->error.p,h->stream,h->fastWrap));
            position=h->state->x.p;
        }
        enqueueReciprocalSpread(*h->state,position,charge,false,true,h->stream,h->fastWrap);
        return 0;
    }catch(const std::exception& e){return residentFailure(e,error,capacity);}
}
extern "C" int spiralResidentBeginPhysical(SpiralResident* h,const float* position,const float* charge,
    const float* box,const esp::ResidentMap* map,cudaEvent_t inputReady,char* error,int capacity){
    if(!map)return 1;
    return residentBegin(h,position,charge,box,map,inputReady,error,capacity);
}
extern "C" int spiralResidentFinish(SpiralResident* h,float* output,const float* box,
    bool computeEnergyAndVirial,cudaEvent_t resultReady,char* error,int capacity){
    try{
        if(!h || !output || !box || !resultReady)throw std::runtime_error("Null resident finish input");
        int device;ck(cudaGetDevice(&device));
        if(device!=h->state->device)throw std::runtime_error("Resident device mismatch");
        if(!h->charge)throw std::runtime_error("Resident solve has no charge input");
        enqueueReciprocalSolveGather(*h->state,h->charge,h->splitC,box[0],box[1],box[2],false,true,
                                     computeEnergyAndVirial,h->stream,h->fastWrap);
        ck(esp::enqueueResidentForces(h->state->atoms,h->state->force.p,output,box,h->error.p,h->stream));
        if(computeEnergyAndVirial){
        residentCheckScalars<<<1,1,0,h->stream>>>(h->state->energyResult.p,h->state->virialResult.p,h->error.p);
        ck(cudaGetLastError());
        }
        ck(cudaEventRecord(resultReady,h->stream));h->charge=nullptr;return 0;
    }catch(const std::exception& e){return residentFailure(e,error,capacity);}
}
extern "C" int spiralResidentEnqueue(SpiralResident* h,const float* position,const float* charge,
    const float* box,float* output,cudaEvent_t inputReady,cudaEvent_t resultReady,char* error,int capacity){
    return residentSubmit(h,position,charge,box,output,nullptr,inputReady,resultReady,error,capacity);
}
extern "C" int spiralResidentEnqueuePhysical(SpiralResident* h,const float* position,const float* charge,
    const float* box,float* output,const esp::ResidentMap* map,
    cudaEvent_t inputReady,cudaEvent_t resultReady,char* error,int capacity){
    if(!map)return 1;
    return residentSubmit(h,position,charge,box,output,map,inputReady,resultReady,error,capacity);
}
extern "C" int spiralResidentOutputs(SpiralResident* h,const double** energy,const double** virial,const int** error){
    if(!h || !energy || !virial || !error)return 1;
    *energy=h->state->energyResult.p;*virial=h->state->virialResult.p;*error=h->error.p;return 0;
}
extern "C" int spiralResidentDestroy(SpiralResident* h,char* error,int capacity){
    if(!h)return 0;
    try{
        int device;ck(cudaGetDevice(&device));
        if(device!=h->state->device)throw std::runtime_error("Destroy resident on owning device");
        ck(cudaStreamSynchronize(h->stream));delete h;return 0;
    }catch(const std::exception& e){return residentFailure(e,error,capacity);}
}
