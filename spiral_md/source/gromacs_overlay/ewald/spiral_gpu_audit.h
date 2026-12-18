// Bounded rerun only; multi-frame mode requires the CPU reciprocal shadow.
#include "gromacs/simd/simd.h"
#include "host_timing.h"
#include "lean_host.h"
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>
extern "C" int spiralEspReciprocal(int,int,int,int,float,const float*,const float*,const float*,
    const float*,const float*,const float*,float*,double*,char*,int);
extern "C" int spiralEspReciprocalVirial(int,int,int,int,int,float,const float*,const float*,const float*,
    const float*,const float*,const float*,const float*,float*,double*,double*,char*,int);
extern "C" int spiralEspContextReset();
extern "C" int spiralEspReciprocalBox(int,int,const int*,const float*,int,int,int,int,float,
    const float*,const float*,const float*,const float*,const float*,const float*,const float*,float*,double*,double*,char*,int);
extern "C" void spiralEspContextStats(unsigned long long*,unsigned long long*,unsigned long long*,int*);
struct SpiralMdState {
    const gmx_pme_t* owner=nullptr;
    int limit=0;
    double maxForce=0,maxEnergy=0,maxVirial=0;
};
static SpiralMdState& spiralMdState(){static SpiralMdState state;return state;}
static bool spiralMdRequested(){return std::getenv("SPIRAL_GPU_MD_EXPERIMENT")!=nullptr;}
static bool spiralFcrnRequested(){
    const char* value=std::getenv("SPIRAL_GPU_FCRN_EXPERIMENT");
    if(value && std::string(value)!="1")throw std::runtime_error("Invalid FcRn experiment flag");
    return value!=nullptr;
}
static void spiralGpuMdInit(const gmx_pme_t* pme,const t_inputrec* ir){
    if(!spiralMdRequested())return;
    int maxSteps=spiralFcrnRequested()?200:10000;
    if(const char* bench=std::getenv("SPIRAL_GPU_BENCHMARK_STEPS")){
        std::string value(bench);
        if(!spiralFcrnRequested() || (value!="2000" && value!="50000"))
            throw std::runtime_error("Unsupported explicit FcRn benchmark bound");
        maxSteps=value=="2000"?2000:50000;
        const char* skip=std::getenv("SPIRAL_GPU_SKIP_CPU_RECIPROCAL");
        if(ir->nsteps!=maxSteps || !skip || std::string(skip)!="1"
           || ir->etc!=TemperatureCoupling::VRescale)
            throw std::runtime_error("Benchmark requires exact step bound and NVT GPU offload");
        std::fprintf(stderr,"SPIRAL explicit FcRn benchmark bound: %d steps\n",maxSteps);
    }
    if(std::string(std::getenv("SPIRAL_GPU_MD_EXPERIMENT"))!="1" || !std::getenv("SPIRAL_GPU_AUDIT_DIR")
       || std::getenv("SPIRAL_GPU_AUDIT_FRAMES") || ir->eI!=IntegrationAlgorithm::MD
       || (ir->etc!=TemperatureCoupling::No && !(spiralFcrnRequested() && ir->etc==TemperatureCoupling::VRescale))
       || ir->pressureCouplingOptions.epc!=PressureCoupling::No
       || ir->nsteps<1 || ir->nsteps>maxSteps || ir->init_step!=0
       || ir->delta_t>(spiralFcrnRequested()?0.002:0.001)
       || ir->delta_t<=0 || (!spiralFcrnRequested() && ir->nstcalcenergy!=1))
        throw std::runtime_error("Unsupported bounded NVE experiment configuration");
    auto& state=spiralMdState();
    if(state.owner)throw std::runtime_error("Only one experimental PME owner is supported");
    state.owner=pme;state.limit=int(ir->nsteps)+1;
}
static void spiralGpuMdDestroy(const gmx_pme_t* pme){
    auto& state=spiralMdState();
    if(state.owner!=pme)return;
    int status=spiralEspContextReset();
    std::fprintf(stderr,"SPIRAL MD owner destruction: context reset status %d\n",status);
    state.owner=nullptr;
}

static int spiralGpuFrameLimit(){
    if(spiralMdRequested())return spiralMdState().limit;
    const char* value=std::getenv("SPIRAL_GPU_AUDIT_FRAMES");
    if(!value)return 1;
    std::string text(value);
    for(int i=1;i<=16;++i)if(text==std::to_string(i))return i;
    throw std::runtime_error("GPU audit frame limit must be an integer from 1 to 16");
}
static std::string spiralGpuReceipt(int frame,int limit){
    return std::string(std::getenv("SPIRAL_GPU_AUDIT_DIR"))+
        (limit==1?"/audit.json":"/audit-frame-"+std::to_string(frame)+".json");
}

static bool spiralGpuSkipRequested() {
    const char* mode=std::getenv("SPIRAL_GPU_SKIP_CPU_RECIPROCAL");
    if(!mode)return false;
    if(std::string(mode)!="1" || !std::getenv("SPIRAL_GPU_AUDIT_DIR"))
        throw std::runtime_error("Invalid GPU skip-CPU configuration");
    const char* derivative=std::getenv("SPIRAL_GPU_VIRIAL_DERIVATIVE");
    if((!derivative || std::string(derivative)!="energy") && !spiralMdRequested())
        throw std::runtime_error("Skip-CPU path requires energy-consistent virial candidate");
    return true;
}

struct SpiralGpuAudit {
    bool active=false,skipCpu=false;
    int frame=0,limit=1;
    std::vector<float> initial,forces;
    double energy=0,forceRelative=0;
    double virial[6]={0};
};
static SpiralGpuAudit spiralGpuStart(const gmx_pme_t* pme,const PmeAtomComm& atc,const matrix box) {
    SpiralHostTimer timer("audit.guards");
    SpiralGpuAudit result;
    const char* path=std::getenv("SPIRAL_GPU_AUDIT_DIR");
    if(!path) return result;
    std::ifstream command("/proc/self/cmdline",std::ios::binary);
    std::string token;bool rerun=false;
    while(std::getline(command,token,'\0')) if(token=="-rerun")rerun=true;
    if(!rerun && !spiralMdRequested()) throw std::runtime_error("GPU audit requires explicit mdrun -rerun");
    if(spiralMdRequested() && (rerun || spiralMdState().owner!=pme))throw std::runtime_error("Experimental MD owner mismatch or rerun requested");
    result.skipCpu=spiralGpuSkipRequested();
    result.limit=spiralGpuFrameLimit();
    if(result.limit>1 && result.skipCpu && !spiralMdRequested())throw std::runtime_error("Multi-frame GPU audit requires CPU shadow");
    static int evaluations=0,limit=0;
    static const gmx_pme_t* owner=nullptr;
    if(evaluations && (owner!=pme || limit!=result.limit))throw std::runtime_error("GPU audit owner or frame limit changed");
    if(evaluations>=result.limit)throw std::runtime_error(result.limit==1?
        "GPU audit permits exactly one PME evaluation, not production MD":"GPU audit frame limit exceeded");
    owner=pme;limit=result.limit;result.frame=++evaluations;
    if(!spiralMdRequested() || result.frame==1)
        std::fprintf(stderr,"SPIRAL GPU: bounded evaluation %d/%d, CPU shadow %s. Experimental, not production validated.\n",result.frame,result.limit,result.skipCpu?"OFF":"ON");
    const bool fcrn=spiralFcrnRequested();
    if(pme->nnodes!=1 || pme->nthread!=1 || pme->bFEP || pme->doLJ
       || (!fcrn && (pme->pme_order!=6 || pme->nkx!=32 || pme->nky!=32 || pme->nkz!=32 || atc.numAtoms()!=2652))
       || (fcrn && atc.numAtoms()!=116766)
       || pme->pswf_rcoulomb!=1 || pme->epsilon_r!=1)
        throw std::runtime_error("Unsupported GPU audit configuration");
    for(int i=0;i<3;++i) for(int j=0;j<3;++j)
        if((i!=j && std::abs(box[i][j])>1e-6) || (i==j && (!std::isfinite(box[i][j]) || box[i][j]<=0 || (!fcrn && std::abs(box[i][j]-3.f)>1e-6))))
            throw std::runtime_error("GPU audit requires an orthorhombic box, or 3 nm cube in water mode");
    if((!spiralMdRequested() || result.frame==1 || result.frame==result.limit)
       && std::ifstream(spiralGpuReceipt(result.frame,result.limit)).good()) throw std::runtime_error("Existing GPU audit receipt");
    constexpr int width=GMX_SIMD_REAL_WIDTH;
    timer.next("audit.pack");
    const int order=pme->pme_order;
    const int padded=((order+width-1)/width)*width;
    const int nw=pme->spread_pswf.size()/padded,nd=pme->spread_pswf_derivative.size()/padded;
    auto unpack=[&](const auto& c,int count){
        std::vector<float> v(order*count);
        for(int k=0;k<order;++k) for(int j=0;j<count;++j)
            v[k*count+j]=c[(k/width)*width*count+j*width+k%width];
        return v;
    };
    auto w=unpack(pme->spread_pswf,nw),d=unpack(pme->spread_pswf_derivative,nd);
    std::vector<float> mods,coords(3*atc.numAtoms()),q(atc.numAtoms());
    for(int j=0;j<3;++j)mods.insert(mods.end(),pme->bsp_mod[j].begin(),pme->bsp_mod[j].end());
    const bool keepInitial=!result.skipCpu || !spiralLeanHost();
    if(keepInitial)result.initial.resize(coords.size());
    result.forces.resize(coords.size());
    for(int a=0;a<atc.numAtoms();++a){
        q[a]=atc.coefficient[a];
        for(int j=0;j<3;++j){
            coords[3*a+j]=atc.idx[a][j]+atc.fractx[a][j];
            if(keepInitial)result.initial[3*a+j]=atc.f[a][j];
        }
    }
    char error[1024]={0};
    const int mesh[3]={pme->nkx,pme->nky,pme->nkz};const float lengths[3]={box[0][0],box[1][1],box[2][2]};
    timer.next("audit.api");
    if(spiralEspReciprocalBox(atc.numAtoms(),order,mesh,lengths,nw,nd,pme->pswf_split_fun_fourier.size(),
        pme->pswf_split_fun_fourier_der.size(),pme->pswf_split_coeff_q,
        w.data(),d.data(),pme->pswf_split_fun_fourier.data(),pme->pswf_split_fun_fourier_der.data(),mods.data(),coords.data(),q.data(),
        result.forces.data(),&result.energy,result.virial,error,sizeof(error))) throw std::runtime_error(error);
    result.active=true;
    return result;
}
static void spiralGpuApply(PmeAtomComm& atc,SpiralGpuAudit& audit) {
    SpiralHostTimer timer("audit.apply");
    if(!audit.active)return;
    if(audit.skipCpu && spiralLeanHost()){
        for(int a=0;a<atc.numAtoms();++a)for(int j=0;j<3;++j)
            atc.f[a][j]+=audit.forces[a*3+j];
        audit.forceRelative=0;
        return;
    }
    double error=0,norm=0;
    for(int a=0;a<atc.numAtoms();++a)for(int j=0;j<3;++j){
        int i=a*3+j;double cpu=double(atc.f[a][j])-audit.initial[i];
        error+=(cpu-audit.forces[i])*(cpu-audit.forces[i]);norm+=cpu*cpu;
        atc.f[a][j]=audit.initial[i]+audit.forces[i];
    }
    audit.forceRelative=audit.skipCpu?0:std::sqrt(error/std::max(norm,1e-30));
    if(!audit.skipCpu && (!std::isfinite(audit.forceRelative) || audit.forceRelative>2e-5))
    {
        double initialNorm=0,gpuNorm=0;
        for(size_t i=0;i<audit.forces.size();++i){initialNorm+=double(audit.initial[i])*audit.initial[i];gpuNorm+=double(audit.forces[i])*audit.forces[i];}
        std::fprintf(stderr,"SPIRAL force failure: initial_norm=%g cpu_increment_norm=%g gpu_norm=%g\n",std::sqrt(initialNorm),std::sqrt(norm),std::sqrt(gpuNorm));
        throw std::runtime_error("GPU integration force audit failed: relative="+std::to_string(audit.forceRelative));
    }
}
static void spiralGpuEnergy(PmeOutput& output,const SpiralGpuAudit& audit) {
    if(!audit.active)return;
    double cpu=audit.skipCpu?0:output.coulombEnergy_;
    double relative=std::abs(cpu-audit.energy)/std::max(1.0,std::abs(cpu));
    const int axes[6][2]={{0,0},{1,1},{2,2},{0,1},{0,2},{1,2}};
    double cpuVirial[6]={0},error=0,norm=0;
    for(int k=0;k<6;++k){
        int i=axes[k][0],j=axes[k][1];
        if(!audit.skipCpu)cpuVirial[k]=output.coulombVirial_[i][j];
        double delta=cpuVirial[k]-audit.virial[k];
        error+=(i==j?1:2)*delta*delta;norm+=(i==j?1:2)*cpuVirial[k]*cpuVirial[k];
    }
    double virialRelative=std::sqrt(error/std::max(norm,1e-30));
    if(spiralMdRequested() && !audit.skipCpu){
        auto& state=spiralMdState();
        state.maxForce=std::max(state.maxForce,audit.forceRelative);
        state.maxEnergy=std::max(state.maxEnergy,relative);
        state.maxVirial=std::max(state.maxVirial,virialRelative);
    }
    const char* derivative=std::getenv("SPIRAL_GPU_VIRIAL_DERIVATIVE");
    bool consistent=derivative && std::string(derivative)=="energy";
    if(!audit.skipCpu && (!std::isfinite(relative) || relative>2e-5 || !std::isfinite(virialRelative) || (!consistent && virialRelative>2e-5)))
        throw std::runtime_error("GPU integration energy/virial audit failed: energy="+std::to_string(relative)+" virial="+std::to_string(virialRelative));
    output.coulombEnergy_=audit.energy;
    for(int k=0;k<6;++k){int i=axes[k][0],j=axes[k][1];output.coulombVirial_[i][j]=output.coulombVirial_[j][i]=audit.virial[k];}
    unsigned long long created=0,calls=0,released=0;int active=0;
    if(!spiralMdRequested() && audit.frame==audit.limit && spiralEspContextReset()!=0)throw std::runtime_error("GPU context release failed");
    if(spiralMdRequested() && audit.frame!=1 && audit.frame!=audit.limit)return;
    spiralEspContextStats(&created,&calls,&released,&active);
    auto path=spiralGpuReceipt(audit.frame,audit.limit);
    std::ofstream out(path);
    out<<std::setprecision(17)<<"{\"gpu_force_applied\":true,\"gpu_energy_applied\":true,\"gpu_virial_applied\":true,\"cpu_shadow_retained\":"<<(audit.skipCpu?"false":"true")
       <<",\"virial_source\":\"GPU\",\"virial_derivative_source\":\""<<(consistent?"energy-polynomial":"author-independent-fit")
       <<"\",\"gpu_reciprocal_energy\":"<<audit.energy;
    if(!audit.skipCpu)out<<",\"force_relative_l2\":"<<audit.forceRelative<<",\"cpu_reciprocal_energy\":"<<cpu
        <<",\"energy_relative_difference\":"<<relative<<",\"virial_relative_frobenius\":"<<virialRelative
        <<",\"virial_cpu_agreement_passed\":"<<(virialRelative<2e-5?"true":"false");
    out<<",\"gpu_virial\":[";
    for(int k=0;k<6;++k)out<<(k?",":"")<<audit.virial[k];
    out<<"]";
    if(!audit.skipCpu){out<<",\"cpu_virial\":[";for(int k=0;k<6;++k)out<<(k?",":"")<<cpuVirial[k];out<<"]";}
    if(spiralMdRequested())out<<",\"experimental_md\":true,\"max_shadow_force_relative\":"<<spiralMdState().maxForce
        <<",\"max_shadow_energy_relative\":"<<spiralMdState().maxEnergy
        <<",\"max_shadow_virial_relative\":"<<spiralMdState().maxVirial;
    out<<",\"frame\":"<<audit.frame<<",\"frame_limit\":"<<audit.limit
       <<",\"context_created\":"<<created<<",\"context_calls\":"<<calls
       <<",\"context_released\":"<<released<<",\"context_active\":"<<active<<"}\n";
    if(!out)throw std::runtime_error("Failed writing GPU audit receipt");
}
