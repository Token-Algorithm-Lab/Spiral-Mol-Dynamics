#pragma once
#include "native_resident_config.h"
void spiralNativeRegister(const gmx_pme_t*,int);
void spiralNativeDestroy(const gmx_pme_t*);
static void spiralNativeGuard(const t_inputrec* ir){
    const char* shortRange=std::getenv("SPIRAL_GPU_SHORT_RANGE");
    if(!shortRange || std::string(shortRange)!="1" || !std::getenv("SPIRAL_GPU_NATIVE_DIR")
       || !spiralNativeOrderSupported(ir->pme_order) || ir->nsteps<1 || ir->nsteps>spiralNativeStepLimit() || ir->init_step!=0
       || !spiralNativeLayoutSupported(ir->pme_order,ir->nkx,ir->nky,ir->nkz)
       || ir->eI!=IntegrationAlgorithm::MD
       || (ir->etc!=TemperatureCoupling::VRescale && ir->etc!=TemperatureCoupling::No)
       || ir->pressureCouplingOptions.epc!=PressureCoupling::No || ir->delta_t<=0 || ir->delta_t>0.002
       || ir->rcoulomb!=1 || ir->epsilon_r!=1)
        throw std::runtime_error("Unsupported bounded native ESP configuration");
}
