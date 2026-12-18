#pragma once
#include "native_resident_config.h"
void spiralNativeRegister(const gmx_pme_t*,int);
void spiralNativeDestroy(const gmx_pme_t*);
static void spiralNativeGuard(const t_inputrec* ir){
    const char* shortRange=std::getenv("SPIRAL_GPU_SHORT_RANGE");
    const char* stockShortRange=std::getenv("SPIRAL_GPU_NATIVE_ALLOW_STOCK_SR");
    const bool shortRangeEnabled=shortRange && std::string(shortRange)=="1";
    const bool stockShortRangeEnabled=stockShortRange && std::string(stockShortRange)=="1";
    if((!shortRangeEnabled && !stockShortRangeEnabled) || !std::getenv("SPIRAL_GPU_NATIVE_DIR")
       || !spiralNativeOrderSupported(ir->pme_order) || ir->nsteps<1 || ir->nsteps>spiralNativeStepLimit() || ir->init_step!=0
       || !spiralNativeLayoutSupported(ir->pme_order,ir->nkx,ir->nky,ir->nkz)
       || ir->eI!=IntegrationAlgorithm::MD
       || (ir->etc!=TemperatureCoupling::VRescale && ir->etc!=TemperatureCoupling::No)
       || (ir->pressureCouplingOptions.epc!=PressureCoupling::No
           && ir->pressureCouplingOptions.epc!=PressureCoupling::CRescale)
       || (ir->pressureCouplingOptions.epc==PressureCoupling::CRescale
           && ir->pressureCouplingOptions.epct!=PressureCouplingType::Isotropic
           && ir->pressureCouplingOptions.epct!=PressureCouplingType::SemiIsotropic)
       || ir->delta_t<=0 || ir->delta_t>0.002
       || ir->rcoulomb!=1 || ir->epsilon_r!=1)
        throw std::runtime_error("Unsupported bounded native ESP configuration");
}
