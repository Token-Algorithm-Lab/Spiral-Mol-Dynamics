#pragma once
#include <cstdlib>
#include <cstdio>
#include <stdexcept>
#include <string>

static bool spiralSkipHostWeights(const gmx_pme_t* pme, bool doSpreading)
{
    const char* flag=std::getenv("SPIRAL_GPU_SKIP_HOST_WEIGHTS");
    if(!flag)return false;
    if(std::string(flag)!="1")throw std::runtime_error("Invalid skip-host-weights flag");
    // Shadow rebuilds CPU weights after the GPU result, on the same coordinates.
    if(doSpreading)return false;
    auto one=[](const char* name){const char* v=std::getenv(name);return v && std::string(v)=="1";};
    if(!one("SPIRAL_GPU_MD_EXPERIMENT")
       || !one("SPIRAL_GPU_FCRN_EXPERIMENT") || !std::getenv("SPIRAL_GPU_AUDIT_DIR")
       || pme->nnodes!=1 || pme->nthread!=1 || pme->bFEP || pme->doLJ)
        throw std::runtime_error("Skip host weights requires bounded single-thread FcRn GPU offload");
    static bool reported=false;
    if(!reported){std::fprintf(stderr,"SPIRAL host weights skipped; original interpolation indices retained\n");reported=true;}
    return true;
}
