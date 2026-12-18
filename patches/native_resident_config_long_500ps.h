#pragma once
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

static bool spiralNativeRequested(){
    const char* flag=std::getenv("SPIRAL_GPU_NATIVE");
    if(flag && std::string(flag)!="1")throw std::runtime_error("Invalid native ESP flag");
    return flag!=nullptr;
}
static int spiralNativeStepLimit(){
    const char* value=std::getenv("SPIRAL_GPU_BENCHMARK_STEPS");
    if(!value)return 200;
    if(std::string(value)=="5000")return 5000;
    if(std::string(value)=="50000")return 50000;
    if(std::string(value)=="250000")return 250000;
    throw std::runtime_error("Invalid native ESP benchmark step limit");
}
static bool spiralNativeOrderSupported(int order){return order==4 || order==6;}
static bool spiralNativeGeneralRequested(){
    const char* flag=std::getenv("SPIRAL_GPU_GENERAL_EXPERIMENT");
    if(flag && std::string(flag)!="1")throw std::runtime_error("Invalid general ESP experiment flag");
    return flag!=nullptr;
}
static bool spiralNativeLayoutSupported(int order,int nx,int ny,int nz){
    if(spiralNativeGeneralRequested()){
        if(!spiralNativeOrderSupported(order) || nx<order || ny<order || nz<order
           || nx>256 || ny>256 || nz>256)return false;
        return static_cast<long long>(nx)*ny*nz<=4194304;
    }
    const int side=order==4?96:(order==6?72:0);
    return side>0 && nx==side && ny==side && nz==side;
}
template<class Coefficients>
static std::vector<float> spiralNativeUnpack(const Coefficients& packed,int order,int width){
    if(!spiralNativeOrderSupported(order) || width<1)
        throw std::runtime_error("Unsupported ESP coefficient layout");
    const int padded=((order+width-1)/width)*width;
    if(packed.empty() || packed.size()%padded!=0)
        throw std::runtime_error("Truncated ESP coefficient layout");
    const int count=packed.size()/padded;
    if(count>20)throw std::runtime_error("ESP coefficient capacity exceeded");
    std::vector<float> values(order*count);
    for(int a=0;a<order;++a)for(int j=0;j<count;++j)
        values[a*count+j]=packed[(a/width)*width*count+j*width+a%width];
    return values;
}
