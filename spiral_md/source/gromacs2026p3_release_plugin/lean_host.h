#pragma once
#include <cstdlib>
#include <stdexcept>
#include <string>

static bool spiralLeanHost(){
    const char* value=std::getenv("SPIRAL_GPU_LEAN_HOST");
    if(!value)return false;
    if(std::string(value)!="1")throw std::runtime_error("Invalid lean host flag");
    return true;
}
