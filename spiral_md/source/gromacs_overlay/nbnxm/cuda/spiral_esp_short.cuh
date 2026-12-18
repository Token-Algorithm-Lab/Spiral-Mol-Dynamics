#pragma once

// Same descending-order Horner evaluation as the author's CPU SIMD path.
__device__ inline float spiralEspShortPolynomial(const float* c,int n,float x)
{
    float value=c[0];
    for(int k=1;k<n;++k)value=fmaf(x,value,c[k]);
    return value;
}

// Return x*P'(x)-P(x), the radial force factor for P(x)/r.
__device__ inline float spiralEspShortEnergyForce(const float* c,int n,float x)
{
    if(n<=0)return 0.0F;
    float energy=c[0];
    float derivative=0.0F;
    for(int k=1;k<n;++k)
    {
        derivative=fmaf(x,derivative,energy);
        energy=fmaf(x,energy,c[k]);
    }
    return fmaf(x,derivative,-energy);
}
