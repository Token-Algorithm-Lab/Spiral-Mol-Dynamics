#pragma once

__device__ inline float spiralEspShortPolynomial(const float* coefficients, int count, float x)
{
    float value = coefficients[0];
    for (int k = 1; k < count; ++k)
    {
        value = fmaf(x, value, coefficients[k]);
    }
    return value;
}

// Returns x*P'(x)-P(x), the radial force factor for P(x)/r.
__device__ inline float spiralEspShortEnergyForce(const float* coefficients, int count, float x)
{
    float energy = coefficients[0];
    float derivative = 0;
    for (int k = 1; k < count; ++k)
    {
        derivative = fmaf(x, derivative, energy);
        energy = fmaf(x, energy, coefficients[k]);
    }
    return fmaf(x, derivative, -energy);
}
