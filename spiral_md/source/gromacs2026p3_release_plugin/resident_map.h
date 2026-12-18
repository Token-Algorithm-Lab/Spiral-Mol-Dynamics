#pragma once
namespace esp {
struct ResidentMap {
    int mesh[3];
    int tableSize[3];
    float reciprocalBox[3];
    float shift;
    const int* index[3];
    const float* fractionShift[3];
};
}
