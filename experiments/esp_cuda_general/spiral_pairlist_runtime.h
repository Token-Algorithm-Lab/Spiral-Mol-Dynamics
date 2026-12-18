#pragma once

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SpiralPairlistCounts
{
    int sci;
    int packed;
    int exclusions;
    int pairs;
} SpiralPairlistCounts;

int spiralPairlistPrepare(const float* boxes, const int* clusters, const float* positions,
                          const int* atomIndices, const int* cells,
                          const int* exclusionOffsets, const int* exclusionValues,
                          int nCells, int nRealAtoms, int nExclusionValues,
                          const float* box, float rlist, float rbb2,
                          int targetPairs, float estimatedPairs,
                          SpiralPairlistCounts* counts, char* error, int capacity);

int spiralPairlistCopySci(void* hostSci, int count, char* error, int capacity);

int spiralPairlistCopyDevice(void* sci, void* packed, void* exclusions,
                             void* stream, char* error, int capacity);

int spiralPairlistReady(void);

#ifdef __cplusplus
}
#endif
