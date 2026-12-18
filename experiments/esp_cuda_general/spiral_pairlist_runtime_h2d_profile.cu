// Experimental single-GPU final-list handoff for general periodic systems.
#define SPIRAL_PAIRLIST_DEVICE_LIBRARY
#include "spiral_pairlist_device.cu"
#include "spiral_pairlist_runtime.h"

#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>

using ProfileClock = std::chrono::steady_clock;

struct PairlistProfile
{
    bool enabled = false;
    ProfileClock::time_point prepareStarted{};
    double inputH2dMs = 0;
    double boxesH2dMs = 0;
    double positionsH2dMs = 0;
    double clustersH2dMs = 0;
    double atomIndicesH2dMs = 0;
    double cellsH2dMs = 0;
    double exclusionOffsetsH2dMs = 0;
    double exclusionValuesH2dMs = 0;
    size_t boxesBytes = 0;
    size_t positionsBytes = 0;
    size_t clustersBytes = 0;
    size_t atomIndicesBytes = 0;
    size_t cellsBytes = 0;
    size_t exclusionOffsetsBytes = 0;
    size_t exclusionValuesBytes = 0;
    double enumerateMs = 0;
    double shapeMs = 0;
    double exclusionsMs = 0;
    double balanceMs = 0;
    double finalizeMs = 0;
    double prepareMs = 0;
    double copySciMs = 0;
};

static double elapsedMilliseconds(ProfileClock::time_point begin, ProfileClock::time_point end)
{
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

template<typename T>
struct DeviceArray
{
    T* pointer = nullptr;
    size_t capacity = 0;

    void ensure(size_t count, const char* name)
    {
        if (count <= capacity)
        {
            return;
        }
        if (pointer)
        {
            check(cudaFree(pointer), name);
        }
        check(cudaMalloc(&pointer, count * sizeof(T)), name);
        capacity = count;
    }
};

struct SpiralListWorkspace
{
    int device = -1;
    int sciCount = 0;
    int packedCount = 0;
    int exclusionCount = 0;
    int pairCount = 0;
    bool ready = false;
    unsigned long long profileCalls = 0;
    PairlistProfile profile;

    DeviceArray<float> boxes, positions;
    DeviceArray<int> clusters, atomIndices, cells, exclusionOffsets, exclusionValues;
    DeviceArray<CellBounds> bounds;
    DeviceArray<int> counts, overflow, errors;
    DeviceArray<Candidate> dense;
    DeviceArray<int> groupOffset, sciOffset, groupBlockTotal, sciBlockTotal;
    DeviceArray<int> groupBlockOffset, sciBlockOffset, totals;
    DeviceArray<Sci> rawSci, balancedSci;
    DeviceArray<CjPacked> packed;
    DeviceArray<Exclusion> denseExclusions, sparseExclusions;
    DeviceArray<int> sparseFlags, sparseOffset, sparseScratch;
    DeviceArray<int> sparseBlockTotal, sparseBlockOffset, sparseTotals;
    DeviceArray<int> pairCounts, pairPrefix, pairBlockTotal, pairBlockOffset, pairTotals;
    DeviceArray<int> segmentCounts, segmentOffset, segmentBlockTotal;
    DeviceArray<int> segmentBlockOffset, segmentTotals;
};

static SpiralListWorkspace& workspace()
{
    static SpiralListWorkspace state;
    return state;
}

static std::mutex& workspaceMutex()
{
    static std::mutex mutex;
    return mutex;
}

static int fail(const std::exception& problem, char* error, int capacity)
{
    if (error && capacity > 0)
    {
        std::snprintf(error, capacity, "%s", problem.what());
    }
    return 1;
}

extern "C" int spiralPairlistPrepare(const float* boxes, const int* clusters,
                                      const float* positions, const int* atomIndices,
                                      const int* cells, const int* exclusionOffsets,
                                      const int* exclusionValues, int nCells, int nRealAtoms,
                                      int nExclusionValues, const float* boxValues, float rlist,
                                      float rbb2, int targetPairs, float estimatedPairs,
                                      SpiralPairlistCounts* output, char* error, int capacity)
{
    std::lock_guard<std::mutex> guard(workspaceMutex());
    try
    {
        SpiralListWorkspace& s = workspace();
        s.ready = false;
        s.profile = {};
        s.profile.enabled = std::getenv("SPIRAL_MD_GPU_FULL_LIST_PROFILE") != nullptr;
        s.profile.prepareStarted = ProfileClock::now();
        auto stageStarted = s.profile.prepareStarted;
        if (!boxes || !clusters || !positions || !atomIndices || !cells
            || !exclusionOffsets || !boxValues || !output
            || (nExclusionValues > 0 && !exclusionValues)
            || nCells <= 0 || nCells > INT_MAX / 23
            || nRealAtoms <= 0 || nRealAtoms > nCells * 64
            || nExclusionValues < 0
            || !(rlist > 0 && rbb2 >= 0 && targetPairs > 0
                 && estimatedPairs > 0))
        {
            throw std::runtime_error("Unsupported Spiral-MD final-list configuration");
        }
        PeriodicBox box{};
        for (int index = 0; index < 9; ++index)
        {
            if (!std::isfinite(boxValues[index]))
            {
                throw std::runtime_error("Non-finite periodic box");
            }
            box.matrix[index] = boxValues[index];
        }
        int device = -1;
        check(cudaGetDevice(&device), "query pair-list device");
        if (s.device >= 0 && s.device != device)
        {
            throw std::runtime_error("Final-list workspace cannot change CUDA device");
        }
        s.device = device;
        const int nSources = nCells * 23;
        const int nBlocks = (nSources + 255) / 256;
        constexpr int candidateCapacity = 512;
        s.boxes.ensure(static_cast<size_t>(nCells) * 8 * 6, "boxes");
        s.positions.ensure(static_cast<size_t>(nCells) * 64 * 4, "positions");
        s.clusters.ensure(nCells, "clusters");
        s.atomIndices.ensure(static_cast<size_t>(nCells) * 64, "atom indices");
        s.cells.ensure(nRealAtoms, "cells");
        s.exclusionOffsets.ensure(nRealAtoms + 1, "exclusion offsets");
        s.exclusionValues.ensure(nExclusionValues, "exclusion values");
        s.bounds.ensure(nCells, "cell bounds");
        s.counts.ensure(nSources, "candidate counts");
        s.overflow.ensure(1, "candidate overflow");
        s.errors.ensure(1, "device errors");
        s.dense.ensure(static_cast<size_t>(nSources) * candidateCapacity, "candidate space");
        s.profile.boxesBytes = static_cast<size_t>(nCells) * 8 * 6 * sizeof(float);
        s.profile.positionsBytes = static_cast<size_t>(nCells) * 64 * 4 * sizeof(float);
        s.profile.clustersBytes = static_cast<size_t>(nCells) * sizeof(int);
        s.profile.atomIndicesBytes = static_cast<size_t>(nCells) * 64 * sizeof(int);
        s.profile.cellsBytes = static_cast<size_t>(nRealAtoms) * sizeof(int);
        s.profile.exclusionOffsetsBytes = static_cast<size_t>(nRealAtoms + 1) * sizeof(int);
        s.profile.exclusionValuesBytes = static_cast<size_t>(nExclusionValues) * sizeof(int);
        auto copyStarted = ProfileClock::now();
        check(cudaMemcpy(s.boxes.pointer, boxes, s.profile.boxesBytes,
                         cudaMemcpyHostToDevice), "copy boxes");
        s.profile.boxesH2dMs = elapsedMilliseconds(copyStarted, ProfileClock::now());
        copyStarted = ProfileClock::now();
        check(cudaMemcpy(s.positions.pointer, positions,
                         s.profile.positionsBytes,
                         cudaMemcpyHostToDevice), "copy positions");
        s.profile.positionsH2dMs = elapsedMilliseconds(copyStarted, ProfileClock::now());
        copyStarted = ProfileClock::now();
        check(cudaMemcpy(s.clusters.pointer, clusters, nCells * sizeof(int),
                         cudaMemcpyHostToDevice), "copy clusters");
        s.profile.clustersH2dMs = elapsedMilliseconds(copyStarted, ProfileClock::now());
        copyStarted = ProfileClock::now();
        check(cudaMemcpy(s.atomIndices.pointer, atomIndices,
                         s.profile.atomIndicesBytes,
                         cudaMemcpyHostToDevice), "copy atom indices");
        s.profile.atomIndicesH2dMs = elapsedMilliseconds(copyStarted, ProfileClock::now());
        copyStarted = ProfileClock::now();
        check(cudaMemcpy(s.cells.pointer, cells, nRealAtoms * sizeof(int),
                         cudaMemcpyHostToDevice), "copy cells");
        s.profile.cellsH2dMs = elapsedMilliseconds(copyStarted, ProfileClock::now());
        copyStarted = ProfileClock::now();
        check(cudaMemcpy(s.exclusionOffsets.pointer, exclusionOffsets,
                         s.profile.exclusionOffsetsBytes, cudaMemcpyHostToDevice),
              "copy exclusion offsets");
        s.profile.exclusionOffsetsH2dMs = elapsedMilliseconds(copyStarted, ProfileClock::now());
        if (nExclusionValues > 0)
        {
            copyStarted = ProfileClock::now();
            check(cudaMemcpy(s.exclusionValues.pointer, exclusionValues,
                             s.profile.exclusionValuesBytes, cudaMemcpyHostToDevice),
                  "copy exclusion values");
            s.profile.exclusionValuesH2dMs = elapsedMilliseconds(copyStarted, ProfileClock::now());
        }
        auto stageFinished = ProfileClock::now();
        s.profile.inputH2dMs = elapsedMilliseconds(stageStarted, stageFinished);
        stageStarted = stageFinished;
        check(cudaMemset(s.counts.pointer, 0, nSources * sizeof(int)), "clear counts");
        check(cudaMemset(s.overflow.pointer, 0, sizeof(int)), "clear overflow");
        check(cudaMemset(s.errors.pointer, 0, sizeof(int)), "clear errors");
        makeCellBounds<<<(nCells + 127) / 128, 128>>>(
                s.boxes.pointer, s.clusters.pointer, nCells, s.bounds.pointer);
        enumerate<<<nSources, 128>>>(s.boxes.pointer, s.clusters.pointer, s.bounds.pointer,
                                     nCells, box, rlist * rlist, candidateCapacity,
                                     s.counts.pointer, s.dense.pointer, s.overflow.pointer);
        int overflow = 0;
        check(cudaMemcpy(&overflow, s.overflow.pointer, sizeof(int), cudaMemcpyDeviceToHost),
              "read candidate overflow");
        if (overflow)
        {
            throw std::runtime_error("Candidate capacity 512 exceeded");
        }
        stageFinished = ProfileClock::now();
        s.profile.enumerateMs = elapsedMilliseconds(stageStarted, stageFinished);
        stageStarted = stageFinished;
        sortCandidates<<<nSources, candidateCapacity>>>(s.boxes.pointer, s.positions.pointer,
                                           s.counts.pointer, s.dense.pointer, candidateCapacity,
                                           box, rlist * rlist, rbb2);
        s.groupOffset.ensure(nSources, "group offsets");
        s.sciOffset.ensure(nSources, "raw SCI offsets");
        s.groupBlockTotal.ensure(nBlocks, "group block totals");
        s.sciBlockTotal.ensure(nBlocks, "SCI block totals");
        s.groupBlockOffset.ensure(nBlocks, "group block offsets");
        s.sciBlockOffset.ensure(nBlocks, "SCI block offsets");
        s.totals.ensure(2, "raw totals");
        prefixBlocks<<<nBlocks, 1>>>(s.counts.pointer, nSources, s.groupOffset.pointer,
                                     s.sciOffset.pointer, s.groupBlockTotal.pointer,
                                     s.sciBlockTotal.pointer);
        prefixBlockTotals<<<1, 1>>>(nBlocks, s.groupBlockTotal.pointer,
                                    s.sciBlockTotal.pointer, s.groupBlockOffset.pointer,
                                    s.sciBlockOffset.pointer, s.totals.pointer);
        addBlockOffsets<<<(nSources + 255) / 256, 256>>>(
                nSources, s.groupOffset.pointer, s.sciOffset.pointer,
                s.groupBlockOffset.pointer, s.sciBlockOffset.pointer);
        int totals[2]{};
        check(cudaMemcpy(totals, s.totals.pointer, sizeof(totals), cudaMemcpyDeviceToHost),
              "read list lengths");
        if (totals[0] <= 0 || totals[1] <= 0)
        {
            throw std::runtime_error("Candidate overflow or empty list");
        }
        stageFinished = ProfileClock::now();
        s.profile.shapeMs = elapsedMilliseconds(stageStarted, stageFinished);
        stageStarted = stageFinished;
        s.rawSci.ensure(totals[1], "raw SCI");
        s.packed.ensure(totals[0], "packed J");
        s.denseExclusions.ensure(1 + 2 * totals[0], "dense exclusion scratch");
        check(cudaMemset(s.denseExclusions.pointer, 0xff,
                         (1 + 2 * totals[0]) * sizeof(Exclusion)),
              "initialize exclusion scratch");
        packList<<<nSources, candidateCapacity / 4>>>(s.counts.pointer, s.groupOffset.pointer,
                                   s.sciOffset.pointer, s.dense.pointer, candidateCapacity,
                                   s.rawSci.pointer, s.packed.pointer);
        applySelfExclusions<<<nSources, candidateCapacity>>>(s.counts.pointer, s.groupOffset.pointer,
                                               s.dense.pointer, candidateCapacity,
                                               s.denseExclusions.pointer);
        applyTopologyExclusions<<<nSources, 64>>>(
                s.counts.pointer, s.groupOffset.pointer, s.dense.pointer, candidateCapacity,
                s.atomIndices.pointer, s.cells.pointer, s.exclusionOffsets.pointer,
                s.exclusionValues.pointer, s.denseExclusions.pointer, s.errors.pointer);

        const int nWarps = 2 * totals[0];
        const int sparseBlocks = (nWarps + 255) / 256;
        s.sparseFlags.ensure(nWarps, "sparse flags");
        s.sparseOffset.ensure(nWarps, "sparse offsets");
        s.sparseScratch.ensure(nWarps, "sparse scan scratch");
        s.sparseBlockTotal.ensure(sparseBlocks, "sparse block totals");
        s.sparseBlockOffset.ensure(sparseBlocks, "sparse block offsets");
        s.sparseTotals.ensure(2, "sparse totals");
        markSparseExclusions<<<(nWarps + 255) / 256, 256>>>(
                s.denseExclusions.pointer, nWarps, s.sparseFlags.pointer);
        prefixBlocks<<<sparseBlocks, 1>>>(s.sparseFlags.pointer, nWarps,
                                          s.sparseOffset.pointer, s.sparseScratch.pointer,
                                          s.sparseBlockTotal.pointer, s.sparseBlockTotal.pointer);
        prefixBlockTotals<<<1, 1>>>(sparseBlocks, s.sparseBlockTotal.pointer,
                                    s.sparseBlockTotal.pointer, s.sparseBlockOffset.pointer,
                                    s.sparseBlockOffset.pointer, s.sparseTotals.pointer);
        addBlockOffsets<<<(nWarps + 255) / 256, 256>>>(
                nWarps, s.sparseOffset.pointer, s.sparseScratch.pointer,
                s.sparseBlockOffset.pointer, s.sparseBlockOffset.pointer);
        int sparseTotals[2]{};
        check(cudaMemcpy(sparseTotals, s.sparseTotals.pointer, sizeof(sparseTotals),
                         cudaMemcpyDeviceToHost), "read sparse lengths");
        stageFinished = ProfileClock::now();
        s.profile.exclusionsMs = elapsedMilliseconds(stageStarted, stageFinished);
        stageStarted = stageFinished;
        s.sparseExclusions.ensure(1 + sparseTotals[0], "sparse exclusions");
        check(cudaMemset(s.sparseExclusions.pointer, 0xff, sizeof(Exclusion)),
              "initialize default exclusion");
        compactSparseExclusions<<<(nWarps + 255) / 256, 256>>>(
                s.denseExclusions.pointer, s.sparseFlags.pointer, s.sparseOffset.pointer,
                nWarps, s.sparseExclusions.pointer, s.packed.pointer);

        s.pairCounts.ensure(nSources, "source pair counts");
        s.pairPrefix.ensure(nSources, "source pair prefix");
        s.pairBlockTotal.ensure(nBlocks, "pair block totals");
        s.pairBlockOffset.ensure(nBlocks, "pair block offsets");
        s.pairTotals.ensure(2, "pair totals");
        s.segmentCounts.ensure(nSources, "segment counts");
        s.segmentOffset.ensure(nSources, "segment offsets");
        s.segmentBlockTotal.ensure(nBlocks, "segment block totals");
        s.segmentBlockOffset.ensure(nBlocks, "segment block offsets");
        s.segmentTotals.ensure(2, "segment totals");
        countSourcePairs<<<(nSources + 255) / 256, 256>>>(
                s.counts.pointer, s.groupOffset.pointer, s.packed.pointer,
                nSources, s.pairCounts.pointer);
        prefixValuesBlocks<<<nBlocks, 1>>>(s.pairCounts.pointer, nSources,
                                           s.pairPrefix.pointer, s.pairBlockTotal.pointer);
        prefixBlockTotals<<<1, 1>>>(nBlocks, s.pairBlockTotal.pointer, s.pairBlockTotal.pointer,
                                    s.pairBlockOffset.pointer, s.pairBlockOffset.pointer,
                                    s.pairTotals.pointer);
        addValueOffsets<<<(nSources + 255) / 256, 256>>>(
                nSources, s.pairPrefix.pointer, s.pairBlockOffset.pointer);
        countBalancedSci<<<nSources, 1>>>(s.counts.pointer, s.groupOffset.pointer,
                                          s.pairPrefix.pointer, s.pairCounts.pointer,
                                          s.packed.pointer, s.segmentCounts.pointer,
                                          targetPairs, estimatedPairs);
        prefixValuesBlocks<<<nBlocks, 1>>>(s.segmentCounts.pointer, nSources,
                                           s.segmentOffset.pointer, s.segmentBlockTotal.pointer);
        prefixBlockTotals<<<1, 1>>>(nBlocks, s.segmentBlockTotal.pointer,
                                    s.segmentBlockTotal.pointer, s.segmentBlockOffset.pointer,
                                    s.segmentBlockOffset.pointer, s.segmentTotals.pointer);
        addValueOffsets<<<(nSources + 255) / 256, 256>>>(
                nSources, s.segmentOffset.pointer, s.segmentBlockOffset.pointer);
        int segmentTotals[2]{};
        int pairTotals[2]{};
        check(cudaMemcpy(segmentTotals, s.segmentTotals.pointer, sizeof(segmentTotals),
                         cudaMemcpyDeviceToHost), "read segment count");
        check(cudaMemcpy(pairTotals, s.pairTotals.pointer, sizeof(pairTotals),
                         cudaMemcpyDeviceToHost), "read pair count");
        stageFinished = ProfileClock::now();
        s.profile.balanceMs = elapsedMilliseconds(stageStarted, stageFinished);
        stageStarted = stageFinished;
        s.balancedSci.ensure(segmentTotals[0], "balanced SCI");
        writeBalancedSci<<<nSources, 1>>>(s.counts.pointer, s.groupOffset.pointer,
                                          s.pairPrefix.pointer, s.pairCounts.pointer,
                                          s.segmentOffset.pointer, s.packed.pointer,
                                          s.balancedSci.pointer, targetPairs, estimatedPairs);
        check(cudaDeviceSynchronize(), "complete device final list");
        int deviceErrors = 0;
        check(cudaMemcpy(&deviceErrors, s.errors.pointer, sizeof(int), cudaMemcpyDeviceToHost),
              "read device list status");
        if (deviceErrors || segmentTotals[0] <= 0 || sparseTotals[0] < 0
            || pairTotals[0] <= 0)
        {
            throw std::runtime_error("Invalid device-built final list");
        }
        stageFinished = ProfileClock::now();
        s.profile.finalizeMs = elapsedMilliseconds(stageStarted, stageFinished);
        s.profile.prepareMs = elapsedMilliseconds(s.profile.prepareStarted, stageFinished);
        s.sciCount = segmentTotals[0];
        s.packedCount = totals[0];
        s.exclusionCount = 1 + sparseTotals[0];
        s.pairCount = pairTotals[0];
        s.ready = true;
        *output = { s.sciCount, s.packedCount, s.exclusionCount, s.pairCount };
        return 0;
    }
    catch (const std::exception& problem)
    {
        workspace().ready = false;
        return fail(problem, error, capacity);
    }
}

extern "C" int spiralPairlistCopySci(void* hostSci, int count, char* error, int capacity)
{
    std::lock_guard<std::mutex> guard(workspaceMutex());
    try
    {
        SpiralListWorkspace& s = workspace();
        if (!s.ready || !hostSci || count != s.sciCount)
        {
            throw std::runtime_error("Invalid host SCI copy request");
        }
        const auto started = ProfileClock::now();
        check(cudaMemcpy(hostSci, s.balancedSci.pointer, count * sizeof(Sci),
                         cudaMemcpyDeviceToHost), "copy host SCI");
        s.profile.copySciMs = elapsedMilliseconds(started, ProfileClock::now());
        return 0;
    }
    catch (const std::exception& problem)
    {
        workspace().ready = false;
        return fail(problem, error, capacity);
    }
}

extern "C" int spiralPairlistCopyDevice(void* sci, void* packed, void* exclusions,
                                         void* stream, char* error, int capacity)
{
    std::lock_guard<std::mutex> guard(workspaceMutex());
    try
    {
        SpiralListWorkspace& s = workspace();
        if (!s.ready || !sci || !packed || !exclusions || !stream)
        {
            throw std::runtime_error("Invalid device list handoff request");
        }
        const cudaStream_t cudaStream = static_cast<cudaStream_t>(stream);
        const auto handoffStarted = ProfileClock::now();
        check(cudaMemcpyAsync(sci, s.balancedSci.pointer, s.sciCount * sizeof(Sci),
                              cudaMemcpyDeviceToDevice, cudaStream), "handoff SCI");
        check(cudaMemcpyAsync(packed, s.packed.pointer, s.packedCount * sizeof(CjPacked),
                              cudaMemcpyDeviceToDevice, cudaStream), "handoff packed J");
        check(cudaMemcpyAsync(exclusions, s.sparseExclusions.pointer,
                              s.exclusionCount * sizeof(Exclusion),
                              cudaMemcpyDeviceToDevice, cudaStream), "handoff exclusions");
        const double handoffEnqueueMs = elapsedMilliseconds(handoffStarted, ProfileClock::now());
        if (s.profile.enabled)
        {
            ++s.profileCalls;
            std::fprintf(stderr,
                         "Spiral-MD pairlist profile: call=%llu input_h2d_ms=%.6f boxes_h2d_ms=%.6f positions_h2d_ms=%.6f clusters_h2d_ms=%.6f atom_indices_h2d_ms=%.6f cells_h2d_ms=%.6f exclusion_offsets_h2d_ms=%.6f exclusion_values_h2d_ms=%.6f boxes_bytes=%zu positions_bytes=%zu clusters_bytes=%zu atom_indices_bytes=%zu cells_bytes=%zu exclusion_offsets_bytes=%zu exclusion_values_bytes=%zu enumerate_ms=%.6f shape_ms=%.6f exclusions_ms=%.6f balance_ms=%.6f finalize_ms=%.6f prepare_ms=%.6f copy_sci_ms=%.6f handoff_enqueue_ms=%.6f\n",
                         s.profileCalls,
                         s.profile.inputH2dMs,
                         s.profile.boxesH2dMs,
                         s.profile.positionsH2dMs,
                         s.profile.clustersH2dMs,
                         s.profile.atomIndicesH2dMs,
                         s.profile.cellsH2dMs,
                         s.profile.exclusionOffsetsH2dMs,
                         s.profile.exclusionValuesH2dMs,
                         s.profile.boxesBytes,
                         s.profile.positionsBytes,
                         s.profile.clustersBytes,
                         s.profile.atomIndicesBytes,
                         s.profile.cellsBytes,
                         s.profile.exclusionOffsetsBytes,
                         s.profile.exclusionValuesBytes,
                         s.profile.enumerateMs,
                         s.profile.shapeMs,
                         s.profile.exclusionsMs,
                         s.profile.balanceMs,
                         s.profile.finalizeMs,
                         s.profile.prepareMs,
                         s.profile.copySciMs,
                         handoffEnqueueMs);
        }
        s.ready = false;
        return 0;
    }
    catch (const std::exception& problem)
    {
        workspace().ready = false;
        return fail(problem, error, capacity);
    }
}

extern "C" int spiralPairlistReady(void)
{
    std::lock_guard<std::mutex> guard(workspaceMutex());
    return workspace().ready ? 1 : 0;
}
