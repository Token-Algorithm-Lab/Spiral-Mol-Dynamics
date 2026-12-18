// Device-built GROMACS GPU pair list, including exclusions.
// The existing enumerator supplies bounding-box candidates, not the final list.
#define SPIRAL_PAIRLIST_LIBRARY
#include "spiral_pairlist_candidate.cu"

#include <climits>

struct Exclusion
{
    uint32_t pair[32];
};

static_assert(sizeof(Exclusion) == 128);

__global__ void sortCandidates(const float* boxes, const float* positions, int* counts,
                               Candidate* dense, int capacity, PeriodicBox box,
                               float rlist2, float rbb2)
{
    const int source = blockIdx.x;
    const int thread = threadIdx.x;
    __shared__ Candidate items[512];
    const int originalCount = counts[source];
    const int sortWidth = originalCount <= 1 ? 1 : 1 << (32 - __clz(originalCount - 1));
    Candidate candidate = thread < originalCount
                                  ? dense[static_cast<size_t>(source) * capacity + thread]
                                  : Candidate{ INT_MAX, 0 };
    if (candidate.mask != 0 && __popc(candidate.mask) == 1)
    {
        const int iCluster = source / 23 * 8 + (__ffs(candidate.mask) - 1);
        const int jCluster = candidate.jCluster;
        const int shiftIndex = source % 23;
        float shift[3];
        periodicShift(shiftIndex, box, shift);
        float bboxDistance2 = 0;
        for (int axis = 0; axis < 3; ++axis)
        {
            const float a = lower(boxes, jCluster, axis) - upper(boxes, iCluster, axis)
                            - shift[axis];
            const float b = lower(boxes, iCluster, axis) + shift[axis]
                            - upper(boxes, jCluster, axis);
            const float gap = fmaxf(0.0f, fmaxf(a, b));
            bboxDistance2 += gap * gap;
        }
        if (bboxDistance2 >= rbb2)
        {
            bool inRange = false;
            for (int i = 0; i < 8 && !inRange; ++i)
            {
                for (int j = 0; j < 8 && !inRange; ++j)
                {
                    float distance2 = 0;
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        const float dx = positions[(iCluster * 8 + i) * 4 + axis]
                                         + shift[axis]
                                         - positions[(jCluster * 8 + j) * 4 + axis];
                        distance2 += dx * dx;
                    }
                    inRange = distance2 < rlist2;
                }
            }
            if (!inRange)
            {
                candidate = { INT_MAX, 0 };
            }
        }
    }
    if (thread < sortWidth)
    {
        items[thread] = candidate;
    }
    __syncthreads();
    for (int width = 2; width <= sortWidth; width *= 2)
    {
        for (int stride = width / 2; stride > 0; stride /= 2)
        {
            if (thread < sortWidth)
            {
                const int partner = thread ^ stride;
                if (partner > thread)
                {
                    const bool ascending = (thread & width) == 0;
                    const Candidate left = items[thread];
                    const Candidate right = items[partner];
                    if ((left.jCluster > right.jCluster) == ascending)
                    {
                        items[thread] = right;
                        items[partner] = left;
                    }
                }
            }
            __syncthreads();
        }
    }
    if (thread < originalCount)
    {
        dense[static_cast<size_t>(source) * capacity + thread] = items[thread];
    }
    __syncthreads();
    if (thread == 0)
    {
        int valid = 0;
        while (valid < originalCount && items[valid].jCluster != INT_MAX)
        {
            ++valid;
        }
        counts[source] = valid;
    }
}

__global__ void prefixBlocks(const int* counts, int nSources, int* groupLocal, int* sciLocal,
                             int* groupBlockTotal, int* sciBlockTotal)
{
    const int begin = blockIdx.x * 256;
    int groups = 0;
    int sci = 0;
    for (int lane = 0; lane < 256 && begin + lane < nSources; ++lane)
    {
        const int source = begin + lane;
        groupLocal[source] = groups;
        sciLocal[source] = sci;
        groups += (counts[source] + 3) / 4;
        sci += counts[source] != 0;
    }
    groupBlockTotal[blockIdx.x] = groups;
    sciBlockTotal[blockIdx.x] = sci;
}

__global__ void prefixBlockTotals(int nBlocks, const int* groupBlockTotal,
                                  const int* sciBlockTotal, int* groupBlockOffset,
                                  int* sciBlockOffset, int* totals)
{
    int groups = 0;
    int sci = 0;
    for (int block = 0; block < nBlocks; ++block)
    {
        groupBlockOffset[block] = groups;
        sciBlockOffset[block] = sci;
        groups += groupBlockTotal[block];
        sci += sciBlockTotal[block];
    }
    totals[0] = groups;
    totals[1] = sci;
}

__global__ void addBlockOffsets(int nSources, int* groupLocal, int* sciLocal,
                                const int* groupBlockOffset, const int* sciBlockOffset)
{
    const int source = blockIdx.x * blockDim.x + threadIdx.x;
    if (source < nSources)
    {
        groupLocal[source] += groupBlockOffset[source / 256];
        sciLocal[source] += sciBlockOffset[source / 256];
    }
}

__global__ void packList(const int* counts, const int* groupOffset, const int* sciOffset,
                         const Candidate* dense, int capacity, Sci* sci, CjPacked* packed)
{
    const int source = blockIdx.x;
    const int count = counts[source];
    if (count == 0)
    {
        return;
    }
    const int groups = (count + 3) / 4;
    if (threadIdx.x == 0)
    {
        sci[sciOffset[source]] = { source / 23, source % 23,
                                   groupOffset[source], groupOffset[source] + groups };
    }
    if (threadIdx.x < groups)
    {
        const int group = groupOffset[source] + threadIdx.x;
        CjPacked value{};
        uint32_t imask = 0;
        for (int slot = 0; slot < 4; ++slot)
        {
            const int local = threadIdx.x * 4 + slot;
            if (local < count)
            {
                const Candidate candidate = dense[static_cast<size_t>(source) * capacity + local];
                value.cj[slot] = candidate.jCluster;
                imask |= candidate.mask << (slot * 8);
            }
        }
        for (int warp = 0; warp < 2; ++warp)
        {
            value.warp[warp].imask = imask;
            value.warp[warp].exclusion = 1 + 2 * group + warp;
        }
        packed[group] = value;
    }
}

__global__ void applySelfExclusions(const int* counts, const int* groupOffset,
                                    const Candidate* dense, int capacity, Exclusion* exclusions)
{
    const int source = blockIdx.x;
    if (source % 23 != 22)
    {
        return;
    }
    const int local = threadIdx.x;
    if (local >= counts[source])
    {
        return;
    }
    const Candidate candidate = dense[static_cast<size_t>(source) * capacity + local];
    if (candidate.jCluster / 8 != source / 23)
    {
        return;
    }
    const int group = groupOffset[source] + local / 4;
    const uint32_t bit = 1U << ((local % 4) * 8 + candidate.jCluster % 8);
    for (int warp = 0; warp < 2; ++warp)
    {
        for (int j = 0; j < 4; ++j)
        {
            for (int i = warp * 4 + j; i < 8; ++i)
            {
                atomicAnd(&exclusions[1 + 2 * group + warp].pair[j * 8 + i], ~bit);
            }
        }
    }
}

__global__ void applyTopologyExclusions(const int* counts, const int* groupOffset,
                                        const Candidate* dense, int capacity,
                                        const int* atomIndices, const int* cell,
                                        const int* exclusionOffsets, const int* exclusionValues,
                                        Exclusion* exclusions, int* errors)
{
    const int source = blockIdx.x;
    const int count = counts[source];
    if (count == 0)
    {
        return;
    }
    const int iLocal = threadIdx.x;
    const int iIndex = source / 23 * 64 + iLocal;
    const int iAtom = atomIndices[iIndex];
    if (iAtom < 0)
    {
        return;
    }
    const int iCluster = iLocal / 8;
    const int pairI = iLocal % 8;
    for (int edge = exclusionOffsets[iAtom]; edge < exclusionOffsets[iAtom + 1]; ++edge)
    {
        const int jAtom = exclusionValues[edge];
        if (jAtom == iAtom)
        {
            continue;
        }
        const int jIndex = cell[jAtom];
        if (source % 23 == 22 && jIndex <= iIndex)
        {
            continue;
        }
        const int jCluster = jIndex / 8;
        int left = 0;
        int right = count;
        while (left < right)
        {
            const int middle = (left + right) / 2;
            const int value = dense[static_cast<size_t>(source) * capacity + middle].jCluster;
            if (value < jCluster)
            {
                left = middle + 1;
            }
            else
            {
                right = middle;
            }
        }
        if (left == count)
        {
            continue;
        }
        const Candidate candidate = dense[static_cast<size_t>(source) * capacity + left];
        if (candidate.jCluster != jCluster || (candidate.mask & (1U << iCluster)) == 0)
        {
            continue;
        }
        const int group = groupOffset[source] + left / 4;
        const int warp = jIndex % 8 / 4;
        const int pairIndex = (jIndex % 4) * 8 + pairI;
        const uint32_t bit = 1U << ((left % 4) * 8 + iCluster);
        if (group < 0)
        {
            atomicAdd(errors, 1);
        }
        else
        {
            atomicAnd(&exclusions[1 + 2 * group + warp].pair[pairIndex], ~bit);
        }
    }
}

__global__ void markSparseExclusions(const Exclusion* dense, int nWarps, int* flags)
{
    const int warpEntry = blockIdx.x * blockDim.x + threadIdx.x;
    if (warpEntry >= nWarps)
    {
        return;
    }
    int changed = 0;
    for (int pair = 0; pair < 32; ++pair)
    {
        changed |= dense[1 + warpEntry].pair[pair] != 0xFFFFFFFFU;
    }
    flags[warpEntry] = changed;
}

__global__ void compactSparseExclusions(const Exclusion* dense, const int* flags,
                                        const int* offsets, int nWarps,
                                        Exclusion* sparse, CjPacked* packed)
{
    const int warpEntry = blockIdx.x * blockDim.x + threadIdx.x;
    if (warpEntry >= nWarps)
    {
        return;
    }
    const int index = flags[warpEntry] ? 1 + offsets[warpEntry] : 0;
    packed[warpEntry / 2].warp[warpEntry % 2].exclusion = index;
    if (index)
    {
        sparse[index] = dense[1 + warpEntry];
    }
}

__global__ void countSourcePairs(const int* counts, const int* groupOffset,
                                 const CjPacked* packed, int nSources, int* pairCounts)
{
    const int source = blockIdx.x * blockDim.x + threadIdx.x;
    if (source >= nSources)
    {
        return;
    }
    int total = 0;
    const int end = groupOffset[source] + (counts[source] + 3) / 4;
    for (int group = groupOffset[source]; group < end; ++group)
    {
        total += __popc(packed[group].warp[0].imask);
    }
    pairCounts[source] = total;
}

__global__ void prefixValuesBlocks(const int* values, int count, int* local, int* blockTotals)
{
    const int begin = blockIdx.x * 256;
    int sum = 0;
    for (int lane = 0; lane < 256 && begin + lane < count; ++lane)
    {
        local[begin + lane] = sum;
        sum += values[begin + lane];
    }
    blockTotals[blockIdx.x] = sum;
}

__global__ void addValueOffsets(int count, int* local, const int* blockOffsets)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count)
    {
        local[index] += blockOffsets[index / 256];
    }
}

__global__ void countBalancedSci(const int* counts, const int* groupOffset,
                                 const int* pairPrefix, const int* pairCounts,
                                 const CjPacked* packed, int* segments,
                                 int targetPairs, float estimatedPairs)
{
    const int source = blockIdx.x;
    if (counts[source] == 0)
    {
        segments[source] = 0;
        return;
    }
    const int begin = groupOffset[source];
    const int end = begin + (counts[source] + 3) / 4;
    const int pairsCompleted = pairPrefix[source] + pairCounts[source];
    const int maxPairs = static_cast<int>(targetPairs * (estimatedPairs * 1.5f
                                               / (pairsCompleted + estimatedPairs)));
    int number = 1;
    if (end - begin > 1 && (end - begin) * 32 > maxPairs)
    {
        int running = 0;
        for (int group = begin; group < end; ++group)
        {
            const int current = __popc(packed[group].warp[0].imask);
            if (running > 0 && maxPairs - running < running + current - maxPairs)
            {
                ++number;
                running = 0;
            }
            running += current;
        }
    }
    segments[source] = number;
}

__global__ void writeBalancedSci(const int* counts, const int* groupOffset,
                                 const int* pairPrefix, const int* pairCounts,
                                 const int* sciOffset, const CjPacked* packed, Sci* sci,
                                 int targetPairs, float estimatedPairs)
{
    const int source = blockIdx.x;
    if (counts[source] == 0)
    {
        return;
    }
    const int begin = groupOffset[source];
    const int end = begin + (counts[source] + 3) / 4;
    const int pairsCompleted = pairPrefix[source] + pairCounts[source];
    const int maxPairs = static_cast<int>(targetPairs * (estimatedPairs * 1.5f
                                               / (pairsCompleted + estimatedPairs)));
    const int sciBegin = sciOffset[source];
    if (end - begin <= 1 || (end - begin) * 32 <= maxPairs)
    {
        sci[sciBegin] = { source / 23, source % 23, begin, end };
        return;
    }
    int running = 0;
    int previousGroupPairs = 0;
    int previousSegmentPairs = 0;
    int previousSegmentLastGroupPairs = 0;
    int segmentBegin = begin;
    int segment = 0;
    for (int group = begin; group < end; ++group)
    {
        const int current = __popc(packed[group].warp[0].imask);
        if (running > 0 && maxPairs - running < running + current - maxPairs)
        {
            sci[sciBegin + segment++] = { source / 23, source % 23, segmentBegin, group };
            segmentBegin = group;
            previousSegmentPairs = running;
            previousSegmentLastGroupPairs = previousGroupPairs;
            running = 0;
        }
        running += current;
        previousGroupPairs = current;
    }
    sci[sciBegin + segment] = { source / 23, source % 23, segmentBegin, end };
    if (segment > 0 && previousSegmentPairs - previousSegmentLastGroupPairs
            >= running + previousSegmentLastGroupPairs)
    {
        sci[sciBegin + segment - 1].end--;
        sci[sciBegin + segment].begin--;
    }
}

uint64_t pairKey(int source, int jCluster)
{
    return (static_cast<uint64_t>(source) << 32) | static_cast<uint32_t>(jCluster);
}

#ifndef SPIRAL_PAIRLIST_DEVICE_LIBRARY
int main(int argc, char** argv)
{
    if (argc != 5)
    {
        std::cerr << "usage: spiral_pairlist_device GRID_DIR PAIRLIST_DIR BOX_NM RLIST_NM\n";
        return 2;
    }
    try
    {
        const std::string gridDir = argv[1];
        const std::string listDir = argv[2];
        const float boxLength = std::stof(argv[3]);
        const float rlist = std::stof(argv[4]);
        const auto boxes = readFile<float>(gridDir + "/packed_bounding_boxes.bin");
        const auto positions = readFile<float>(gridDir + "/reordered_x.bin");
        const auto clusters = readFile<int>(gridDir + "/clusters_per_cell.bin");
        const auto columnStarts = readFile<int>(gridDir + "/cxy_ind.bin");
        const auto columnAtoms = readFile<int>(gridDir + "/cxy_na.bin");
        const auto atomIndices = readFile<int>(gridDir + "/grid_atom_indices.bin");
        const auto cell = readFile<int>(gridDir + "/grid_cells.bin");
        const auto exclusionOffsets = readFile<int>(gridDir + "/exclusion_offsets.bin");
        const auto exclusionValues = readFile<int>(gridDir + "/exclusion_values.bin");
        const auto referenceSci = readFile<Sci>(listDir + "/sci.bin");
        const auto referencePacked = readFile<CjPacked>(listDir + "/cj_packed.bin");
        const auto referenceExclusions = readFile<Exclusion>(listDir + "/exclusions.bin");
        const int nCells = columnStarts[columnAtoms.size() - 1];
        const int nSources = nCells * 23;
        constexpr int capacity = 256;
        if (nCells <= 0 || atomIndices.size() < static_cast<size_t>(nCells) * 64
            || boxes.size() < static_cast<size_t>(nCells) * 8 * 6
            || clusters.size() < static_cast<size_t>(nCells)
            || positions.size() != atomIndices.size() * 4
            || exclusionOffsets.size() != cell.size() + 1
            || exclusionOffsets.back() != static_cast<int>(exclusionValues.size()))
        {
            throw std::runtime_error("Frozen grid input sizes do not agree");
        }

        float *dBoxes = nullptr, *dPositions = nullptr;
        int *dClusters = nullptr, *dCounts = nullptr, *dOverflow = nullptr;
        int *dAtomIndices = nullptr, *dCell = nullptr, *dExclusionOffsets = nullptr;
        int *dExclusionValues = nullptr, *dErrors = nullptr;
        CellBounds* dBounds = nullptr;
        Candidate* dDense = nullptr;
        auto allocCopy = [](auto** dst, const auto& source, const char* name)
        {
            check(cudaMalloc(dst, source.size() * sizeof(source[0])), name);
            check(cudaMemcpy(*dst, source.data(), source.size() * sizeof(source[0]),
                             cudaMemcpyHostToDevice), name);
        };
        allocCopy(&dBoxes, boxes, "boxes");
        allocCopy(&dPositions, positions, "positions");
        allocCopy(&dClusters, clusters, "clusters");
        allocCopy(&dAtomIndices, atomIndices, "atom indices");
        allocCopy(&dCell, cell, "cells");
        allocCopy(&dExclusionOffsets, exclusionOffsets, "exclusion offsets");
        allocCopy(&dExclusionValues, exclusionValues, "exclusion values");
        check(cudaMalloc(&dBounds, nCells * sizeof(CellBounds)), "bounds");
        check(cudaMalloc(&dCounts, nSources * sizeof(int)), "counts");
        check(cudaMalloc(&dOverflow, sizeof(int)), "overflow");
        check(cudaMalloc(&dErrors, sizeof(int)), "errors");
        check(cudaMalloc(&dDense, static_cast<size_t>(nSources) * capacity * sizeof(Candidate)),
              "dense candidates");
        check(cudaMemset(dCounts, 0, nSources * sizeof(int)), "clear counts");
        check(cudaMemset(dOverflow, 0, sizeof(int)), "clear overflow");
        check(cudaMemset(dErrors, 0, sizeof(int)), "clear errors");
        const auto started = std::chrono::steady_clock::now();
        makeCellBounds<<<(nCells + 127) / 128, 128>>>(dBoxes, dClusters, nCells, dBounds);
        enumerate<<<nSources, 128>>>(dBoxes, dClusters, dBounds, nCells, cubicBox(boxLength),
                                     rlist * rlist, capacity, dCounts, dDense, dOverflow);
        const float xyCells = std::sqrt(static_cast<float>(columnAtoms.size() - 1));
        if (xyCells * xyCells != static_cast<float>(columnAtoms.size() - 1))
        {
            throw std::runtime_error("Frozen grid columns are not square");
        }
        const float subCellSize = boxLength / xyCells / 2.0f;
        const float rbb = fmaxf(0.0f, rlist - 0.5f * std::sqrt(2.0f * subCellSize * subCellSize));
        sortCandidates<<<nSources, 256>>>(dBoxes, dPositions, dCounts, dDense, capacity,
                                           cubicBox(boxLength), rlist * rlist, rbb * rbb);

        const int nBlocks = (nSources + 255) / 256;
        int *dGroupOffset = nullptr, *dSciOffset = nullptr;
        int *dGroupBlockTotal = nullptr, *dSciBlockTotal = nullptr;
        int *dGroupBlockOffset = nullptr, *dSciBlockOffset = nullptr, *dTotals = nullptr;
        check(cudaMalloc(&dGroupOffset, nSources * sizeof(int)), "group offsets");
        check(cudaMalloc(&dSciOffset, nSources * sizeof(int)), "sci offsets");
        check(cudaMalloc(&dGroupBlockTotal, nBlocks * sizeof(int)), "group block totals");
        check(cudaMalloc(&dSciBlockTotal, nBlocks * sizeof(int)), "sci block totals");
        check(cudaMalloc(&dGroupBlockOffset, nBlocks * sizeof(int)), "group block offsets");
        check(cudaMalloc(&dSciBlockOffset, nBlocks * sizeof(int)), "sci block offsets");
        check(cudaMalloc(&dTotals, 2 * sizeof(int)), "totals");
        prefixBlocks<<<nBlocks, 1>>>(dCounts, nSources, dGroupOffset, dSciOffset,
                                     dGroupBlockTotal, dSciBlockTotal);
        prefixBlockTotals<<<1, 1>>>(nBlocks, dGroupBlockTotal, dSciBlockTotal,
                                    dGroupBlockOffset, dSciBlockOffset, dTotals);
        addBlockOffsets<<<(nSources + 255) / 256, 256>>>(nSources, dGroupOffset,
                                                          dSciOffset, dGroupBlockOffset,
                                                          dSciBlockOffset);
        int totals[2]{};
        int overflow = 0;
        check(cudaMemcpy(totals, dTotals, sizeof(totals), cudaMemcpyDeviceToHost), "read totals");
        check(cudaMemcpy(&overflow, dOverflow, sizeof(int), cudaMemcpyDeviceToHost),
              "read overflow");
        if (overflow || totals[0] <= 0 || totals[1] <= 0)
        {
            throw std::runtime_error("Candidate overflow or empty final list");
        }
        Sci* dSci = nullptr;
        CjPacked* dPacked = nullptr;
        Exclusion* dExclusions = nullptr;
        check(cudaMalloc(&dSci, totals[1] * sizeof(Sci)), "final sci");
        check(cudaMalloc(&dPacked, totals[0] * sizeof(CjPacked)), "final packed J");
        check(cudaMalloc(&dExclusions, (1 + 2 * totals[0]) * sizeof(Exclusion)),
              "final exclusions");
        check(cudaMemset(dExclusions, 0xff, (1 + 2 * totals[0]) * sizeof(Exclusion)),
              "initialize exclusions");
        packList<<<nSources, 64>>>(dCounts, dGroupOffset, dSciOffset, dDense,
                                   capacity, dSci, dPacked);
        applySelfExclusions<<<nSources, 256>>>(dCounts, dGroupOffset, dDense,
                                               capacity, dExclusions);
        applyTopologyExclusions<<<nSources, 64>>>(dCounts, dGroupOffset, dDense,
                                                  capacity, dAtomIndices, dCell,
                                                  dExclusionOffsets, dExclusionValues,
                                                  dExclusions, dErrors);
        const int nWarps = 2 * totals[0];
        int *dSparseFlags = nullptr, *dSparseOffset = nullptr, *dSparseScratch = nullptr;
        int *dSparseBlockTotal = nullptr, *dSparseBlockOffset = nullptr, *dSparseTotals = nullptr;
        const int sparseBlocks = (nWarps + 255) / 256;
        check(cudaMalloc(&dSparseFlags, nWarps * sizeof(int)), "sparse flags");
        check(cudaMalloc(&dSparseOffset, nWarps * sizeof(int)), "sparse offsets");
        check(cudaMalloc(&dSparseScratch, nWarps * sizeof(int)), "sparse scan scratch");
        check(cudaMalloc(&dSparseBlockTotal, sparseBlocks * sizeof(int)), "sparse block totals");
        check(cudaMalloc(&dSparseBlockOffset, sparseBlocks * sizeof(int)), "sparse block offsets");
        check(cudaMalloc(&dSparseTotals, 2 * sizeof(int)), "sparse totals");
        markSparseExclusions<<<(nWarps + 255) / 256, 256>>>(dExclusions, nWarps, dSparseFlags);
        prefixBlocks<<<sparseBlocks, 1>>>(dSparseFlags, nWarps, dSparseOffset,
                                          dSparseScratch, dSparseBlockTotal, dSparseBlockTotal);
        prefixBlockTotals<<<1, 1>>>(sparseBlocks, dSparseBlockTotal, dSparseBlockTotal,
                                    dSparseBlockOffset, dSparseBlockOffset, dSparseTotals);
        addBlockOffsets<<<(nWarps + 255) / 256, 256>>>(nWarps, dSparseOffset,
                                                        dSparseScratch, dSparseBlockOffset,
                                                        dSparseBlockOffset);
        int sparseTotals[2]{};
        check(cudaMemcpy(sparseTotals, dSparseTotals, sizeof(sparseTotals), cudaMemcpyDeviceToHost),
              "read sparse count");
        Exclusion* dSparseExclusions = nullptr;
        check(cudaMalloc(&dSparseExclusions, (1 + sparseTotals[0]) * sizeof(Exclusion)),
              "sparse exclusions");
        check(cudaMemset(dSparseExclusions, 0xff, sizeof(Exclusion)), "sparse default mask");
        compactSparseExclusions<<<(nWarps + 255) / 256, 256>>>(
                dExclusions, dSparseFlags, dSparseOffset, nWarps, dSparseExclusions, dPacked);
        int *dPairCounts = nullptr, *dPairPrefix = nullptr, *dPairBlockTotal = nullptr;
        int *dPairBlockOffset = nullptr, *dPairTotals = nullptr;
        int *dSegmentCounts = nullptr, *dSegmentOffset = nullptr, *dSegmentBlockTotal = nullptr;
        int *dSegmentBlockOffset = nullptr, *dSegmentTotals = nullptr;
        check(cudaMalloc(&dPairCounts, nSources * sizeof(int)), "source pair counts");
        check(cudaMalloc(&dPairPrefix, nSources * sizeof(int)), "source pair prefix");
        check(cudaMalloc(&dPairBlockTotal, nBlocks * sizeof(int)), "pair block totals");
        check(cudaMalloc(&dPairBlockOffset, nBlocks * sizeof(int)), "pair block offsets");
        check(cudaMalloc(&dPairTotals, 2 * sizeof(int)), "pair totals");
        check(cudaMalloc(&dSegmentCounts, nSources * sizeof(int)), "segment counts");
        check(cudaMalloc(&dSegmentOffset, nSources * sizeof(int)), "segment offsets");
        check(cudaMalloc(&dSegmentBlockTotal, nBlocks * sizeof(int)), "segment block totals");
        check(cudaMalloc(&dSegmentBlockOffset, nBlocks * sizeof(int)), "segment block offsets");
        check(cudaMalloc(&dSegmentTotals, 2 * sizeof(int)), "segment totals");
        countSourcePairs<<<(nSources + 255) / 256, 256>>>(
                dCounts, dGroupOffset, dPacked, nSources, dPairCounts);
        prefixValuesBlocks<<<nBlocks, 1>>>(dPairCounts, nSources, dPairPrefix, dPairBlockTotal);
        prefixBlockTotals<<<1, 1>>>(nBlocks, dPairBlockTotal, dPairBlockTotal,
                                    dPairBlockOffset, dPairBlockOffset, dPairTotals);
        addValueOffsets<<<(nSources + 255) / 256, 256>>>(nSources, dPairPrefix, dPairBlockOffset);
        constexpr int targetPairs = 373;
        constexpr float estimatedPairs = 1314433.9f;
        countBalancedSci<<<nSources, 1>>>(dCounts, dGroupOffset, dPairPrefix, dPairCounts,
                                          dPacked, dSegmentCounts, targetPairs, estimatedPairs);
        prefixValuesBlocks<<<nBlocks, 1>>>(dSegmentCounts, nSources,
                                           dSegmentOffset, dSegmentBlockTotal);
        prefixBlockTotals<<<1, 1>>>(nBlocks, dSegmentBlockTotal, dSegmentBlockTotal,
                                    dSegmentBlockOffset, dSegmentBlockOffset, dSegmentTotals);
        addValueOffsets<<<(nSources + 255) / 256, 256>>>(nSources, dSegmentOffset,
                                                          dSegmentBlockOffset);
        int segmentTotals[2]{};
        check(cudaMemcpy(segmentTotals, dSegmentTotals, sizeof(segmentTotals), cudaMemcpyDeviceToHost),
              "read balanced SCI count");
        Sci* dBalancedSci = nullptr;
        check(cudaMalloc(&dBalancedSci, segmentTotals[0] * sizeof(Sci)), "balanced SCI");
        writeBalancedSci<<<nSources, 1>>>(dCounts, dGroupOffset, dPairPrefix, dPairCounts,
                                          dSegmentOffset, dPacked, dBalancedSci,
                                          targetPairs, estimatedPairs);
        check(cudaDeviceSynchronize(), "build complete list");
        const auto finished = std::chrono::steady_clock::now();
        int errors = -1;
        check(cudaMemcpy(&errors, dErrors, sizeof(int), cudaMemcpyDeviceToHost), "read errors");
        if (errors)
        {
            throw std::runtime_error("Device exclusion indexing errors");
        }
        std::vector<Sci> sci(segmentTotals[0]);
        std::vector<CjPacked> packed(totals[0]);
        std::vector<Exclusion> exclusions(1 + sparseTotals[0]);
        check(cudaMemcpy(sci.data(), dBalancedSci, sci.size() * sizeof(Sci), cudaMemcpyDeviceToHost),
              "read final sci");
        check(cudaMemcpy(packed.data(), dPacked, packed.size() * sizeof(CjPacked),
                         cudaMemcpyDeviceToHost), "read final packed J");
        check(cudaMemcpy(exclusions.data(), dSparseExclusions, exclusions.size() * sizeof(Exclusion),
                         cudaMemcpyDeviceToHost), "read final exclusions");

        struct Entry { uint32_t mask; int group, slot; };
        auto indexList = [](const std::vector<Sci>& list, const std::vector<CjPacked>& groups)
        {
            std::unordered_map<uint64_t, Entry> entries;
            for (const Sci& item : list)
            {
                const int source = item.cell * 23 + item.shift;
                for (int group = item.begin; group < item.end; ++group)
                {
                    for (int slot = 0; slot < 4; ++slot)
                    {
                        const uint32_t mask = (groups[group].warp[0].imask >> (slot * 8)) & 255U;
                        if (mask)
                        {
                            const uint64_t key = pairKey(source, groups[group].cj[slot]);
                            if (!entries.emplace(key, Entry{ mask, group, slot }).second)
                            {
                                throw std::runtime_error("Duplicate source/J cluster");
                            }
                        }
                    }
                }
            }
            return entries;
        };
        const auto expected = indexList(referenceSci, referencePacked);
        const auto actual = indexList(sci, packed);
        uint64_t packedGeometryMismatches = 0;
        if (referencePacked.size() == packed.size())
        {
            for (size_t group = 0; group < packed.size(); ++group)
            {
                for (int slot = 0; slot < 4; ++slot)
                {
                    packedGeometryMismatches += referencePacked[group].cj[slot] != packed[group].cj[slot];
                }
                for (int warp = 0; warp < 2; ++warp)
                {
                    packedGeometryMismatches += referencePacked[group].warp[warp].imask
                                                != packed[group].warp[warp].imask;
                }
            }
        }
        else
        {
            packedGeometryMismatches = UINT64_MAX;
        }
        std::unordered_map<int, std::pair<int, int>> referenceBounds;
        for (const Sci& entry : referenceSci)
        {
            const int source = entry.cell * 23 + entry.shift;
            auto [it, inserted] = referenceBounds.emplace(source, std::make_pair(entry.begin, entry.end));
            if (!inserted)
            {
                if (it->second.second != entry.begin)
                {
                    throw std::runtime_error("Noncontiguous reference SCI segments");
                }
                it->second.second = entry.end;
            }
        }
        uint64_t sourceBoundsMismatches = 0;
        std::unordered_map<int, std::pair<int, int>> deviceBounds;
        for (const Sci& entry : sci)
        {
            const int source = entry.cell * 23 + entry.shift;
            auto [it, inserted] = deviceBounds.emplace(source, std::make_pair(entry.begin, entry.end));
            if (!inserted)
            {
                if (it->second.second != entry.begin)
                {
                    throw std::runtime_error("Noncontiguous device SCI segments");
                }
                it->second.second = entry.end;
            }
        }
        for (const auto& [source, bounds] : referenceBounds)
        {
            auto found = deviceBounds.find(source);
            sourceBoundsMismatches += found == deviceBounds.end() || found->second != bounds;
        }
        sourceBoundsMismatches += deviceBounds.size() != referenceBounds.size();
        uint64_t balancedSciMismatches = sci.size() == referenceSci.size() ? 0 : 1;
        for (size_t index = 0; index < std::min(sci.size(), referenceSci.size()); ++index)
        {
            const Sci& a = sci[index];
            const Sci& b = referenceSci[index];
            balancedSciMismatches += a.cell != b.cell || a.shift != b.shift
                                     || a.begin != b.begin || a.end != b.end;
        }
        uint64_t missed = 0;
        uint64_t extra = 0;
        uint64_t exclusionMismatches = 0;
        for (const auto& [key, want] : expected)
        {
            auto found = actual.find(key);
            if (found == actual.end())
            {
                missed += __builtin_popcount(want.mask);
                continue;
            }
            const Entry got = found->second;
            missed += __builtin_popcount(want.mask & ~got.mask);
            for (int warp = 0; warp < 2; ++warp)
            {
                const int wantIndex = referencePacked[want.group].warp[warp].exclusion;
                const int gotIndex = packed[got.group].warp[warp].exclusion;
                for (int pair = 0; pair < 32; ++pair)
                {
                    for (int i = 0; i < 8; ++i)
                    {
                        if ((want.mask & (1U << i)) == 0)
                        {
                            continue;
                        }
                        const uint32_t wantBit = 1U << (want.slot * 8 + i);
                        const uint32_t gotBit = 1U << (got.slot * 8 + i);
                        exclusionMismatches += bool(referenceExclusions[wantIndex].pair[pair] & wantBit)
                                               != bool(exclusions[gotIndex].pair[pair] & gotBit);
                    }
                }
            }
        }
        for (const auto& [key, got] : actual)
        {
            auto found = expected.find(key);
            extra += __builtin_popcount(got.mask & ~(found == expected.end() ? 0U : found->second.mask));
        }
        const bool passed = missed == 0 && extra == 0 && exclusionMismatches == 0
                            && packedGeometryMismatches == 0 && sourceBoundsMismatches == 0;
        std::cout << "{\"status\":\"" << (passed ? "pass" : "fail")
                  << "\",\"grid_cells\":" << nCells
                  << ",\"rbb_nm\":" << rbb
                  << ",\"reference_sci\":" << referenceSci.size()
                  << ",\"device_sci\":" << sci.size()
                  << ",\"reference_packed\":" << referencePacked.size()
                  << ",\"device_packed\":" << packed.size()
                  << ",\"reference_exclusions\":" << referenceExclusions.size()
                  << ",\"device_exclusions\":" << exclusions.size()
                  << ",\"reference_candidates\":" << expected.size()
                  << ",\"device_candidates\":" << actual.size()
                  << ",\"missing_reference_mask_bits\":" << missed
                  << ",\"extra_mask_bits\":" << extra
                  << ",\"exclusion_bit_mismatches\":" << exclusionMismatches
                  << ",\"packed_geometry_mismatches\":" << packedGeometryMismatches
                  << ",\"source_bounds_mismatches\":" << sourceBoundsMismatches
                  << ",\"balanced_sci_count\":" << sci.size()
                  << ",\"balanced_sci_mismatches\":" << balancedSciMismatches
                  << ",\"builder_ms\":"
                  << std::chrono::duration<double, std::milli>(finished - started).count()
                  << "}\n";
        return passed ? 0 : 1;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
#endif
