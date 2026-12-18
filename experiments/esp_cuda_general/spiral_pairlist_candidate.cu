// Enumerate GPU cluster-list candidates for a general periodic box.
// Standalone correctness and timing experiment; no topology exclusions yet.
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

struct Sci
{
    int cell, shift, begin, end;
};

struct CjPacked
{
    int cj[4];
    struct
    {
        uint32_t imask;
        int exclusion;
    } warp[2];
};

struct CellBounds
{
    float lo[3], hi[3];
};

struct Candidate
{
    int jCluster;
    uint32_t mask;
};

struct PeriodicBox
{
    float matrix[9];
};

static_assert(sizeof(Sci) == 16 && sizeof(CjPacked) == 32 && sizeof(Candidate) == 8);

template<typename T>
std::vector<T> readFile(const std::string& path)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file)
    {
        throw std::runtime_error("Cannot open " + path);
    }
    const std::streamoff bytes = file.tellg();
    if (bytes < 0 || bytes % sizeof(T) != 0)
    {
        throw std::runtime_error("Invalid binary size: " + path);
    }
    std::vector<T> values(static_cast<size_t>(bytes) / sizeof(T));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(values.data()), bytes);
    if (!file)
    {
        throw std::runtime_error("Cannot read " + path);
    }
    return values;
}

void check(cudaError_t status, const char* operation)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

__device__ float lower(const float* boxes, int cluster, int axis)
{
    return boxes[(cluster / 4) * 24 + axis * 4 + cluster % 4];
}

__device__ float upper(const float* boxes, int cluster, int axis)
{
    return boxes[(cluster / 4) * 24 + (axis + 3) * 4 + cluster % 4];
}

__global__ void makeCellBounds(const float* boxes, const int* clusters, int nCells, CellBounds* bounds)
{
    const int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= nCells)
    {
        return;
    }
    CellBounds result;
    for (int axis = 0; axis < 3; ++axis)
    {
        result.lo[axis] = FLT_MAX;
        result.hi[axis] = -FLT_MAX;
        for (int sub = 0; sub < clusters[cell]; ++sub)
        {
            result.lo[axis] = fminf(result.lo[axis], lower(boxes, cell * 8 + sub, axis));
            result.hi[axis] = fmaxf(result.hi[axis], upper(boxes, cell * 8 + sub, axis));
        }
    }
    bounds[cell] = result;
}

__device__ float distance2(const CellBounds& i, const CellBounds& j, const float shift[3])
{
    float result = 0;
    for (int axis = 0; axis < 3; ++axis)
    {
        const float a = j.lo[axis] - i.hi[axis] - shift[axis];
        const float b = i.lo[axis] + shift[axis] - j.hi[axis];
        const float gap = fmaxf(0.0f, fmaxf(a, b));
        result += gap * gap;
    }
    return result;
}

__device__ void periodicShift(int shiftIndex, const PeriodicBox& box, float shift[3])
{
    const int lattice[3] = { shiftIndex % 5 - 2,
                             shiftIndex / 5 % 3 - 1,
                             shiftIndex / 15 - 1 };
    for (int axis = 0; axis < 3; ++axis)
    {
        shift[axis] = lattice[0] * box.matrix[axis]
                      + lattice[1] * box.matrix[3 + axis]
                      + lattice[2] * box.matrix[6 + axis];
    }
}

PeriodicBox cubicBox(float length)
{
    PeriodicBox box{};
    box.matrix[0] = length;
    box.matrix[4] = length;
    box.matrix[8] = length;
    return box;
}

__global__ void enumerate(const float* boxes,
                          const int* clusters,
                          const CellBounds* bounds,
                          int nCells,
                          PeriodicBox box,
                          float rlist2,
                          int capacity,
                          int* counts,
                          Candidate* candidates,
                          int* overflow)
{
    const int source = blockIdx.x;
    const int iCell = source / 23;
    const int shiftIndex = source % 23;
    float shift[3];
    periodicShift(shiftIndex, box, shift);
    const CellBounds iBox = bounds[iCell];
    for (int jCell = threadIdx.x; jCell < nCells; jCell += blockDim.x)
    {
        if (shiftIndex == 22 && jCell < iCell)
        {
            continue;
        }
        if (distance2(iBox, bounds[jCell], shift) >= rlist2)
        {
            continue;
        }
        for (int jSub = 0; jSub < clusters[jCell]; ++jSub)
        {
            const int jCluster = jCell * 8 + jSub;
            uint32_t mask = 0;
            const int iLimit = shiftIndex == 22 && jCell == iCell ? jSub + 1 : clusters[iCell];
            for (int iSub = 0; iSub < iLimit; ++iSub)
            {
                const int iCluster = iCell * 8 + iSub;
                float d2 = 0;
                for (int axis = 0; axis < 3; ++axis)
                {
                    const float a = lower(boxes, jCluster, axis)
                                    - upper(boxes, iCluster, axis) - shift[axis];
                    const float b = lower(boxes, iCluster, axis)
                                    + shift[axis] - upper(boxes, jCluster, axis);
                    const float gap = fmaxf(0.0f, fmaxf(a, b));
                    d2 += gap * gap;
                }
                if (d2 < rlist2)
                {
                    mask |= 1U << iSub;
                }
            }
            if (mask != 0)
            {
                const int slot = atomicAdd(&counts[source], 1);
                if (slot < capacity)
                {
                    candidates[static_cast<size_t>(source) * capacity + slot] = { jCluster, mask };
                }
                else
                {
                    atomicAdd(overflow, 1);
                }
            }
        }
    }
}

__global__ void compactCandidates(const int* counts,
                                  const int* offsets,
                                  const Candidate* dense,
                                  int capacity,
                                  Candidate* compact)
{
    const int source = blockIdx.x;
    const int slot = threadIdx.x;
    if (slot < counts[source])
    {
        compact[offsets[source] + slot] = dense[static_cast<size_t>(source) * capacity + slot];
    }
}

// C ABI for a guarded GROMACS experiment. Outputs are grouped by source = cell*23+shift.
extern "C" int spiral_pairlist_enumerate(const float* hostBoxes,
                                           const int* hostClusters,
                                           int nCells,
                                           float boxLength,
                                           float rlist,
                                           int* hostOffsets,
                                           Candidate* hostCandidates,
                                           int outputCapacity)
{
    try
    {
        constexpr int capacity = 256;
        if (nCells <= 0 || outputCapacity <= 0 || !(boxLength > 0 && rlist > 0))
        {
            throw std::runtime_error("Invalid GPU pair-list arguments");
        }
        static std::mutex mutex;
        std::lock_guard<std::mutex> guard(mutex);
        struct Workspace
        {
            int capacityCells = 0;
            float* boxes = nullptr;
            int* clusters = nullptr;
            CellBounds* bounds = nullptr;
            int* counts = nullptr;
            int* offsets = nullptr;
            Candidate* dense = nullptr;
            Candidate* compact = nullptr;
            int* overflow = nullptr;
        };
        static Workspace work;
        const int nSources = nCells * 23;
        if (nCells > work.capacityCells)
        {
            if (work.capacityCells != 0)
            {
                check(cudaFree(work.boxes), "free bridge boxes");
                check(cudaFree(work.clusters), "free bridge clusters");
                check(cudaFree(work.bounds), "free bridge bounds");
                check(cudaFree(work.counts), "free bridge counts");
                check(cudaFree(work.offsets), "free bridge offsets");
                check(cudaFree(work.dense), "free bridge dense");
                check(cudaFree(work.compact), "free bridge compact");
                check(cudaFree(work.overflow), "free bridge overflow");
                work = {};
            }
            check(cudaMalloc(&work.boxes, static_cast<size_t>(nCells) * 8 * 6 * sizeof(float)),
                  "malloc bridge boxes");
            check(cudaMalloc(&work.clusters, nCells * sizeof(int)), "malloc bridge clusters");
            check(cudaMalloc(&work.bounds, nCells * sizeof(CellBounds)), "malloc bridge bounds");
            check(cudaMalloc(&work.counts, (nSources + 1) * sizeof(int)), "malloc bridge counts");
            check(cudaMalloc(&work.offsets, (nSources + 1) * sizeof(int)), "malloc bridge offsets");
            check(cudaMalloc(&work.dense,
                             static_cast<size_t>(nSources) * capacity * sizeof(Candidate)),
                  "malloc bridge dense");
            check(cudaMalloc(&work.compact,
                             static_cast<size_t>(nSources) * capacity * sizeof(Candidate)),
                  "malloc bridge compact");
            check(cudaMalloc(&work.overflow, sizeof(int)), "malloc bridge overflow");
            work.capacityCells = nCells;
        }
        check(cudaMemcpy(work.boxes, hostBoxes,
                         static_cast<size_t>(nCells) * 8 * 6 * sizeof(float), cudaMemcpyHostToDevice),
              "copy bridge boxes");
        check(cudaMemcpy(work.clusters, hostClusters, nCells * sizeof(int), cudaMemcpyHostToDevice),
              "copy bridge clusters");
        makeCellBounds<<<(nCells + 127) / 128, 128>>>(work.boxes, work.clusters, nCells,
                                                     work.bounds);
        if (std::getenv("SPIRAL_MD_GPU_SEARCH_VERBOSE") != nullptr)
        {
            int populated = 0;
            int clusterTotal = 0;
            for (int cell = 0; cell < nCells; ++cell)
            {
                populated += hostClusters[cell] > 0;
                clusterTotal += hostClusters[cell];
            }
            CellBounds firstBounds{};
            check(cudaMemcpy(&firstBounds, work.bounds, sizeof(firstBounds), cudaMemcpyDeviceToHost),
                  "read first bridge bounds");
            std::cerr << "Spiral-MD bridge input: cells=" << nCells << " populated=" << populated
                      << " clusters=" << clusterTotal << " first_cluster=" << hostClusters[0]
                      << " first_box=" << hostBoxes[0] << " first_bound=" << firstBounds.lo[0]
                      << ',' << firstBounds.hi[0] << " box_length=" << boxLength
                      << " rlist=" << rlist << '\n';
        }
        check(cudaMemset(work.counts, 0, (nSources + 1) * sizeof(int)), "clear bridge counts");
        check(cudaMemset(work.overflow, 0, sizeof(int)), "clear bridge overflow");
        enumerate<<<nSources, 128>>>(work.boxes, work.clusters, work.bounds, nCells,
                                     cubicBox(boxLength), rlist * rlist, capacity,
                                     work.counts, work.dense, work.overflow);
        check(cudaGetLastError(), "launch bridge enumeration");
        int overflow = 0;
        check(cudaMemcpy(&overflow, work.overflow, sizeof(int), cudaMemcpyDeviceToHost),
              "read bridge overflow");
        if (overflow != 0)
        {
            throw std::runtime_error("GPU pair-list per-source capacity exceeded");
        }
        std::vector<int> hostCounts(nSources);
        check(cudaMemcpy(hostCounts.data(), work.counts, nSources * sizeof(int),
                         cudaMemcpyDeviceToHost), "read bridge counts");
        hostOffsets[0] = 0;
        for (int source = 0; source < nSources; ++source)
        {
            if (hostCounts[source] < 0 || hostCounts[source] > capacity
                || hostOffsets[source] > outputCapacity - hostCounts[source])
            {
                throw std::runtime_error("Invalid or excessive GPU candidate count");
            }
            hostOffsets[source + 1] = hostOffsets[source] + hostCounts[source];
        }
        const int total = hostOffsets[nSources];
        if (std::getenv("SPIRAL_MD_GPU_SEARCH_VERBOSE") != nullptr)
        {
            int sum = 0;
            int nonempty = 0;
            for (int count : hostCounts)
            {
                sum += count;
                nonempty += count > 0;
            }
            std::cerr << "Spiral-MD bridge raw counts: total=" << sum
                      << " nonempty_sources=" << nonempty
                      << " central_cell0=" << hostCounts[22] << '\n';
        }
        check(cudaMemcpy(work.offsets, hostOffsets, (nSources + 1) * sizeof(int),
                         cudaMemcpyHostToDevice), "copy bridge offsets");
        if (std::getenv("SPIRAL_MD_GPU_SEARCH_VERBOSE") != nullptr)
        {
            std::cerr << "Spiral-MD bridge output: candidates=" << total << '\n';
        }
        compactCandidates<<<nSources, capacity>>>(work.counts, work.offsets,
                                                   work.dense, capacity, work.compact);
        check(cudaGetLastError(), "launch bridge compaction");
        check(cudaMemcpy(hostCandidates, work.compact, total * sizeof(Candidate),
                         cudaMemcpyDeviceToHost), "copy bridge candidates");
        return total;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Spiral-MD GPU pair-list: " << error.what() << '\n';
        return -1;
    }
}

uint64_t key(int source, int jCluster)
{
    return (static_cast<uint64_t>(source) << 16) | static_cast<uint32_t>(jCluster);
}

#ifndef SPIRAL_PAIRLIST_LIBRARY
int main(int argc, char** argv)
{
    if (argc != 5)
    {
        std::cerr << "usage: spiral_pairlist_candidate GRID_DIR PAIRLIST_DIR BOX_LENGTH_NM RLIST_NM\n";
        return 2;
    }
    try
    {
        const std::string gridDir = argv[1];
        const std::string listDir = argv[2];
        const float boxLength = std::stof(argv[3]);
        const float rlist = std::stof(argv[4]);
        if (!(boxLength > 0 && rlist > 0))
        {
            throw std::runtime_error("Box length and rlist must be positive");
        }
        const auto boxes = readFile<float>(gridDir + "/packed_bounding_boxes.bin");
        const auto columnStarts = readFile<int>(gridDir + "/cxy_ind.bin");
        const auto columnAtoms = readFile<int>(gridDir + "/cxy_na.bin");
        const auto clusters = readFile<int>(gridDir + "/clusters_per_cell.bin");
        const auto sci = readFile<Sci>(listDir + "/sci.bin");
        const auto cj = readFile<CjPacked>(listDir + "/cj_packed.bin");
        if (columnAtoms.empty() || columnStarts.size() < columnAtoms.size())
        {
            throw std::runtime_error("Invalid grid columns");
        }
        const int nCells = columnStarts[columnAtoms.size() - 1];
        const int nSources = nCells * 23;
        constexpr int capacity = 256;
        if (nCells <= 0 || clusters.size() < static_cast<size_t>(nCells)
            || boxes.size() < static_cast<size_t>(nCells) * 8 * 6)
        {
            throw std::runtime_error("Inconsistent grid input sizes");
        }

        float* dBoxes = nullptr;
        int* dClusters = nullptr;
        CellBounds* dBounds = nullptr;
        int* dCounts = nullptr;
        Candidate* dCandidates = nullptr;
        int* dOverflow = nullptr;
        check(cudaMalloc(&dBoxes, boxes.size() * sizeof(float)), "malloc boxes");
        check(cudaMalloc(&dClusters, clusters.size() * sizeof(int)), "malloc clusters");
        check(cudaMalloc(&dBounds, nCells * sizeof(CellBounds)), "malloc bounds");
        check(cudaMalloc(&dCounts, nSources * sizeof(int)), "malloc counts");
        check(cudaMalloc(&dCandidates, static_cast<size_t>(nSources) * capacity * sizeof(Candidate)),
              "malloc candidates");
        check(cudaMalloc(&dOverflow, sizeof(int)), "malloc overflow");
        check(cudaMemcpy(dBoxes, boxes.data(), boxes.size() * sizeof(float), cudaMemcpyHostToDevice),
              "copy boxes");
        check(cudaMemcpy(dClusters, clusters.data(), clusters.size() * sizeof(int), cudaMemcpyHostToDevice),
              "copy clusters");
        makeCellBounds<<<(nCells + 127) / 128, 128>>>(dBoxes, dClusters, nCells, dBounds);
        check(cudaDeviceSynchronize(), "build cell bounds");

        auto reset = [&]() {
            check(cudaMemset(dCounts, 0, nSources * sizeof(int)), "reset counts");
            check(cudaMemset(dOverflow, 0, sizeof(int)), "reset overflow");
        };
        reset();
        enumerate<<<nSources, 128>>>(dBoxes, dClusters, dBounds, nCells, cubicBox(boxLength),
                                     rlist * rlist, capacity, dCounts, dCandidates, dOverflow);
        check(cudaDeviceSynchronize(), "enumerate candidates");
        int overflow = -1;
        check(cudaMemcpy(&overflow, dOverflow, sizeof(int), cudaMemcpyDeviceToHost), "read overflow");
        if (overflow != 0)
        {
            throw std::runtime_error("Candidate capacity overflow: " + std::to_string(overflow));
        }
        std::vector<int> counts(nSources);
        std::vector<Candidate> candidates(static_cast<size_t>(nSources) * capacity);
        check(cudaMemcpy(counts.data(), dCounts, counts.size() * sizeof(int), cudaMemcpyDeviceToHost),
              "read counts");
        check(cudaMemcpy(candidates.data(), dCandidates,
                         candidates.size() * sizeof(Candidate), cudaMemcpyDeviceToHost),
              "read candidates");

        std::unordered_map<uint64_t, uint32_t> reference;
        for (const Sci& entry : sci)
        {
            if (entry.cell < 0 || entry.cell >= nCells || entry.shift < 0 || entry.shift >= 23
                || entry.begin < 0 || entry.end < entry.begin
                || static_cast<size_t>(entry.end) > cj.size())
            {
                throw std::runtime_error("Invalid reference sci");
            }
            for (int group = entry.begin; group < entry.end; ++group)
            {
                for (int slot = 0; slot < 4; ++slot)
                {
                    const uint32_t mask = ((cj[group].warp[0].imask | cj[group].warp[1].imask)
                                           >> (slot * 8)) & 0xffU;
                    if (mask != 0)
                    {
                        reference[key(entry.cell * 23 + entry.shift, cj[group].cj[slot])] |= mask;
                    }
                }
            }
        }
        auto missing = reference;
        uint64_t generated = 0;
        uint64_t extra = 0;
        uint64_t extraCandidates = 0;
        uint64_t extraSinglePairCandidates = 0;
        uint64_t extraBitsInsideReferenceCandidates = 0;
        int maxPerSource = 0;
        for (int source = 0; source < nSources; ++source)
        {
            maxPerSource = std::max(maxPerSource, counts[source]);
            for (int i = 0; i < counts[source]; ++i)
            {
                const Candidate candidate = candidates[static_cast<size_t>(source) * capacity + i];
                const uint64_t candidateKey = key(source, candidate.jCluster);
                auto found = reference.find(candidateKey);
                const uint32_t extraMask = candidate.mask
                                           & ~(found == reference.end() ? 0U : found->second);
                extra += __builtin_popcount(extraMask);
                if (found == reference.end())
                {
                    ++extraCandidates;
                    extraSinglePairCandidates += __builtin_popcount(candidate.mask) == 1;
                }
                else
                {
                    extraBitsInsideReferenceCandidates += __builtin_popcount(extraMask);
                }
                auto remaining = missing.find(candidateKey);
                if (remaining != missing.end())
                {
                    remaining->second &= ~candidate.mask;
                }
                ++generated;
            }
        }
        uint64_t missed = 0;
        for (const auto& entry : missing)
        {
            missed += __builtin_popcount(entry.second);
        }

        std::vector<int> bridgeOffsets(nSources + 1);
        std::vector<Candidate> bridgeCandidates(500000);
        const auto bridgeStart = std::chrono::steady_clock::now();
        const int bridgeCount = spiral_pairlist_enumerate(boxes.data(), clusters.data(), nCells,
                                                          boxLength, rlist, bridgeOffsets.data(),
                                                          bridgeCandidates.data(),
                                                          static_cast<int>(bridgeCandidates.size()));
        const auto bridgeEnd = std::chrono::steady_clock::now();
        if (bridgeCount < 0)
        {
            throw std::runtime_error("Bridge enumeration failed");
        }
        auto bridgeMissing = reference;
        for (int source = 0; source < nSources; ++source)
        {
            for (int i = bridgeOffsets[source]; i < bridgeOffsets[source + 1]; ++i)
            {
                const Candidate candidate = bridgeCandidates[i];
                auto found = bridgeMissing.find(key(source, candidate.jCluster));
                if (found != bridgeMissing.end())
                {
                    found->second &= ~candidate.mask;
                }
            }
        }
        uint64_t bridgeMissed = 0;
        for (const auto& entry : bridgeMissing)
        {
            bridgeMissed += __builtin_popcount(entry.second);
        }

        cudaEvent_t start, stop;
        check(cudaEventCreate(&start), "create start event");
        check(cudaEventCreate(&stop), "create stop event");
        check(cudaEventRecord(start), "record start");
        for (int i = 0; i < 10; ++i)
        {
            reset();
            enumerate<<<nSources, 128>>>(dBoxes, dClusters, dBounds, nCells, cubicBox(boxLength),
                                         rlist * rlist, capacity, dCounts, dCandidates, dOverflow);
        }
        check(cudaEventRecord(stop), "record stop");
        check(cudaEventSynchronize(stop), "synchronize stop event");
        float totalMs = 0;
        check(cudaEventElapsedTime(&totalMs, start, stop), "elapsed time");
        std::cout << "{\"cells\":" << nCells << ",\"sources\":" << nSources
                  << ",\"reference_j_clusters\":" << reference.size()
                  << ",\"generated_j_clusters\":" << generated
                  << ",\"missing_reference_mask_bits\":" << missed
                  << ",\"extra_mask_bits\":" << extra
                  << ",\"extra_candidates\":" << extraCandidates
                  << ",\"extra_single_pair_candidates\":" << extraSinglePairCandidates
                  << ",\"extra_bits_inside_reference_candidates\":"
                  << extraBitsInsideReferenceCandidates
                  << ",\"max_candidates_per_source\":" << maxPerSource
                  << ",\"enumeration_ms_mean_10\":" << totalMs / 10
                  << ",\"bridge_candidates\":" << bridgeCount
                  << ",\"bridge_missing_mask_bits\":" << bridgeMissed
                  << ",\"bridge_wall_ms_first_call\":"
                  << std::chrono::duration<double, std::milli>(bridgeEnd - bridgeStart).count()
                  << "}\n";
        return missed == 0 && bridgeMissed == 0 && bridgeCount == generated ? 0 : 1;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 2;
    }
}
#endif
