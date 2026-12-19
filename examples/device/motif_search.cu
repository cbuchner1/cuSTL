// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Search a nested host-built genome for a DNA motif on the device. Each
// chromosome is a cu_stl::vector of genes, and each gene is a cu_stl::string.
#include <cu_managed/host.hpp>
#include <cu_managed/object.cuh>

#include <cu_stl/algorithm>
#include <cu_stl/string>
#include <cu_stl/vector>

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
struct Hit
{
  int chromosome;
  int gene;
  int offset;
};
__global__ void find_motif(
    const cu_stl::vector<cu_stl::vector<cu_stl::string>>* genome,
    const cu_stl::string* motif,
    cu_stl::vector<Hit>* hits)
{
  const int chromosome = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if(static_cast<std::size_t>(chromosome) >= genome->size())
    return;

  const auto& genes = (*genome)[static_cast<std::size_t>(chromosome)];
  for(std::size_t gene = 0; gene < genes.size(); ++gene)
  {
    const cu_stl::string& sequence = genes[gene];
    const auto offset = sequence.find(*motif);
    if(offset != cu_stl::string::npos)
    {
      (*hits)[static_cast<std::size_t>(chromosome)] =
          Hit{chromosome, static_cast<int>(gene), static_cast<int>(offset)};
      return;
    }
  }
}

int main()
{
  if(!cu_managed::host::available())
  {
    std::printf("cuSTL example requires a CUDA device with managed memory\n");
    return 0;
  }

  cu_managed::host::initHeap();
  bool ok = true;
  {
    using genome_type = cu_stl::vector<cu_stl::vector<cu_stl::string>>;
    auto genome = cu_managed::make_host_unique<genome_type>();
    auto motif = cu_managed::make_host_unique<cu_stl::string>("GATTACA");
    auto hits = cu_managed::make_host_unique<cu_stl::vector<Hit>>();

    genome->resize(3);
    (*genome)[0].push_back(cu_stl::string("ATCGATCCG"));
    (*genome)[0].push_back(cu_stl::string("TTGACCGT"));
    (*genome)[1].push_back(cu_stl::string("CCGATTACATT"));
    (*genome)[1].push_back(cu_stl::string("GGGTTTAAA"));
    (*genome)[2].push_back(cu_stl::string("ACGTACGT"));
    (*genome)[2].push_back(cu_stl::string("TTTTGGGG"));

    hits->resize(3);
    cu_stl::fill(hits->begin(), hits->end(), Hit{-1, -1, -1});

    find_motif<<<1, 3>>>(genome.get(), motif.get(), hits.get());
    if(cudaDeviceSynchronize() != cudaSuccess)
    {
      std::fprintf(stderr, "kernel failed: %s\n",
                   cudaGetErrorString(cudaGetLastError()));
      ok = false;
    }
    else
    {
      std::printf("motif %s:\n", motif->c_str());
      for(const Hit& hit : *hits)
      {
        if(hit.chromosome >= 0)
        {
          const auto& found =
              (*genome)[static_cast<std::size_t>(hit.chromosome)]
                       [static_cast<std::size_t>(hit.gene)];
          std::printf("  chromosome %d gene %d offset %d in %s\n",
                      hit.chromosome, hit.gene, hit.offset, found.c_str());
        }
      }
    }
  }
  cu_managed::host::destroyHeap();
  return ok ? 0 : 1;
}
