#pragma once

#if defined(__CUDACC__)
#define GPU_PERFT_HD_INLINE __host__ __device__ __forceinline__
#else
#define GPU_PERFT_HD_INLINE inline
#endif
