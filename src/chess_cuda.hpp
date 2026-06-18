#pragma once

#if defined(__CUDACC__)
#define GPU_PERFT_HD __host__ __device__
#define GPU_PERFT_FORCEINLINE __forceinline__
#else
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif

#define GPU_PERFT_HD
#define GPU_PERFT_FORCEINLINE inline
#endif

#define GPU_PERFT_HD_INLINE GPU_PERFT_HD GPU_PERFT_FORCEINLINE
