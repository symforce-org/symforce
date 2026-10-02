#include <stdexcept>
#include <string>

#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_chain_b_link_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1) ChainBLinkResJacFirstKernel(
    double* const b, unsigned int b_num_alloc, double* weight, unsigned int weight_num_alloc,
    double* offset, unsigned int offset_num_alloc, double* out_res, unsigned int out_res_num_alloc,
    double* const out_rTr, double* out_b_tridig_U, unsigned int out_b_tridig_U_num_alloc,
    double* const out_b_njtr, unsigned int out_b_njtr_num_alloc, double* const out_b_precond_diag,
    unsigned int out_b_precond_diag_num_alloc, double* const out_b_precond_tril,
    unsigned int out_b_precond_tril_num_alloc, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so that it may exceed
  // the 48 KB static shared memory limit (see the launch below).
  extern __shared__ __align__(16) uint8_t inout_shared[];

  __shared__ double out_rTr_local[1];

  double r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0, r8 = 0, r9 = 0, r10 = 0,
         r11 = 0, r12 = 0, r13 = 0, r14 = 0, r15 = 0, r16 = 0, r17 = 0, r18 = 0, r19 = 0, r20 = 0,
         r21 = 0, r22 = 0, r23 = 0, r24 = 0, r25 = 0, r26 = 0, r27 = 0, r28 = 0;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(offset, 0 * offset_num_alloc, global_thread_idx, r0,
                                            r1);
    r2 = -1.00000000000000000e+00;
    ReadIdx2<1024, double, double, double2>(weight, 6 * weight_num_alloc, global_thread_idx, r3,
                                            r4);
  };
  ReadAndShuffle1<1024, double, double, double>((double*)inout_shared, b, 2 * b_num_alloc,
                                                global_thread_idx, threadIdx.x == 1023,
                                                global_thread_idx <= problem_size, r5, r6);
  if (global_thread_idx < problem_size) {
    r7 = fma(r5, r2, r6);
    r8 = fma(r3, r7, r0 * r2);
    ReadIdx2<1024, double, double, double2>(weight, 0 * weight_num_alloc, global_thread_idx, r9,
                                            r10);
  };
  ReadAndShuffle2<1024, double, double, double2>(
      (double*)inout_shared, b, 0 * b_num_alloc, global_thread_idx, threadIdx.x == 1023,
      global_thread_idx <= problem_size, r11, r12, r13, r14);
  if (global_thread_idx < problem_size) {
    r15 = fma(r11, r2, r13);
    ReadIdx2<1024, double, double, double2>(weight, 2 * weight_num_alloc, global_thread_idx, r16,
                                            r17);
    r18 = fma(r12, r2, r14);
    r8 = fma(r9, r15, r8);
    r8 = fma(r17, r18, r8);
    r19 = fma(r4, r7, r1 * r2);
    ReadIdx2<1024, double, double, double2>(weight, 4 * weight_num_alloc, global_thread_idx, r20,
                                            r21);
    r19 = fma(r10, r15, r19);
    r19 = fma(r20, r18, r19);
    WriteIdx2<1024, double, double, double2>(out_res, 0 * out_res_num_alloc, global_thread_idx, r8,
                                             r19);
    ReadIdx1<1024, double, double, double>(offset, 2 * offset_num_alloc, global_thread_idx, r22);
    ReadIdx1<1024, double, double, double>(weight, 8 * weight_num_alloc, global_thread_idx, r23);
    r7 = fma(r23, r7, r22 * r2);
    r7 = fma(r16, r15, r7);
    r7 = fma(r21, r18, r7);
    WriteIdx1<1024, double, double, double>(out_res, 2 * out_res_num_alloc, global_thread_idx, r7);
    r8 = fma(r8, r8, r7 * r7);
    r8 = fma(r19, r19, r8);
  };
  SumStore<double>(out_rTr_local, (double*)inout_shared, 0, global_thread_idx < problem_size, r8);
  if (global_thread_idx < problem_size) {
    r8 = -1.00000000000000000e+00;
    r19 = r10 * r8;
    r7 = r16 * r16;
    r18 = fma(r8, r7, r10 * r19);
    r15 = r9 * r9;
    r18 = fma(r8, r15, r18);
    r2 = r9 * r17;
    r24 = r16 * r21;
    r24 = fma(r8, r24, r8 * r2);
    r24 = fma(r20, r19, r24);
    WriteIdx2<1024, double, double, double2>(out_b_tridig_U, 0 * out_b_tridig_U_num_alloc,
                                             global_thread_idx, r18, r24);
    r18 = r9 * r3;
    r2 = r16 * r23;
    r2 = fma(r8, r2, r8 * r18);
    r2 = fma(r4, r19, r2);
    WriteIdx2<1024, double, double, double2>(out_b_tridig_U, 2 * out_b_tridig_U_num_alloc,
                                             global_thread_idx, r2, r24);
    r24 = r17 * r3;
    r18 = r21 * r23;
    r18 = fma(r8, r18, r8 * r24);
    r24 = r20 * r4;
    r18 = fma(r8, r24, r18);
    r24 = r20 * r20;
    r25 = r21 * r21;
    r26 = fma(r8, r25, r8 * r24);
    r27 = r17 * r17;
    r26 = fma(r8, r27, r26);
    WriteIdx2<1024, double, double, double2>(out_b_tridig_U, 4 * out_b_tridig_U_num_alloc,
                                             global_thread_idx, r26, r18);
    WriteIdx2<1024, double, double, double2>(out_b_tridig_U, 6 * out_b_tridig_U_num_alloc,
                                             global_thread_idx, r2, r18);
    r18 = r4 * r4;
    r2 = r23 * r23;
    r26 = fma(r8, r2, r8 * r18);
    r28 = r3 * r3;
    r26 = fma(r8, r28, r26);
    WriteIdx1<1024, double, double, double>(out_b_tridig_U, 8 * out_b_tridig_U_num_alloc,
                                            global_thread_idx, r26);
    r5 = fma(r5, r8, r6);
    r22 = fma(r23, r5, r22 * r8);
    r11 = fma(r11, r8, r13);
    r12 = fma(r12, r8, r14);
    r22 = fma(r16, r11, r22);
    r22 = fma(r21, r12, r22);
    r0 = fma(r3, r5, r0 * r8);
    r0 = fma(r9, r11, r0);
    r0 = fma(r17, r12, r0);
    r14 = fma(r9, r0, r16 * r22);
    r5 = fma(r4, r5, r1 * r8);
    r5 = fma(r10, r11, r5);
    r5 = fma(r20, r12, r5);
    r14 = fma(r10, r5, r14);
    r12 = fma(r17, r0, r21 * r22);
    r12 = fma(r20, r5, r12);
    r11 = r21 * r8;
    r1 = r17 * r8;
    r1 = fma(r0, r1, r22 * r11);
    r11 = r20 * r8;
    r1 = fma(r5, r11, r1);
    r11 = r16 * r8;
    r13 = r9 * r8;
    r13 = fma(r0, r13, r22 * r11);
    r13 = fma(r5, r19, r13);
  };
  ShuffleAndWrite2<true, 1024, double, double, double2>((double*)inout_shared, out_b_njtr,
                                                        0 * out_b_njtr_num_alloc, global_thread_idx,
                                                        problem_size, r14, r12, r13, r1);
  if (global_thread_idx < problem_size) {
    r1 = fma(r3, r0, r23 * r22);
    r1 = fma(r4, r5, r1);
    r13 = r23 * r8;
    r12 = r3 * r8;
    r12 = fma(r0, r12, r22 * r13);
    r13 = r4 * r8;
    r12 = fma(r5, r13, r12);
  };
  ShuffleAndWrite1<true, 1024, double, double, double>((double*)inout_shared, out_b_njtr,
                                                       2 * out_b_njtr_num_alloc, global_thread_idx,
                                                       problem_size, r1, r12);
  if (global_thread_idx < problem_size) {
    r7 = fma(r10, r10, r7);
    r7 = r7 + r15;
    r25 = r24 + r25;
    r25 = r25 + r27;
  };
  ShuffleAndWrite2<true, 1024, double, double, double2>(
      (double*)inout_shared, out_b_precond_diag, 0 * out_b_precond_diag_num_alloc,
      global_thread_idx, problem_size, r7, r25, r7, r25);
  if (global_thread_idx < problem_size) {
    r2 = r18 + r2;
    r2 = r2 + r28;
  };
  ShuffleAndWrite1<true, 1024, double, double, double>((double*)inout_shared, out_b_precond_diag,
                                                       2 * out_b_precond_diag_num_alloc,
                                                       global_thread_idx, problem_size, r2, r2);
  if (global_thread_idx < problem_size) {
    r2 = fma(r16, r21, r9 * r17);
    r2 = fma(r10, r20, r2);
    r28 = fma(r16, r23, r9 * r3);
    r28 = fma(r10, r4, r28);
  };
  ShuffleAndWrite2<true, 1024, double, double, double2>(
      (double*)inout_shared, out_b_precond_tril, 0 * out_b_precond_tril_num_alloc,
      global_thread_idx, problem_size, r2, r28, r2, r28);
  if (global_thread_idx < problem_size) {
    r28 = fma(r21, r23, r17 * r3);
    r28 = fma(r20, r4, r28);
  };
  ShuffleAndWrite1<true, 1024, double, double, double>((double*)inout_shared, out_b_precond_tril,
                                                       2 * out_b_precond_tril_num_alloc,
                                                       global_thread_idx, problem_size, r28, r28);
  SumFlushFinal<double>(out_rTr_local, out_rTr, 1);
}

void ChainBLinkResJacFirst(
    double* const b, unsigned int b_num_alloc, double* weight, unsigned int weight_num_alloc,
    double* offset, unsigned int offset_num_alloc, double* out_res, unsigned int out_res_num_alloc,
    double* const out_rTr, double* out_b_tridig_U, unsigned int out_b_tridig_U_num_alloc,
    double* const out_b_njtr, unsigned int out_b_njtr_num_alloc, double* const out_b_precond_diag,
    unsigned int out_b_precond_diag_num_alloc, double* const out_b_precond_tril,
    unsigned int out_b_precond_tril_num_alloc, size_t problem_size) {
  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error = cudaFuncSetAttribute(
      ChainBLinkResJacFirstKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 16400);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(std::string("ChainBLinkResJacFirstKernel: ") +
                             cudaGetErrorString(attribute_error));
  }
  ChainBLinkResJacFirstKernel<<<n_blocks, 1024, 16400>>>(
      b, b_num_alloc, weight, weight_num_alloc, offset, offset_num_alloc, out_res,
      out_res_num_alloc, out_rTr, out_b_tridig_U, out_b_tridig_U_num_alloc, out_b_njtr,
      out_b_njtr_num_alloc, out_b_precond_diag, out_b_precond_diag_num_alloc, out_b_precond_tril,
      out_b_precond_tril_num_alloc, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits) otherwise leaves its
  // outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(std::string("ChainBLinkResJacFirstKernel launch failed: ") +
                             cudaGetErrorString(launch_error));
  }
}

}  // namespace caspar
