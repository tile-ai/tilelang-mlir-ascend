// RUN: tilelangir-opt %s | FileCheck %s

// CHECK-LABEL: func.func @gemm
// CHECK-SAME: #tl.core_type<aic>
// CHECK: %[[UB_A:.*]] = tl.alloc : memref<32x16xf32, #tl.address_space<ub>>
// CHECK: %[[UB_B:.*]] = tl.alloc : memref<16x64xf32, #tl.address_space<ub>>
// CHECK: %[[UB_C:.*]] = tl.alloc : memref<32x64xf32, #tl.address_space<ub>>
// CHECK: tl.copy %{{.*}} -> %[[UB_A]] : memref<32x16xf32, #tl.address_space<gm>>, memref<32x16xf32, #tl.address_space<ub>>
// CHECK: tl.copy %{{.*}} -> %[[UB_B]] : memref<16x64xf32, #tl.address_space<gm>>, memref<16x64xf32, #tl.address_space<ub>>
// CHECK: tl.dot ins(%[[UB_A]], %[[UB_B]], %{{.*}}) outs(%[[UB_C]]) : memref<32x16xf32, #tl.address_space<ub>>, memref<16x64xf32, #tl.address_space<ub>>, memref<32x64xf32, #tl.address_space<ub>>
// CHECK: tl.copy %[[UB_C]] -> %{{.*}} : memref<32x64xf32, #tl.address_space<ub>>, memref<32x64xf32, #tl.address_space<gm>>

func.func @gemm(%gm_a: memref<32x16xf32, #tl.address_space<gm>>,
                %gm_b: memref<16x64xf32, #tl.address_space<gm>>,
                %gm_c: memref<32x64xf32, #tl.address_space<gm>>,
                %init: i1)
    attributes {tl.core_type = #tl.core_type<aic>} {
  %ub_a = tl.alloc : memref<32x16xf32, #tl.address_space<ub>>
  %ub_b = tl.alloc : memref<16x64xf32, #tl.address_space<ub>>
  %ub_c = tl.alloc : memref<32x64xf32, #tl.address_space<ub>>
  tl.copy %gm_a -> %ub_a : memref<32x16xf32, #tl.address_space<gm>>, memref<32x16xf32, #tl.address_space<ub>>
  tl.copy %gm_b -> %ub_b : memref<16x64xf32, #tl.address_space<gm>>, memref<16x64xf32, #tl.address_space<ub>>
  tl.dot ins(%ub_a, %ub_b, %init) outs(%ub_c) : memref<32x16xf32, #tl.address_space<ub>>, memref<16x64xf32, #tl.address_space<ub>>, memref<32x64xf32, #tl.address_space<ub>>
  tl.copy %ub_c -> %gm_c : memref<32x64xf32, #tl.address_space<ub>>, memref<32x64xf32, #tl.address_space<gm>>
  return
}
