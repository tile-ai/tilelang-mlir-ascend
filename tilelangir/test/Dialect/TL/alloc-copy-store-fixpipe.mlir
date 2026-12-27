// RUN: tilelangir-opt %s | FileCheck %s
// CHECK-LABEL: func.func @elemwise_store_fixpipe
// CHECK-SAME: #tl.core_type<aiv>
// CHECK: %[[UB_A:.*]] = tl.alloc : memref<64xf32, #tl.address_space<ub>>
// CHECK: %[[UB_B:.*]] = tl.alloc : memref<64xf32, #tl.address_space<ub>>
// CHECK: tl.copy %{{.*}} -> %[[UB_A]] : memref<64xf32, #tl.address_space<gm>>, memref<64xf32, #tl.address_space<ub>>
// CHECK: tl.store_fixpipe ins(%[[UB_A]]) outs(%[[UB_B]]) : memref<64xf32, #tl.address_space<ub>> -> memref<64xf32, #tl.address_space<ub>>
// CHECK: tl.copy %[[UB_B]] -> %{{.*}} : memref<64xf32, #tl.address_space<ub>>, memref<64xf32, #tl.address_space<gm>>
func.func @elemwise_store_fixpipe(%gm_a: memref<64xf32, #tl.address_space<gm>>, %gm_b: memref<64xf32, #tl.address_space<gm>>)
    attributes {tl.core_type = #tl.core_type<aiv>} {
  %ub_a = tl.alloc : memref<64xf32, #tl.address_space<ub>>
  %ub_b = tl.alloc : memref<64xf32, #tl.address_space<ub>>
  tl.copy %gm_a -> %ub_a : memref<64xf32, #tl.address_space<gm>>, memref<64xf32, #tl.address_space<ub>>
  tl.store_fixpipe ins(%ub_a) outs(%ub_b) {enable_nz2nd = false, channel_split = false, pre_relu_mode = 0 : i32} : memref<64xf32, #tl.address_space<ub>> -> memref<64xf32, #tl.address_space<ub>>
  tl.copy %ub_b -> %gm_b : memref<64xf32, #tl.address_space<ub>>, memref<64xf32, #tl.address_space<gm>>
  return
}
