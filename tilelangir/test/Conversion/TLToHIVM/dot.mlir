// RUN: tilelangir-opt %s --tilelangir-convert-tl-to-hivm | FileCheck %s

// Expert-mode gemm/dot subset: TLIR -> HIVM (no HACC / FFTS / workspace).

// CHECK: module attributes {{{.*}}hivm.module_core_type = #hivm.module_core_type<AIC>
// CHECK-LABEL: func.func @gemm
// CHECK-SAME: memref<32x16xf32, #hivm.address_space<gm>>
// CHECK-SAME: hivm.func_core_type = #hivm.func_core_type<AIC>
// CHECK-NOT: tl.
// CHECK: %[[UB_A:.*]] = memref.alloc() : memref<32x16xf32, #hivm.address_space<ub>>
// CHECK: %[[UB_B:.*]] = memref.alloc() : memref<16x64xf32, #hivm.address_space<ub>>
// CHECK: %[[UB_C:.*]] = memref.alloc() : memref<32x64xf32, #hivm.address_space<ub>>
// CHECK: memref.copy %{{.*}}, %[[UB_A]]
// CHECK: memref.copy %{{.*}}, %[[UB_B]]
// CHECK: hivm.hir.mmadL1 ins(%[[UB_A]], %[[UB_B]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} :{{.*}}) outs(%[[UB_C]] :
// CHECK: memref.copy %[[UB_C]], %{{.*}}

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
