// RUN: tilelangir-opt %s | FileCheck %s

// tl.alloc_fragment-equivalent: T.alloc_fragment (scope "local.fragment")
// lowers through ScopeToAddressSpace to the generic L0 address space,
// same as wmma.accumulator (matmul fragment/accumulator storage).

// CHECK-LABEL: func.func @alloc_fragment_test
// CHECK-SAME: #tl.core_type<aiv>
// CHECK: %[[FRAG:.*]] = tl.alloc : memref<64xf32, #tl.address_space<l0>>
// CHECK: tl.copy %{{.*}} -> %[[FRAG]] : memref<64xf32, #tl.address_space<gm>>, memref<64xf32, #tl.address_space<l0>>

func.func @alloc_fragment_test(%gm: memref<64xf32, #tl.address_space<gm>>)
    attributes {tl.core_type = #tl.core_type<aiv>} {
  %frag = tl.alloc : memref<64xf32, #tl.address_space<l0>>
  tl.copy %gm -> %frag : memref<64xf32, #tl.address_space<gm>>, memref<64xf32, #tl.address_space<l0>>
  return
}
