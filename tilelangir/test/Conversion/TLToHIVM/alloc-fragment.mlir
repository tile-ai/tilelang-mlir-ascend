// RUN: tilelangir-opt %s --tilelangir-convert-tl-to-hivm | FileCheck %s

// local.fragment scope -> TL L0 -> HIVM L0C ("cc"), same lowering path
// used for matmul accumulator fragments (wmma.accumulator).

// CHECK: module attributes {{{.*}}hivm.module_core_type = #hivm.module_core_type<AIV>
// CHECK-LABEL: func.func @alloc_fragment_test
// CHECK-SAME: memref<64xf32, #hivm.address_space<gm>>
// CHECK-SAME: hivm.func_core_type = #hivm.func_core_type<AIV>
// CHECK-NOT: tl.
// CHECK: %[[FRAG:.*]] = memref.alloc() : memref<64xf32, #hivm.address_space<cc>>
// CHECK: memref.copy %{{.*}}, %[[FRAG]]

func.func @alloc_fragment_test(%gm: memref<64xf32, #tl.address_space<gm>>)
    attributes {tl.core_type = #tl.core_type<aiv>} {
  %frag = tl.alloc : memref<64xf32, #tl.address_space<l0>>
  tl.copy %gm -> %frag : memref<64xf32, #tl.address_space<gm>>, memref<64xf32, #tl.address_space<l0>>
  return
}
