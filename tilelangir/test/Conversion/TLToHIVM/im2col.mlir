// RUN: tilelangir-opt --tilelangir-convert-tl-to-hivm %s | FileCheck %s

module {
  func.func @main(%img: memref<1x5x5x64xf16, #tl.address_space<gm>>,
                  %col: memref<9x64xf16, #tl.address_space<gm>>) attributes {tl.core_type = #tl.core_type<aiv>} {
    %c0 = arith.constant 0 : index
    tl.c2d_im2col %img, %col, %c0, %c0 {kernel = 3 : i64, stride = 1 : i64, dilation = 1 : i64, pad = 0 : i64} : memref<1x5x5x64xf16, #tl.address_space<gm>>, memref<9x64xf16, #tl.address_space<gm>>
    return
  }
}

// CHECK-LABEL: func.func @main
// CHECK: scf.if
// CHECK: memref.copy
// CHECK: scf.for
// CHECK: scf.if
// CHECK: memref.copy
// CHECK: scf.for
// CHECK: scf.if
// CHECK: memref.copy
// CHECK: scf.for
// CHECK: scf.if
// CHECK: memref.copy
// CHECK: scf.for
// CHECK: scf.if
// CHECK: memref.copy
// CHECK: scf.for
// CHECK: scf.if
// CHECK: memref.copy
// CHECK: scf.for
// CHECK: scf.if
// CHECK: memref.copy
// CHECK: scf.for
// CHECK: scf.if
// CHECK: memref.copy
// CHECK: scf.for
// CHECK: scf.if
// CHECK: memref.copy
// CHECK: scf.for
