// RUN: tilelangir-opt %s | FileCheck %s

func.func @im2col_roundtrip(%img: memref<1x5x5x64xf16, #tl.address_space<gm>>,
                             %col: memref<9x64xf16, #tl.address_space<gm>>,
                             %nhw_step: index, %c_step: index) {
  // CHECK: tl.c2d_im2col %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} {dilation = 1 : i64, kernel = 3 : i64, pad = 0 : i64, stride = 1 : i64} : memref<1x5x5x64xf16, #tl.address_space<gm>>, memref<9x64xf16, #tl.address_space<gm>>
  tl.c2d_im2col %img, %col, %nhw_step, %c_step {kernel = 3 : i64, stride = 1 : i64, dilation = 1 : i64, pad = 0 : i64} : memref<1x5x5x64xf16, #tl.address_space<gm>>, memref<9x64xf16, #tl.address_space<gm>>
  return
}
