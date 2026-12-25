#ifndef TILELANGIR_DIALECT_TL_TLATTRS_TD
#define TILELANGIR_DIALECT_TL_TLATTRS_TD

include "tilelangir/Dialect/TL/TLDialect.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"

class TL_I32Enum<string name, string description, list<I32EnumAttrCase> cases>
    : I32EnumAttr<name, description, cases> {
  let genSpecializedAttr = 0;
  let cppNamespace = "::mlir::tl";
}

class TL_I32EnumAttr<string mnemonic, TL_I32Enum enumInfo>
    : EnumAttr<TL_Dialect, enumInfo, mnemonic> {
  let assemblyFormat = "`<` $value `>`";
}

def TL_AddressSpaceGM : I32EnumAttrCase<"GM", 0, "gm">;
def TL_AddressSpaceUB : I32EnumAttrCase<"UB", 1, "ub">;
def TL_AddressSpaceL1 : I32EnumAttrCase<"L1", 2, "l1">;
def TL_AddressSpaceL0 : I32EnumAttrCase<"L0", 3, "l0">;
def TL_AddressSpaceL0A : I32EnumAttrCase<"L0A", 4, "l0a">;
def TL_AddressSpaceL0B : I32EnumAttrCase<"L0B", 5, "l0b">;
def TL_AddressSpaceL0C : I32EnumAttrCase<"L0C", 6, "l0c">;

def TL_AddressSpace : TL_I32Enum<"AddressSpace", "TileLang buffer address space", [
  TL_AddressSpaceGM,
  TL_AddressSpaceUB,
  TL_AddressSpaceL1,
  TL_AddressSpaceL0,
  TL_AddressSpaceL0A,
  TL_AddressSpaceL0B,
  TL_AddressSpaceL0C
]>;

def TL_AddressSpaceAttr : TL_I32EnumAttr<"address_space", TL_AddressSpace>;

def TL_LayoutND : I32EnumAttrCase<"ND", 0, "nd">;
def TL_LayoutNZ : I32EnumAttrCase<"NZ", 1, "nz">;

def TL_Layout : TL_I32Enum<"Layout", "TileLang buffer layout", [
  TL_LayoutND,
  TL_LayoutNZ
]>;

def TL_LayoutAttr : TL_I32EnumAttr<"layout", TL_Layout>;

def TL_CoreTypeAIC : I32EnumAttrCase<"AIC", 0, "aic">;
def TL_CoreTypeAIV : I32EnumAttrCase<"AIV", 1, "aiv">;
def TL_CoreTypeMIX : I32EnumAttrCase<"MIX", 2, "mix">;

def TL_CoreType : TL_I32Enum<"CoreType", "TileLang launch core type", [
  TL_CoreTypeAIC,
  TL_CoreTypeAIV,
  TL_CoreTypeMIX
]>;

def TL_CoreTypeAttr : TL_I32EnumAttr<"core_type", TL_CoreType>;

def TL_INTER_BLOCK : I32EnumAttrCase<"INTER_BLOCK", 0, "inter_block">;
def TL_INTER_SUBBLOCK : I32EnumAttrCase<"INTER_SUBBLOCK", 1, "inter_subblock">;
def TL_INTRA_BLOCK : I32EnumAttrCase<"INTRA_BLOCK", 2, "intra_block">;

def TL_SyncInstrMode : TL_I32Enum<"SyncInstrMode", "TileLang block sync instruction mode", [
  TL_INTER_BLOCK,
  TL_INTER_SUBBLOCK,
  TL_INTRA_BLOCK
]>;

def TL_SyncInstrModeAttr : TL_I32EnumAttr<"sync_instr_mode", TL_SyncInstrMode>;

def TL_ReduceModeSum : I32EnumAttrCase<"Sum", 0, "sum">;
def TL_ReduceModeMax : I32EnumAttrCase<"Max", 1, "max">;
def TL_ReduceModeMin : I32EnumAttrCase<"Min", 2, "min">;

def TL_ReduceMode : TL_I32Enum<"ReduceMode", "TileLang reduce operation mode", [
  TL_ReduceModeSum,
  TL_ReduceModeMax,
  TL_ReduceModeMin
]>;

def TL_ReduceModeAttr : TL_I32EnumAttr<"reduce_mode", TL_ReduceMode>;
def TL_PipeS    : I32EnumAttrCase<"PIPE_S", 0, "pipe_s">;
def TL_PipeV    : I32EnumAttrCase<"PIPE_V", 1, "pipe_v">;
def TL_PipeM    : I32EnumAttrCase<"PIPE_M", 2, "pipe_m">;
def TL_PipeMTE1 : I32EnumAttrCase<"PIPE_MTE1", 3, "pipe_mte1">;
def TL_PipeMTE2 : I32EnumAttrCase<"PIPE_MTE2", 4, "pipe_mte2">;
def TL_PipeMTE3 : I32EnumAttrCase<"PIPE_MTE3", 5, "pipe_mte3">;

def TL_PipeALL  : I32EnumAttrCase<"PIPE_ALL", 6, "pipe_all">;
def TL_PipeMTE4 : I32EnumAttrCase<"PIPE_MTE4", 7, "pipe_mte4">;
def TL_PipeMTE5 : I32EnumAttrCase<"PIPE_MTE5", 8, "pipe_mte5">;
def TL_PipeV2   : I32EnumAttrCase<"PIPE_V2", 9, "pipe_v2">;
def TL_PipeFIX  : I32EnumAttrCase<"PIPE_FIX", 10, "pipe_fix">;

def TL_Pipe : TL_I32Enum<"Pipe", "TileLang sync pipe", [
  TL_PipeS,
  TL_PipeV,
  TL_PipeM,
  TL_PipeMTE1,
  TL_PipeMTE2,
  TL_PipeMTE3,
  TL_PipeALL,
  TL_PipeMTE4,
  TL_PipeMTE5,
  TL_PipeV2,
  TL_PipeFIX
]>;

def TL_PipeAttr : TL_I32EnumAttr<"pipe", TL_Pipe>;

#endif // TILELANGIR_DIALECT_TL_TLATTRS_TD
