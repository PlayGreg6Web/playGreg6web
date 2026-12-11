//! Core RDNA2 (GFX10.3) ISA types, instruction detail payloads, and program summary structs.

use std::collections::BTreeMap;
use std::fmt;

use super::classify::{
    classify_atomic_detail, classify_ds_detail, classify_waitcnt_detail, classify_wave_detail,
};
use super::format::to_json;
use super::operands::decode_sendmsg;

/// AMD RDNA2 (GFX10.3) `FLAT`/`GLOBAL`/`SCRATCH` `saddr` encoding for "off / no SGPR base"
/// (`SGPR_NULL = 125 = 0x7D` on GFX10+, `0x7F` on legacy GFX9). When set on a `GLOBAL` instruction,
/// the instruction uses a 64-bit VGPR address pair `v[addr : addr+1]`.
pub const FLAT_SADDR_NULL_GFX10: u8 = 0x7D;
pub const FLAT_SADDR_OFF_GFX9: u8 = 0x7F;

#[inline]
pub const fn is_flat_saddr_off(saddr: u8) -> bool {
    matches!(saddr, FLAT_SADDR_NULL_GFX10 | FLAT_SADDR_OFF_GFX9)
}

/// AMD RDNA2 (GFX10.3) instruction encoding family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Rdna2Encoding {
    Sopp,
    Sopc,
    Sop1,
    Sopk,
    Sop2,
    Smem,
    Vop1,
    Vopc,
    Vop2,
    Vop3,
    Vop3P,
    Vintrp,
    Exp,
    Mubuf,
    Mtbuf,
    Mimg,
    Flat,
    Ds,
    Unknown,
}

impl Rdna2Encoding {
    pub(super) const COUNT: usize = 19;

    pub(super) const ALL: [Self; Self::COUNT] = [
        Self::Sopp,
        Self::Sopc,
        Self::Sop1,
        Self::Sopk,
        Self::Sop2,
        Self::Smem,
        Self::Vop1,
        Self::Vopc,
        Self::Vop2,
        Self::Vop3,
        Self::Vop3P,
        Self::Vintrp,
        Self::Exp,
        Self::Mubuf,
        Self::Mtbuf,
        Self::Mimg,
        Self::Flat,
        Self::Ds,
        Self::Unknown,
    ];

    #[inline]
    pub(super) const fn index(self) -> usize {
        self as usize
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sopp => "SOPP",
            Self::Sopc => "SOPC",
            Self::Sop1 => "SOP1",
            Self::Sopk => "SOPK",
            Self::Sop2 => "SOP2",
            Self::Smem => "SMEM",
            Self::Vop1 => "VOP1",
            Self::Vopc => "VOPC",
            Self::Vop2 => "VOP2",
            Self::Vop3 => "VOP3",
            Self::Vop3P => "VOP3P",
            Self::Vintrp => "VINTRP",
            Self::Exp => "EXP",
            Self::Mubuf => "MUBUF",
            Self::Mtbuf => "MTBUF",
            Self::Mimg => "MIMG",
            Self::Flat => "FLAT",
            Self::Ds => "DS",
            Self::Unknown => "UNKNOWN",
        }
    }
}

impl fmt::Display for Rdna2Encoding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Shader pipeline stage inferred heuristically from decoded RDNA2 instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Rdna2InferredStage {
    Vertex,
    Pixel,
    Compute,
    Mesh,
    Unknown,
}

impl Rdna2InferredStage {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Vertex => "vertex",
            Self::Pixel => "pixel",
            Self::Compute => "compute",
            Self::Mesh => "mesh",
            Self::Unknown => "unknown",
        }
    }
}

impl fmt::Display for Rdna2InferredStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Decoded `EXP` instruction target slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Rdna2ExportTarget {
    Mrt(u8),
    MrtZ,
    Null,
    Pos(u8),
    Prim,
    Param(u8),
    Unknown(u8),
}

impl Rdna2ExportTarget {
    /// Decode the 6-bit `EXP.target` field (`w0[9:4]`).
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0..=7 => Self::Mrt(raw),
            8 => Self::MrtZ,
            9 => Self::Null,
            12..=16 => Self::Pos(raw - 12),
            20 => Self::Prim,
            32..=63 => Self::Param(raw - 32),
            other => Self::Unknown(other),
        }
    }

    pub const fn is_pixel_output(self) -> bool {
        matches!(self, Self::Mrt(_) | Self::MrtZ)
    }

    pub const fn is_vertex_output(self) -> bool {
        matches!(self, Self::Pos(_) | Self::Param(_) | Self::Prim)
    }

    pub(super) fn write_name(self, out: &mut String) {
        use super::operands::push_u8;
        match self {
            Self::Mrt(idx) => {
                out.push_str("mrt");
                push_u8(out, idx);
            }
            Self::MrtZ => out.push_str("mrtz"),
            Self::Null => out.push_str("null"),
            Self::Pos(idx) => {
                out.push_str("pos");
                push_u8(out, idx);
            }
            Self::Prim => out.push_str("prim"),
            Self::Param(idx) => {
                out.push_str("param");
                push_u8(out, idx);
            }
            Self::Unknown(raw) => {
                out.push_str("target_");
                push_u8(out, raw);
            }
        }
    }

    pub fn name(self) -> String {
        let mut out = String::with_capacity(10);
        self.write_name(&mut out);
        out
    }
}

impl fmt::Display for Rdna2ExportTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Mrt(idx) => write!(f, "mrt{idx}"),
            Self::MrtZ => f.write_str("mrtz"),
            Self::Null => f.write_str("null"),
            Self::Pos(idx) => write!(f, "pos{idx}"),
            Self::Prim => f.write_str("prim"),
            Self::Param(idx) => write!(f, "param{idx}"),
            Self::Unknown(raw) => write!(f, "target_{raw}"),
        }
    }
}

/// Structured encoding-specific operand metadata for a decoded RDNA2 instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Rdna2Detail {
    Sopp {
        op: u8,
        simm16: u16,
        branch_target: Option<i64>,
    },
    Sopc {
        op: u8,
        ssrc0: u8,
        ssrc1: u8,
        literal: Option<u32>,
    },
    Sop1 {
        op: u8,
        sdst: u8,
        ssrc0: u8,
        literal: Option<u32>,
    },
    Sopk {
        op: u8,
        sdst: u8,
        simm16: u16,
        literal: Option<u32>,
        branch_target: Option<i64>,
    },
    Sop2 {
        op: u8,
        sdst: u8,
        ssrc0: u8,
        ssrc1: u8,
        literal: Option<u32>,
    },
    Smem {
        op: u8,
        sdata: u8,
        sbase: u8,
        soffset: u8,
        offset: i32,
        glc: bool,
        dlc: bool,
    },
    Vop1 {
        op: u8,
        vdst: u8,
        src0: u16,
        literal: Option<u32>,
    },
    Vopc {
        op: u8,
        vsrc1: u8,
        src0: u16,
        literal: Option<u32>,
    },
    Vop2 {
        op: u8,
        vdst: u8,
        vsrc1: u8,
        src0: u16,
        literal: Option<u32>,
    },
    Vop3 {
        op: u16,
        vdst: u8,
        sdst: Option<u8>,
        src0: u16,
        src1: u16,
        src2: u16,
        clamp: bool,
        omod: u8,
        abs: u8,
        neg: u8,
        op_sel: u8,
        literal: Option<u32>,
    },
    Vop3P {
        op: u8,
        vdst: u8,
        src0: u16,
        src1: u16,
        src2: u16,
        clamp: bool,
        op_sel: u8,
        op_sel_hi: u8,
        neg_lo: u8,
        neg_hi: u8,
        literal: Option<u32>,
    },
    Vintrp {
        op: u8,
        vdst: u8,
        attr: u8,
        attrchan: u8,
        vsrc: u8,
    },
    Exp {
        target: Rdna2ExportTarget,
        en: u8,
        compr: bool,
        done: bool,
        vm: bool,
        vsrc: [u8; 4],
    },
    Mubuf {
        op: u8,
        offset: u16,
        offen: bool,
        idxen: bool,
        glc: bool,
        dlc: bool,
        slc: bool,
        lds: bool,
        tfe: bool,
        vaddr: u8,
        vdata: u8,
        srsrc: u8,
        soffset: u8,
    },
    Mtbuf {
        op: u8,
        format: u8,
        offset: u16,
        offen: bool,
        idxen: bool,
        glc: bool,
        dlc: bool,
        slc: bool,
        tfe: bool,
        vaddr: u8,
        vdata: u8,
        srsrc: u8,
        soffset: u8,
    },
    Mimg {
        op: u8,
        dmask: u8,
        dim: u8,
        unrm: bool,
        glc: bool,
        dlc: bool,
        slc: bool,
        r128: bool,
        tfe: bool,
        lwe: bool,
        a16: bool,
        d16: bool,
        nsize: u8,
        vaddr: u8,
        nsa_vaddrs: [u8; 12],
        vdata: u8,
        srsrc: u8,
        ssamp: u8,
    },
    Flat {
        seg: u8,
        op: u8,
        offset: i16,
        glc: bool,
        slc: bool,
        dlc: bool,
        lds: bool,
        addr: u8,
        data: u8,
        saddr: u8,
        vdst: u8,
    },
    Ds {
        op: u8,
        gds: bool,
        offset0: u8,
        offset1: u8,
        addr: u8,
        data0: u8,
        data1: u8,
        vdst: u8,
    },
    Unknown {
        prefix: u8,
    },
}

/// One decoded RDNA2 instruction at byte `offset` with total length `size` bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rdna2Instruction {
    pub offset: usize,
    pub size: usize,
    pub encoding: Rdna2Encoding,
    pub mnemonic: String,
    pub operands: String,
    pub truncated: bool,
    pub detail: Rdna2Detail,
}

impl Rdna2Instruction {
    /// Append sanitized assembly text (`mnemonic operands`) directly into `out`.
    pub(super) fn write_text(&self, out: &mut String) {
        out.push_str(&self.mnemonic);
        if !self.operands.is_empty() {
            out.push(' ');
            out.push_str(&self.operands);
        }
        if self.truncated {
            out.push_str(" ; <truncated>");
        }
    }

    /// Format this instruction as sanitized assembly text (`mnemonic operands`).
    pub fn format_text(&self) -> String {
        let extra = if self.operands.is_empty() { 0 } else { 1 + self.operands.len() }
            + if self.truncated { 14 } else { 0 };
        let mut out = String::with_capacity(self.mnemonic.len() + extra);
        self.write_text(&mut out);
        out
    }

    /// Classify atomic memory operations across `MUBUF`, `MIMG`, `FLAT`/`GLOBAL`/`SCRATCH`, and `DS`.
    pub fn atomic_info(&self) -> Option<Rdna2AtomicInfo> {
        classify_atomic_detail(&self.detail)
    }

    /// `true` iff this instruction is a memory/image/LDS atomic operation.
    pub fn is_atomic(&self) -> bool {
        self.atomic_info().is_some()
    }

    /// `true` iff this instruction is a workgroup barrier (`s_barrier`).
    pub const fn is_barrier(&self) -> bool {
        matches!(self.detail, Rdna2Detail::Sopp { op: 0x0A, .. })
    }

    /// Decode wait-counter metadata for `s_waitcnt`, `s_waitcnt_depctr`, and `s_waitcnt_*`.
    pub const fn waitcnt_info(&self) -> Option<Rdna2WaitcntInfo> {
        classify_waitcnt_detail(&self.detail)
    }

    /// `true` iff this instruction is any `s_waitcnt*` synchronization instruction.
    pub const fn is_waitcnt(&self) -> bool {
        self.waitcnt_info().is_some()
    }

    /// Decode `s_sendmsg` / `s_sendmsghalt` message metadata (`msg_id`, `op`, `stream`, `GS_ALLOC_REQ`).
    pub const fn sendmsg_info(&self) -> Option<Rdna2SendMsgInfo> {
        match self.detail {
            Rdna2Detail::Sopp {
                op: 0x10, simm16, ..
            } => Some(decode_sendmsg(simm16, false)),
            Rdna2Detail::Sopp {
                op: 0x11, simm16, ..
            } => Some(decode_sendmsg(simm16, true)),
            _ => None,
        }
    }

    /// Classify `DS` (LDS / cross-lane swizzle & permute) instruction operand metadata.
    pub const fn ds_op_info(&self) -> Option<Rdna2DsOpInfo> {
        classify_ds_detail(&self.detail)
    }

    /// Classify wave/subgroup/bitmask instructions (`v_mbcnt_*`, `s_bcnt1_*`, `s_ff0/ff1/flbit*`,
    /// `v_readlane_b32`, `v_readfirstlane_b32`, `ds_swizzle/permute/bpermute`, `v_cmp*`).
    pub const fn wave_op_info(&self) -> Option<Rdna2WaveOpInfo> {
        classify_wave_detail(&self.detail)
    }
}

/// Atomic operation kind across RDNA2 `MUBUF`, `MIMG`, `FLAT`/`GLOBAL`, and `DS` encodings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Rdna2AtomicOp {
    Swap,
    CmpSwap,
    Add,
    Sub,
    CSub,
    SMin,
    UMin,
    SMax,
    UMax,
    And,
    Or,
    Xor,
    Inc,
    Dec,
    FCmpSwap,
    FMin,
    FMax,
}

impl Rdna2AtomicOp {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Swap => "swap",
            Self::CmpSwap => "cmpswap",
            Self::Add => "add",
            Self::Sub => "sub",
            Self::CSub => "csub",
            Self::SMin => "smin",
            Self::UMin => "umin",
            Self::SMax => "smax",
            Self::UMax => "umax",
            Self::And => "and",
            Self::Or => "or",
            Self::Xor => "xor",
            Self::Inc => "inc",
            Self::Dec => "dec",
            Self::FCmpSwap => "fcmpswap",
            Self::FMin => "fmin",
            Self::FMax => "fmax",
        }
    }
}

/// Memory domain targeted by an RDNA2 atomic instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Rdna2AtomicDomain {
    Buffer,
    Image,
    Flat,
    Global,
    Scratch,
    Lds,
}

impl Rdna2AtomicDomain {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Buffer => "buffer",
            Self::Image => "image",
            Self::Flat => "flat",
            Self::Global => "global",
            Self::Scratch => "scratch",
            Self::Lds => "lds",
        }
    }
}

/// Structured metadata for a decoded RDNA2 atomic instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rdna2AtomicInfo {
    pub domain: Rdna2AtomicDomain,
    pub op: Rdna2AtomicOp,
    pub is_64bit: bool,
    pub is_float: bool,
    pub returns_value: bool,
    pub data_vgpr_count: u8,
}

/// Decoded wait-counter fields for `s_waitcnt*` instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rdna2WaitcntInfo {
    pub vmcnt: Option<u8>,
    pub expcnt: Option<u8>,
    pub lgkmcnt: Option<u8>,
    pub vscnt: Option<u16>,
    pub is_depctr: bool,
}

/// Decoded GFX10.3 `s_sendmsg` / `s_sendmsghalt` operand fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rdna2SendMsgInfo {
    pub msg_id: u8,
    pub op: u8,
    pub stream: u8,
    pub is_halt: bool,
    pub is_gs_alloc_req: bool,
    pub is_gs_done: bool,
}

/// Decoded `ds_swizzle_b32` 16-bit offset mode (`QDMode` vs `Bitmode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Rdna2SwizzleMode {
    /// Bit 15 == 1 (`QDMode`): 4-lane quad permute (`lanes[i]` = source lane in quad for lane `i`).
    QuadPerm { lanes: [u8; 4] },
    /// Bit 15 == 0 (`Bitmode` / butterfly / FFT / broadcast): `((lane & and_mask) | or_mask) ^ xor_mask`.
    BitMode {
        and_mask: u8,
        or_mask: u8,
        xor_mask: u8,
    },
}

impl Rdna2SwizzleMode {
    /// Compute the source lane index (`0..=63`) read by `lane` under this swizzle pattern.
    pub const fn source_lane(self, lane: u32) -> u32 {
        let clamped = lane & 63;
        match self {
            Self::QuadPerm { lanes } => {
                let quad_lane = (clamped & 3) as usize;
                (clamped & 0x3C) | (lanes[quad_lane] as u32 & 3)
            }
            Self::BitMode {
                and_mask,
                or_mask,
                xor_mask,
            } => {
                let low = (((clamped & 31) & (and_mask as u32)) | (or_mask as u32)) ^ (xor_mask as u32);
                (clamped & 32) | (low & 31)
            }
        }
    }
}

/// Decode a `ds_swizzle_b32` 16-bit immediate offset (`(offset1 << 8) | offset0`).
pub const fn decode_ds_swizzle_offset(offset16: u16) -> Rdna2SwizzleMode {
    if (offset16 & 0x8000) != 0 {
        Rdna2SwizzleMode::QuadPerm {
            lanes: [
                (offset16 & 0x3) as u8,
                ((offset16 >> 2) & 0x3) as u8,
                ((offset16 >> 4) & 0x3) as u8,
                ((offset16 >> 6) & 0x3) as u8,
            ],
        }
    } else {
        Rdna2SwizzleMode::BitMode {
            and_mask: (offset16 & 0x1F) as u8,
            or_mask: ((offset16 >> 5) & 0x1F) as u8,
            xor_mask: ((offset16 >> 10) & 0x1F) as u8,
        }
    }
}

/// High-level category of a `DS` instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Rdna2DsOpKind {
    Read,
    Write,
    Swizzle,
    Permute,
    BPermute,
    Atomic,
    Other,
}

/// Structured operand metadata for a decoded `DS` instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rdna2DsOpInfo {
    pub kind: Rdna2DsOpKind,
    /// Number of 32-bit VGPRs transferred (e.g. `3` for `b96`, `4` for `b128`, `1` for `b32`).
    pub data_vgprs: u8,
    /// Combined 16-bit immediate offset (`(offset1 << 8) | offset0`) for single-offset DS ops.
    pub offset16: u16,
    /// `true` for cross-lane routing instructions (`ds_swizzle_b32`, `ds_permute_b32`, `ds_bpermute_b32`).
    pub is_wave_cross_lane: bool,
    pub is_gds: bool,
    pub swizzle_mode: Option<Rdna2SwizzleMode>,
}

/// Wave / subgroup / scalar-bitmask instruction classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Rdna2WaveOpKind {
    MbcntLo,
    MbcntHi,
    Bcnt0B32,
    Bcnt0B64,
    Bcnt1B32,
    Bcnt1B64,
    Ff0B32,
    Ff0B64,
    Ff1B32,
    Ff1B64,
    FlbitB32,
    FlbitB64,
    FlbitI32,
    FlbitI64,
    ReadFirstLane,
    ReadLane,
    WriteLane,
    PermLane16,
    PermLaneX16,
    DsSwizzle,
    DsPermute,
    DsBPermute,
    BallotCmp,
    QuadMask,
    Wqm,
}

/// Structured metadata for a wave/subgroup/bitmask instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rdna2WaveOpInfo {
    pub kind: Rdna2WaveOpKind,
    /// `true` if the instruction operates on a 64-bit wave mask (`*_b64` / `*_i64` / `v_mbcnt_hi`).
    pub is_wave64_mask: bool,
    /// `true` if the instruction reads or exchanges data across lanes.
    pub is_cross_lane: bool,
}

/// Extracted mesh-shader & 3D compute dispatch metadata from a decoded instruction stream.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Rdna2MeshMetadata {
    /// `true` when `s_sendmsg(GS_ALLOC_REQ)` or an `exp prim` export is present.
    pub is_mesh_shader: bool,
    pub gs_alloc_req_offsets: Vec<usize>,
    pub gs_done_offsets: Vec<usize>,
    pub prim_export_offsets: Vec<usize>,
    pub pos_export_slots: Vec<u8>,
    pub param_export_slots: Vec<u8>,
    pub done_export_offsets: Vec<usize>,
    pub atomic_count: usize,
    pub barrier_count: usize,
    pub waitcnt_count: usize,
    pub lds_op_count: usize,
    pub wave_op_count: usize,
}

/// Extracted `EXP` instruction summary entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rdna2ExportSummary {
    pub offset: usize,
    pub target: Rdna2ExportTarget,
    pub en: u8,
    pub compr: bool,
    pub done: bool,
    pub vm: bool,
    pub vsrc: [u8; 4],
}

/// Extracted `SMEM` scalar memory reference summary entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rdna2SmemRef {
    pub offset: usize,
    pub mnemonic: String,
    /// Actual base SGPR index (`sbase * 2`).
    pub sbase_sgpr: u8,
    pub sdata_sgpr: u8,
    pub byte_offset: i32,
    pub is_buffer: bool,
    pub glc: bool,
    pub dlc: bool,
}

/// Extracted `MIMG` / `MUBUF` / `MTBUF` descriptor resource reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rdna2ResourceRef {
    pub offset: usize,
    pub encoding: Rdna2Encoding,
    pub mnemonic: String,
    /// Actual resource descriptor base SGPR index (`srsrc * 4`).
    pub srsrc_sgpr: u8,
    /// Actual sampler descriptor base SGPR index (`ssamp * 4`), if sampled `MIMG`.
    pub ssamp_sgpr: Option<u8>,
    pub dmask: Option<u8>,
    pub vaddr: u8,
    pub vdata: u8,
}

/// Extracted control-flow branch reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rdna2BranchRef {
    pub offset: usize,
    pub mnemonic: String,
    pub target_offset: i64,
    pub conditional: bool,
}

/// Complete structural, control-flow, export, and resource summary for an RDNA2 program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rdna2ProgramSummary {
    pub fnv1a_hash: u64,
    pub byte_len: usize,
    /// Byte offset of the first decoded instruction (`0x24` when the 36-byte Xbox Series
    /// microcode preamble was detected and skipped, `0x18` when the 24-byte two-record
    /// preamble was detected and skipped, otherwise `0`). The hash always covers the full
    /// blob including the preamble.
    pub code_start_offset: usize,
    pub trailing_bytes: usize,
    pub instruction_count: usize,
    pub truncated_instructions: usize,
    pub unknown_instructions: usize,
    pub endpgm_count: usize,
    pub first_endpgm_offset: Option<usize>,
    pub inferred_stage: Rdna2InferredStage,
    pub encoding_counts: BTreeMap<Rdna2Encoding, usize>,
    pub exports: Vec<Rdna2ExportSummary>,
    pub smem_refs: Vec<Rdna2SmemRef>,
    pub smem_base_sgprs: Vec<u8>,
    pub resource_refs: Vec<Rdna2ResourceRef>,
    pub branches: Vec<Rdna2BranchRef>,
    pub max_sgpr: Option<u8>,
    pub max_vgpr: Option<u8>,
    pub has_vintrp: bool,
    pub has_barriers: bool,
    pub has_lds: bool,
}

impl Rdna2ProgramSummary {
    /// Render this summary as strictly sanitized deterministic JSON (no host paths, no raw bytes).
    pub fn to_json(&self) -> String {
        to_json(self)
    }
}
