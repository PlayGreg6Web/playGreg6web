//! Indirect-call inline cache ([`LiftOptions::indirect_call_cache`]): the emitted IR, and a native
//! run whose driver stands in for the runtime's cache table, dispatch ring and miss/tick helpers.

use std::fs;
use std::process::Command;

use iced_x86::code_asm::*;

use super::Program;
use super::exec_native::{TempDir, link};
use crate::lift::compile::{compile_to_object, find_llvm_tool};
use crate::lift::target::LiftTarget;
use crate::lift::{
    FlagSummaries, GuestBase, HELPER_IC_TICK, HELPER_INDIRECT_CALL, HELPER_INDIRECT_CALL_IC,
    IC_DISPATCH, IC_TABLE_SYMBOL, LiftOptions, STATE_DISPATCH_RING_OFFSET, STATE_GPR_OFFSET,
    STATE_RIP_OFFSET, STATE_SIZE, emit_module, ic_site_symbol, lift_function_with_options,
};

const F: u64 = 0x1_4000_1000;
const G: u64 = 0x1_4000_1100;
const H: u64 = 0x1_4000_1200;
const CALLS: u64 = 300;

/// `f`: calls `g(i, 1)` through `r8` for i in 0..300 summing the results in `rsi`, then tail-jumps
/// through `r9` to `h(sum)`; `g(a, b) = a + 2b`, `h(a) = a + 1`.
fn program() -> Program {
    Program::new()
        .asm(F, |a| {
            let mut top = a.create_label();
            a.push(rbx)?;
            a.sub(rsp, 0x20)?;
            a.xor(ebx, ebx)?;
            a.xor(esi, esi)?;
            a.set_label(&mut top)?;
            a.mov(rcx, rbx)?;
            a.mov(edx, 1)?;
            a.call(r8)?;
            a.add(rsi, rax)?;
            a.inc(rbx)?;
            a.cmp(rbx, CALLS as i32)?;
            a.jne(top)?;
            a.add(rsp, 0x20)?;
            a.pop(rbx)?;
            a.mov(rcx, rsi)?;
            a.jmp(r9)
        })
        .asm(G, |a| {
            a.lea(rax, qword_ptr(rcx + rdx * 2))?;
            a.ret()
        })
        .asm(H, |a| {
            a.lea(rax, qword_ptr(rcx + 1))?;
            a.ret()
        })
}

fn lift_ir(options: LiftOptions) -> String {
    let functions = program().discover();
    let summaries = FlagSummaries::compute(functions.values());
    let lifted: Vec<_> = functions
        .values()
        .map(|f| {
            lift_function_with_options(f, GuestBase::default(), &summaries, options).expect("lift")
        })
        .collect();
    assert!(lifted.iter().all(|f| f.unsupported.is_empty()));
    emit_module(&lifted).expect("emit")
}

#[test]
fn indirect_call_cache_ir() {
    let plain = lift_ir(LiftOptions::default());
    assert!(plain.contains(&format!(
        "call void @{HELPER_INDIRECT_CALL}(ptr %state, i64 "
    )));
    assert!(!plain.contains("__pg6_ic"));
    assert!(!plain.contains(IC_TABLE_SYMBOL));

    let ir = lift_ir(LiftOptions {
        indirect_call_cache: true,
    });
    let f = crate::lift::function_symbol(F);
    let (site0, site1) = (ic_site_symbol(&f, 0), ic_site_symbol(&f, 1));
    assert!(ir.contains(&format!("@{site0} = internal global i64 0, align 8")));
    assert!(ir.contains(&format!("@{site1} = internal global i64 0, align 8")));
    assert!(!ir.contains(&ic_site_symbol(&f, 2)));
    // The `call` passes the return address it pushed; the `jmp` the value loaded at [rsp].
    let call = ir
        .lines()
        .find(|l| l.starts_with(&format!("  call void @{IC_DISPATCH}(ptr %state, i64 ")))
        .expect("the call site");
    let pushed = call
        .strip_suffix(')')
        .and_then(|l| l.rsplit_once(&format!(", ptr @{site0}, i64 ")))
        .and_then(|(_, ret)| ret.parse::<u64>().ok())
        .expect("call passes its site word and a constant return address");
    assert!(pushed > F && pushed < G, "{call}");
    assert!(
        ir.contains(&format!("  tail call void @{IC_DISPATCH}(ptr %state, i64 ")),
        "{ir}"
    );
    assert!(!ir.contains(&format!("call void @{HELPER_INDIRECT_CALL}(")));
    assert!(ir.contains(&format!(
        "@{IC_TABLE_SYMBOL} = external global ptr, align 8"
    )));
    assert!(ir.contains(&format!(
        "declare void @{HELPER_INDIRECT_CALL_IC}(ptr noundef, i64 noundef, ptr noundef)"
    )));
    assert!(ir.contains(&format!(
        "declare void @{HELPER_IC_TICK}(ptr noundef, i64 noundef)"
    )));
    assert_eq!(
        ir.matches(&format!("define internal void @{IC_DISPATCH}("))
            .count(),
        1
    );
    // The hit path checks the table, the site word's epoch and the entry before calling it, and
    // never needs shared memory by itself.
    assert!(ir.contains(&format!(
        "load atomic ptr, ptr @{IC_TABLE_SYMBOL} acquire, align 8"
    )));
    assert!(ir.contains("load atomic i64, ptr %site acquire, align 8"));
    assert!(ir.contains(&format!(
        "getelementptr inbounds i8, ptr %state, i64 {STATE_DISPATCH_RING_OFFSET}"
    )));
    assert!(!ir.contains("+atomics"));
}

/// The driver: a two-entry cache table (epoch 7, recording on), a dispatch ring the state points
/// at, a miss helper that dispatches and fills the site word like the runtime, and a tick helper
/// that empties `untold`. `main` runs `f` twice; the exit code flags every mismatch.
fn driver_ll(triple: &str) -> String {
    let o_rsp = STATE_GPR_OFFSET + 8 * 4;
    let o_rax = STATE_GPR_OFFSET;
    let o_r8 = STATE_GPR_OFFSET + 8 * 8;
    let o_r9 = STATE_GPR_OFFSET + 8 * 9;
    let o_rip = STATE_RIP_OFFSET;
    let o_ring = STATE_DISPATCH_RING_OFFSET;
    let sum: u64 = (0..CALLS).map(|i| i + 2).sum();
    let want_rax = sum + 1;
    // Run 1: the first call and the jmp miss, 299 calls hit. Run 2: all 301 dispatches hit.
    let hits = 2 * (CALLS + 1) - 2;
    let untold = hits % 256;
    // The last ring entries: run 2's jmp to h (return address 0xC0DE at [rsp], rcx = sum), and
    // before it the last call of g (rcx = 299, rdx = 1).
    let last = (hits - 1) % 64;
    let prev = (hits - 2) % 64;
    let entry = |i: u64, field: u64| 16 + 32 * i + 8 * field;
    let (last_target, last_ret, last_rcx) = (entry(last, 0), entry(last, 1), entry(last, 2));
    let (prev_target, prev_ret, prev_rcx, prev_rdx) = (
        entry(prev, 0),
        entry(prev, 1),
        entry(prev, 2),
        entry(prev, 3),
    );
    let word_g = (7u64 << 32) | 1;
    let word_h = (7u64 << 32) | 2;
    format!(
        r#"target triple = "{triple}"

@__playgta6_guest_base = global i64 0
@state = global [{STATE_SIZE} x i8] zeroinitializer, align 16
@stack = global [4096 x i64] zeroinitializer, align 16
@ring = global [{ring_bytes} x i8] zeroinitializer, align 16
@misses = global i64 0
@ticks = global i64 0
@table = global {{ i32, i32, i64, [3 x {{ i64, ptr, i32, i32 }}] }} {{ i32 7, i32 1, i64 2, [3 x {{ i64, ptr, i32, i32 }}] [
  {{ i64, ptr, i32, i32 }} zeroinitializer,
  {{ i64, ptr, i32, i32 }} {{ i64 {G}, ptr @sub_{G:X}, i32 0, i32 1 }},
  {{ i64, ptr, i32, i32 }} {{ i64 {H}, ptr @sub_{H:X}, i32 0, i32 1 }} ] }}, align 8
@{IC_TABLE_SYMBOL} = global ptr @table, align 8

declare void @sub_{F:X}(ptr)
declare void @sub_{G:X}(ptr)
declare void @sub_{H:X}(ptr)
declare void @llvm.trap() noreturn

define void @{HELPER_INDIRECT_CALL_IC}(ptr %s, i64 %t, ptr %site) {{
entry:
  %m = load i64, ptr @misses
  %m1 = add i64 %m, 1
  store i64 %m1, ptr @misses
  %is_g = icmp eq i64 %t, {G}
  br i1 %is_g, label %call_g, label %not_g
call_g:
  store atomic i64 {word_g}, ptr %site release, align 8
  call void @sub_{G:X}(ptr %s)
  ret void
not_g:
  %is_h = icmp eq i64 %t, {H}
  br i1 %is_h, label %call_h, label %bad
call_h:
  store atomic i64 {word_h}, ptr %site release, align 8
  call void @sub_{H:X}(ptr %s)
  ret void
bad:
  call void @llvm.trap()
  unreachable
}}

define void @{HELPER_IC_TICK}(ptr %s, i64 %t) {{
  %n = load i64, ptr @ticks
  %n1 = add i64 %n, 1
  store i64 %n1, ptr @ticks
  store i32 0, ptr getelementptr (i8, ptr @ring, i64 8)
  ret void
}}

define void @__playgta6_trap(ptr %s, i64 %va) {{
  call void @llvm.trap()
  unreachable
}}

define void @__playgta6_unimplemented(ptr %s, i64 %va) {{
  call void @llvm.trap()
  unreachable
}}

define void @__playgta6_divide_error(ptr %s, i64 %va) {{
  call void @llvm.trap()
  unreachable
}}

define i64 @run() {{
  %stack = ptrtoint ptr @stack to i64
  %top = add i64 %stack, 32768
  %entry_rsp = sub i64 %top, 8
  %slot = inttoptr i64 %entry_rsp to ptr
  store i64 49374, ptr %slot
  store i64 %entry_rsp, ptr getelementptr (i8, ptr @state, i64 {o_rsp})
  store i64 {G}, ptr getelementptr (i8, ptr @state, i64 {o_r8})
  store i64 {H}, ptr getelementptr (i8, ptr @state, i64 {o_r9})
  call void @sub_{F:X}(ptr @state)
  %rax = load i64, ptr getelementptr (i8, ptr @state, i64 {o_rax})
  ret i64 %rax
}}

define i32 @check(i1 %ok, i32 %code) {{
  %r = select i1 %ok, i32 0, i32 %code
  ret i32 %r
}}

define i32 @main() {{
entry:
  store ptr @ring, ptr getelementptr (i8, ptr @state, i64 {o_ring})
  %rax1 = call i64 @run()
  %rax2 = call i64 @run()
  %misses = load i64, ptr @misses
  %ticks = load i64, ptr @ticks
  %count = load i64, ptr @ring
  %untold = load i32, ptr getelementptr (i8, ptr @ring, i64 8)
  %last_target = load i64, ptr getelementptr (i8, ptr @ring, i64 {last_target})
  %last_ret = load i64, ptr getelementptr (i8, ptr @ring, i64 {last_ret})
  %last_rcx = load i64, ptr getelementptr (i8, ptr @ring, i64 {last_rcx})
  %prev_target = load i64, ptr getelementptr (i8, ptr @ring, i64 {prev_target})
  %prev_ret = load i64, ptr getelementptr (i8, ptr @ring, i64 {prev_ret})
  %prev_rcx = load i64, ptr getelementptr (i8, ptr @ring, i64 {prev_rcx})
  %prev_rdx = load i64, ptr getelementptr (i8, ptr @ring, i64 {prev_rdx})
  %rip = load i64, ptr getelementptr (i8, ptr @state, i64 {o_rip})
  %ok_rax1 = icmp eq i64 %rax1, {want_rax}
  %ok_rax2 = icmp eq i64 %rax2, {want_rax}
  %ok_rax = and i1 %ok_rax1, %ok_rax2
  %c1 = call i32 @check(i1 %ok_rax, i32 1)
  %ok_misses = icmp eq i64 %misses, 2
  %c2 = call i32 @check(i1 %ok_misses, i32 2)
  %ok_ticks = icmp eq i64 %ticks, 2
  %ok_count = icmp eq i64 %count, {hits}
  %ok_untold = icmp eq i32 %untold, {untold}
  %ok_t1 = and i1 %ok_ticks, %ok_count
  %ok_t = and i1 %ok_t1, %ok_untold
  %c3 = call i32 @check(i1 %ok_t, i32 4)
  %ok_l1 = icmp eq i64 %last_target, {H}
  %ok_l2 = icmp eq i64 %last_ret, 49374
  %ok_l3 = icmp eq i64 %last_rcx, {sum}
  %ok_la = and i1 %ok_l1, %ok_l2
  %ok_l = and i1 %ok_la, %ok_l3
  %c4 = call i32 @check(i1 %ok_l, i32 8)
  %ok_p1 = icmp eq i64 %prev_target, {G}
  %ok_p2 = icmp ugt i64 %prev_ret, {F}
  %ok_p3 = icmp ult i64 %prev_ret, {G}
  %ok_p4 = icmp eq i64 %prev_rcx, {last_i}
  %ok_p5 = icmp eq i64 %prev_rdx, 1
  %ok_pa = and i1 %ok_p1, %ok_p2
  %ok_pb = and i1 %ok_p3, %ok_p4
  %ok_pc = and i1 %ok_pa, %ok_pb
  %ok_p = and i1 %ok_pc, %ok_p5
  %c5 = call i32 @check(i1 %ok_p, i32 16)
  %ok_rip = icmp eq i64 %rip, {H}
  %c6 = call i32 @check(i1 %ok_rip, i32 32)
  %o1 = or i32 %c1, %c2
  %o2 = or i32 %o1, %c3
  %o3 = or i32 %o2, %c4
  %o4 = or i32 %o3, %c5
  %o5 = or i32 %o4, %c6
  ret i32 %o5
}}
"#,
        ring_bytes = 16 + 32 * 64,
        last_i = CALLS - 1,
    )
}

#[test]
fn indirect_call_cache_runs_natively() {
    if !cfg!(target_arch = "x86_64") {
        eprintln!("skipping native inline-cache test: host is not x86-64");
        return;
    }
    let Some(tool) = find_llvm_tool() else {
        eprintln!("skipping native inline-cache test: no LLVM tool (llc/clang) found");
        return;
    };
    let target = LiftTarget::native_host();
    let triple = target.triple().to_string();
    let dir = TempDir::new();
    let ir = lift_ir(LiftOptions {
        indirect_call_cache: true,
    });
    let lifted_ll = dir.0.join("lifted.ll");
    let driver_ll_path = dir.0.join("driver.ll");
    fs::write(&lifted_ll, target.retarget(ir)).expect("write lifted.ll");
    fs::write(&driver_ll_path, driver_ll(&triple)).expect("write driver.ll");
    let obj_ext = if triple.contains("windows") {
        "obj"
    } else {
        "o"
    };
    // The driver first: if the tool cannot compile it for this host, the test is a skip; a
    // lifted module that does not compile after that is a failure.
    let mut objects = Vec::new();
    for ll in [&driver_ll_path, &lifted_ll] {
        let obj = ll.with_extension(obj_ext);
        if let Err(err) = compile_to_object(&tool, &target, ll, &obj) {
            assert!(
                objects.is_empty(),
                "the lifted module does not compile: {err}"
            );
            eprintln!(
                "skipping native inline-cache test: {} cannot compile for {triple}: {err}",
                tool.path().display()
            );
            return;
        }
        objects.push(obj);
    }
    let exe = match link(&dir.0, &objects, &triple) {
        Ok(exe) => exe,
        Err(reason) => {
            eprintln!("skipping native inline-cache test: {reason}");
            return;
        }
    };
    let status = Command::new(&exe)
        .status()
        .expect("run the native executable");
    assert_eq!(
        status.code(),
        Some(0),
        "1 = wrong rax, 2 = misses, 4 = ticks/ring count/untold, 8 = last ring entry (jmp), \
         16 = previous ring entry (call), 32 = rip"
    );
}
