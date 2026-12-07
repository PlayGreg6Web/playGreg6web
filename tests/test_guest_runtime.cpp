#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "abi/playgta6_abi.h"
#include "guest/guest_runtime.h"
#include "os/vmem.h"
#include "os/win32_kernel.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_guest_runtime.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
using namespace playgta6::guest;
using playgta6::os::PageProtect;
using playgta6::os::VirtualMemoryArena;

constexpr uint64_t kImageBase = 0x140000000ULL;
constexpr uint64_t kAdd6 = 0x140001000ULL;
constexpr uint64_t kCaller = 0x140001100ULL;
constexpr uint64_t kViaIat = 0x140001200ULL;
constexpr uint64_t kUnknownCaller = 0x140001300ULL;
constexpr uint64_t kTrapFn = 0x140001400ULL;
constexpr uint64_t kUnimplementedFn = 0x140001500ULL;
constexpr uint64_t kDivideFn = 0x140001600ULL;
constexpr uint64_t kJmpReturn = 0x140001700ULL;
constexpr uint64_t kLeaky = 0x140001800ULL;
constexpr uint64_t kMul = 0x140001900ULL;
constexpr uint64_t kProbe = 0x140001A00ULL;
constexpr uint32_t kIatRva = 0x3000;

// Guest memory used by the hand-written "lifted" functions below.
VirtualMemoryArena* g_arena = nullptr;

uint64_t load64(uint64_t va) {
    uint64_t value = 0;
    CHECK(g_arena->read(va, &value, sizeof(value)));
    return value;
}

void store64(uint64_t va, uint64_t value) {
    CHECK(g_arena->write(va, &value, sizeof(value)));
}

uint64_t& gpr(GuestState* s, uint32_t reg) {
    return s->gpr[reg];
}

// What lifted code does for `push`, `pop` and `ret` (the popped return address is not checked).
void push(GuestState* s, uint64_t value) {
    gpr(s, GuestReg::Rsp) -= 8;
    store64(gpr(s, GuestReg::Rsp), value);
}

uint64_t pop(GuestState* s) {
    const uint64_t value = load64(gpr(s, GuestReg::Rsp));
    gpr(s, GuestReg::Rsp) += 8;
    return value;
}

void ret(GuestState* s) {
    gpr(s, GuestReg::Rsp) += 8;
}

bool g_entry_aligned = true;

void note_entry(GuestState* s) {
    if ((gpr(s, GuestReg::Rsp) + 8) % 16 != 0) {
        g_entry_aligned = false;
    }
}

// ---------------------------------------------------------------------------
// Hand-written lifted functions (Win64 convention, guest stack in the arena)
// ---------------------------------------------------------------------------

// sub_140001000: rax = rcx + rdx + r8 + r9 + [rsp+40] + [rsp+48]; ret
void sub_add6(GuestState* s) {
    note_entry(s);
    const uint64_t rsp = gpr(s, GuestReg::Rsp);
    gpr(s, GuestReg::Rax) = gpr(s, GuestReg::Rcx) + gpr(s, GuestReg::Rdx) + gpr(s, GuestReg::R8) +
                            gpr(s, GuestReg::R9) + load64(rsp + kGuestStackArgOffset) +
                            load64(rsp + kGuestStackArgOffset + 8);
    ret(s);
}

// sub_140001100(a, b): add6(1..6) via a direct call, then add6(a, b, 10, 20, 30, 40) through the
// dispatcher (`call rax`); returns the sum of both.
void sub_caller(GuestState* s) {
    note_entry(s);
    gpr(s, GuestReg::R12) = gpr(s, GuestReg::Rcx);
    gpr(s, GuestReg::R13) = gpr(s, GuestReg::Rdx);
    gpr(s, GuestReg::Rsp) -= 0x38;  // shadow space + 2 stack args, keeps 16-byte alignment
    const uint64_t rsp = gpr(s, GuestReg::Rsp);

    store64(rsp + 0x20, 5);
    store64(rsp + 0x28, 6);
    gpr(s, GuestReg::Rcx) = 1;
    gpr(s, GuestReg::Rdx) = 2;
    gpr(s, GuestReg::R8) = 3;
    gpr(s, GuestReg::R9) = 4;
    push(s, kCaller + 0x30);  // direct `call sub_140001000`
    sub_add6(s);
    gpr(s, GuestReg::Rbx) = gpr(s, GuestReg::Rax);

    store64(rsp + 0x20, 30);
    store64(rsp + 0x28, 40);
    gpr(s, GuestReg::Rcx) = gpr(s, GuestReg::R12);
    gpr(s, GuestReg::Rdx) = gpr(s, GuestReg::R13);
    gpr(s, GuestReg::R8) = 10;
    gpr(s, GuestReg::R9) = 20;
    gpr(s, GuestReg::Rax) = kAdd6;
    push(s, kCaller + 0x60);  // `call rax`
    __playgta6_indirect_call(s, gpr(s, GuestReg::Rax));

    gpr(s, GuestReg::Rax) += gpr(s, GuestReg::Rbx);
    gpr(s, GuestReg::Rsp) += 0x38;
    ret(s);
}

// sub_140001200: `call [rip+iat0]` then `jmp [rip+iat1]` with rcx = rax, rdx = 1.
void sub_via_iat(GuestState* s) {
    note_entry(s);
    push(s, kViaIat + 0x10);
    __playgta6_indirect_call(s, load64(kImageBase + kIatRva));
    gpr(s, GuestReg::Rcx) = gpr(s, GuestReg::Rax);
    gpr(s, GuestReg::Rdx) = 1;
    __playgta6_indirect_call(s, load64(kImageBase + kIatRva + 8));  // tail call: no push, no ret
}

// sub_140001300: `call` into the middle of sub_140001200 (not a function entry).
void sub_unknown_caller(GuestState* s) {
    push(s, kUnknownCaller + 0x10);
    __playgta6_indirect_call(s, kViaIat + 0x34);
    ret(s);
}

void sub_trap(GuestState* s) {
    __playgta6_trap(s, kTrapFn + 4);
}

void sub_unimplemented(GuestState* s) {
    __playgta6_unimplemented(s, kUnimplementedFn + 8);
}

void sub_divide(GuestState* s) {
    __playgta6_divide_error(s, kDivideFn + 0xC);
}

uint64_t g_seen_return_address = 0;

// sub_140001700: mov eax, 99; pop rcx; jmp rcx
void sub_jmp_return(GuestState* s) {
    gpr(s, GuestReg::Rax) = 99;
    gpr(s, GuestReg::Rcx) = pop(s);
    g_seen_return_address = gpr(s, GuestReg::Rcx);
    __playgta6_indirect_call(s, gpr(s, GuestReg::Rcx));
}

// sub_140001800: forgets its `ret`.
void sub_leaky(GuestState* s) {
    gpr(s, GuestReg::Rax) = 1;
}

// sub_140001900: rax = rcx * rdx; ret
void sub_mul(GuestState* s) {
    note_entry(s);
    gpr(s, GuestReg::Rax) = gpr(s, GuestReg::Rcx) * gpr(s, GuestReg::Rdx);
    ret(s);
}

// sub_140001A00: records the first g_probe_count Win64 arguments it receives.
size_t g_probe_count = 0;
std::vector<uint64_t> g_probe_args;

void sub_probe(GuestState* s) {
    note_entry(s);
    static constexpr uint32_t kRegs[4] = {GuestReg::Rcx, GuestReg::Rdx, GuestReg::R8, GuestReg::R9};
    g_probe_args.clear();
    for (size_t i = 0; i < g_probe_count; ++i) {
        g_probe_args.push_back(i < 4 ? gpr(s, kRegs[i])
                                     : load64(gpr(s, GuestReg::Rsp) + kGuestStackArgOffset + 8 * (i - 4)));
    }
    gpr(s, GuestReg::Rax) = g_probe_count;
    ret(s);
}

// Registered table of the fake image (sorted by va).
const LiftedFunctionEntry kImageFunctions[] = {
    {kAdd6, sub_add6},
    {kCaller, sub_caller},
    {kViaIat, sub_via_iat},
    {kUnknownCaller, sub_unknown_caller},
    {kTrapFn, sub_trap},
    {kUnimplementedFn, sub_unimplemented},
    {kDivideFn, sub_divide},
    {kJmpReturn, sub_jmp_return},
    {kLeaky, sub_leaky},
    {kMul, sub_mul},
    {kProbe, sub_probe},
};

// ---------------------------------------------------------------------------
// Host thunks (R5 shape: entered after the guest pushed its return address, pop it like `ret`)
// ---------------------------------------------------------------------------

void thunk_mul_add(void* state) {
    auto* s = static_cast<GuestState*>(state);
    gpr(s, GuestReg::Rax) = gpr(s, GuestReg::Rcx) * 10 + gpr(s, GuestReg::Rdx);
    ret(s);
}

void thunk_add(void* state) {
    auto* s = static_cast<GuestState*>(state);
    gpr(s, GuestReg::Rax) = gpr(s, GuestReg::Rcx) + gpr(s, GuestReg::Rdx);
    ret(s);
}

// RunCallback(fn, value): calls guest fn(value, 3) and returns its result + 1.
void thunk_run_callback(void* state) {
    auto* s = static_cast<GuestState*>(state);
    const uint64_t result =
        call_guest_args(*g_arena, *s, gpr(s, GuestReg::Rcx), gpr(s, GuestReg::Rdx), uint64_t{3});
    gpr(s, GuestReg::Rax) = result + 1;
    ret(s);
}

// ---------------------------------------------------------------------------
// Fault handling for tests: throw out of the guest call
// ---------------------------------------------------------------------------

struct GuestFault {
    FaultInfo info;
    std::string message;
};

void throwing_handler(const FaultInfo* info) {
    char message[1024];
    format_fault(*info, message, sizeof(message));
    throw GuestFault{*info, message};
}

template <typename F>
bool expect_fault(F&& body, GuestFault* out) {
    try {
        body();
    } catch (const GuestFault& fault) {
        *out = fault;
        return true;
    }
    return false;
}

struct Fixture {
    VirtualMemoryArena arena;
    GuestThread thread{};

    Fixture() {
        reset_guest_runtime();
        set_fault_handler(throwing_handler);
        g_arena = &arena;
        CHECK(register_lifted_functions(kImageFunctions));
        CHECK(arena.reserve(kImageBase, 0x10000, PageProtect::ReadWrite) == kImageBase);
        CHECK(arena.commit(kImageBase, 0x4000, PageProtect::ReadWrite));
        CHECK(create_guest_thread(arena, 64 * 1024, thread));
        g_entry_aligned = true;
    }

    ~Fixture() {
        destroy_guest_thread(arena, thread);
        g_arena = nullptr;
        reset_guest_runtime();
    }

    GuestState& state() {
        return thread.state;
    }

    uint64_t call(uint64_t va, std::initializer_list<uint64_t> args = {}) {
        return call_guest(arena, thread.state, va, std::span<const uint64_t>(args.begin(), args.size()));
    }

    // After a fault unwound a guest call, rsp is left where the fault happened.
    void reset_stack() {
        thread.state.gpr[GuestReg::Rsp] = thread.stack_top;
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

void test_registry_lookup() {
    Fixture fx;
    CHECK(lifted_function_count() == sizeof(kImageFunctions) / sizeof(kImageFunctions[0]));
    CHECK(find_lifted_function(kAdd6) == sub_add6);
    CHECK(find_lifted_function(kProbe) == sub_probe);
    CHECK(find_lifted_function(kAdd6 + 1) == nullptr);
    CHECK(find_lifted_function(kAdd6 - 0x10) == nullptr);
    CHECK(find_lifted_function(0) == nullptr);
    CHECK(pg6_guest_find_lifted_function(kMul) == sub_mul);

    // Validation.
    static const LiftedFunctionEntry unsorted[] = {{0x150000020, sub_mul}, {0x150000010, sub_mul}};
    static const LiftedFunctionEntry duplicate[] = {{0x150000010, sub_mul}, {0x150000010, sub_mul}};
    static const LiftedFunctionEntry null_fn[] = {{0x150000010, nullptr}};
    static const LiftedFunctionEntry overlapping[] = {{0x140000800, sub_mul}, {0x140001050, sub_mul}};
    static const LiftedFunctionEntry synthetic[] = {{kSyntheticBase + 0x100, sub_mul}};
    static const LiftedFunctionEntry second_module[] = {{0x150000000, sub_mul}, {0x150000040, sub_add6}};
    CHECK(!register_lifted_functions(unsorted));
    CHECK(!register_lifted_functions(duplicate));
    CHECK(!register_lifted_functions(null_fn));
    CHECK(!register_lifted_functions(overlapping));
    CHECK(!register_lifted_functions(synthetic));
    CHECK(register_lifted_functions(std::span<const LiftedFunctionEntry>()));
    CHECK(pg6_guest_register_lifted_functions(nullptr, 1) == 0);
    CHECK(pg6_guest_register_lifted_functions(second_module, 2) == 1);
    CHECK(find_lifted_function(0x150000040) == sub_add6);
    CHECK(find_lifted_function(kAdd6) == sub_add6);
    CHECK(lifted_function_count() == sizeof(kImageFunctions) / sizeof(kImageFunctions[0]) + 2);
}

void test_guest_thread_stack() {
    Fixture fx;
    const GuestThread& t = fx.thread;
    CHECK(t.stack_top - t.stack_limit == 64 * 1024);
    CHECK(t.stack_limit - t.stack_reservation == os::kPageSize);
    CHECK(t.stack_top % 16 == 0);
    CHECK(t.state.gpr[GuestReg::Rsp] == t.stack_top);
    CHECK(t.state.gs_base == 0);

    uint64_t value = 0x1234;
    CHECK(fx.arena.write(t.stack_top - 8, &value, 8));
    CHECK(fx.arena.write(t.stack_limit, &value, 8));
    CHECK(!fx.arena.write(t.stack_limit - 8, &value, 8));  // guard page
    CHECK(!fx.arena.read(t.stack_limit - 8, &value, 8));

    set_teb(fx.thread.state, 0x7FFE0000ULL);
    CHECK(fx.thread.state.gs_base == 0x7FFE0000ULL);

    GuestThread other{};
    CHECK(create_guest_thread(fx.arena, 100, other));  // rounded up to one page
    CHECK(other.stack_top - other.stack_limit == os::kPageSize);
    const uint64_t reservation = other.stack_reservation;
    destroy_guest_thread(fx.arena, other);
    CHECK(other.stack_reservation == 0);
    CHECK(fx.arena.query(reservation).state == os::MemState::Free);
}

void test_call_chain_with_win64_args() {
    Fixture fx;
    CHECK(fx.call(kAdd6, {1, 2, 3, 4, 5, 6}) == 21);
    CHECK(fx.state().gpr[GuestReg::Rsp] == fx.thread.stack_top);

    // direct call (1+..+6 = 21) + indirect call (7 + 8 + 10 + 20 + 30 + 40 = 115)
    CHECK(call_guest_args(fx.arena, fx.state(), kCaller, 7, 8) == 136);
    CHECK(fx.state().gpr[GuestReg::Rsp] == fx.thread.stack_top);
    CHECK(fx.state().rip == kAdd6);  // last dispatched target
    CHECK(g_entry_aligned);

    // Every argument count lands in the right register / stack slot with entry alignment.
    for (size_t n = 0; n <= 9; ++n) {
        std::vector<uint64_t> args;
        for (size_t i = 0; i < n; ++i) {
            args.push_back(0x1000 + i);
        }
        g_probe_count = n;
        g_entry_aligned = true;
        CHECK(call_guest(fx.arena, fx.state(), kProbe, args) == n);
        CHECK(g_probe_args == args);
        CHECK(g_entry_aligned);
        CHECK(fx.state().gpr[GuestReg::Rsp] == fx.thread.stack_top);
    }

    // Also from an rsp that is only 8-byte aligned (e.g. a callback from inside a thunk).
    fx.state().gpr[GuestReg::Rsp] = fx.thread.stack_top - 0x48;
    g_probe_count = 5;
    g_entry_aligned = true;
    CHECK(fx.call(kProbe, {1, 2, 3, 4, 5}) == 5);
    CHECK(g_entry_aligned);
    CHECK(fx.state().gpr[GuestReg::Rsp] == fx.thread.stack_top - 0x48);
}

void test_import_binding_and_dispatch() {
    Fixture fx;
    // A read-only IAT page, as after the image loader applied section protections.
    CHECK(fx.arena.protect(kImageBase + kIatRva, os::kPageSize, PageProtect::ReadOnly));

    const ImportSlotBinding slots[] = {
        {kIatRva, thunk_mul_add},
        {kIatRva + 8, thunk_add},
        {kIatRva + 16, nullptr},  // unresolved without a thunk: left alone
    };
    CHECK(bind_import_slots(fx.arena, kImageBase, slots) == 2);
    CHECK(fx.arena.query(kImageBase + kIatRva).protect == PageProtect::ReadOnly);

    const uint64_t slot0 = load64(kImageBase + kIatRva);
    const uint64_t slot1 = load64(kImageBase + kIatRva + 8);
    CHECK(load64(kImageBase + kIatRva + 16) == 0);
    CHECK(slot0 != slot1);
    CHECK(is_synthetic_address(slot0) && is_synthetic_address(slot1));
    CHECK(slot0 != kGuestReturnSentinel && slot1 != kGuestReturnSentinel);
    CHECK(slot0 % kSyntheticStride == 0);
    // Never a real (canonical) x86-64 address, never an O7 virtual module handle.
    CHECK((slot0 >> 47) != 0 && (slot0 >> 47) != 0x1FFFF);

    SyntheticTarget info{};
    CHECK(describe_synthetic(slot0, &info));
    CHECK(info.is_import && info.slot_rva == kIatRva && info.image_base == kImageBase);
    CHECK(info.thunk == thunk_mul_add);
    CHECK(!describe_synthetic(kGuestReturnSentinel, &info));
    CHECK(!describe_synthetic(slot1 + 1, &info));

    // call [iat0] -> 4 * 10 + 2 = 42, then jmp [iat1] -> 42 + 1; the thunk's pop balances the stack.
    CHECK(fx.call(kViaIat, {4, 2}) == 43);
    CHECK(fx.state().gpr[GuestReg::Rsp] == fx.thread.stack_top);

    // A bound import is also a valid call_guest target.
    CHECK(fx.call(slot1, {5, 6}) == 11);

    // Binding through the C ABI uses the process arena.
    os::win32::set_vmem_arena(&fx.arena);
    const Pg6ImportSlotBinding more[] = {{kIatRva + 24, thunk_add}};
    CHECK(pg6_guest_bind_import_slots(kImageBase, more, 1) == 1);
    CHECK(is_synthetic_address(load64(kImageBase + kIatRva + 24)));
    CHECK(pg6_guest_bind_import_slots(kImageBase + 0x100000, more, 1) == 0);  // unmapped
    os::win32::set_vmem_arena(nullptr);
}

void test_host_callable_and_nested_callback() {
    Fixture fx;
    constexpr uint64_t kProc = 0xDEADBEEF00ULL;
    const uint64_t run_callback = register_host_callable(thunk_run_callback, "RunCallback", kProc);
    CHECK(is_synthetic_address(run_callback));
    CHECK(guest_callable_for_proc(kProc) == run_callback);
    CHECK(pg6_guest_callable_for_proc(kProc) == run_callback);
    CHECK(guest_callable_for_proc(kProc + 1) == 0);
    CHECK(register_host_callable(nullptr, "x", 0) == 0);

    SyntheticTarget info{};
    CHECK(describe_synthetic(run_callback, &info));
    CHECK(!info.is_import && info.thunk == thunk_run_callback);
    CHECK(info.name != nullptr && std::strcmp(info.name, "RunCallback") == 0);

    // RunCallback(sub_mul, 7): guest -> host thunk -> guest callback (7 * 3) -> + 1.
    g_entry_aligned = true;
    CHECK(fx.call(run_callback, {kMul, 7}) == 22);
    CHECK(g_entry_aligned);
    CHECK(fx.state().gpr[GuestReg::Rsp] == fx.thread.stack_top);
}

void test_unknown_targets_fault() {
    Fixture fx;
    GuestFault fault{};

    // A target inside lifted code that is not a function entry (jump-table default arm, ...).
    CHECK(expect_fault([&] { fx.call(kUnknownCaller); }, &fault));
    CHECK(static_cast<FaultKind>(fault.info.kind) == FaultKind::UnknownTarget);
    CHECK(fault.info.va == kViaIat + 0x34);
    CHECK(fault.info.detail == kViaIat);
    CHECK(fault.info.state == &fx.state());
    CHECK(fault.message.find("unknown target at 0x0000000140001234") != std::string::npos);
    CHECK(fault.message.find("sub_140001200 + 0x34") != std::string::npos);
    CHECK(fault.message.find("rsp=") != std::string::npos);
    fx.reset_stack();

    // Nothing registered anywhere near.
    CHECK(expect_fault([&] { fx.call(0x7000000000ULL); }, &fault));
    CHECK(static_cast<FaultKind>(fault.info.kind) == FaultKind::UnknownTarget);
    CHECK(fault.info.va == 0x7000000000ULL);
    fx.reset_stack();

    CHECK(expect_fault([&] { fx.call(0x10); }, &fault));
    CHECK(fault.info.va == 0x10 && fault.info.detail == 0);
    fx.reset_stack();

    // Unbound and misaligned synthetic addresses.
    CHECK(expect_fault([&] { fx.call(kSyntheticBase + 5000 * kSyntheticStride); }, &fault));
    CHECK(static_cast<FaultKind>(fault.info.kind) == FaultKind::UnknownTarget);
    CHECK(fault.message.find("synthetic address not bound") != std::string::npos);
    fx.reset_stack();
    const uint64_t bound = register_host_callable(thunk_add);
    CHECK(expect_fault([&] { fx.call(bound + 4); }, &fault));
    CHECK(fault.info.va == bound + 4);
    fx.reset_stack();
    CHECK(fx.call(bound, {1, 2}) == 3);
}

void test_non_returning_helpers_fault() {
    Fixture fx;
    struct Case {
        uint64_t fn;
        FaultKind kind;
        uint64_t va;
        const char* text;
    };
    const Case cases[] = {
        {kTrapFn, FaultKind::Trap, kTrapFn + 4, "guest fault: trap at 0x0000000140001404"},
        {kUnimplementedFn, FaultKind::Unimplemented, kUnimplementedFn + 8,
         "guest fault: unimplemented instruction at 0x0000000140001508"},
        {kDivideFn, FaultKind::DivideError, kDivideFn + 0xC,
         "guest fault: divide error at 0x000000014000160c"},
    };
    for (const Case& c : cases) {
        GuestFault fault{};
        fx.state().gpr[GuestReg::Rbx] = 0xB0B0B0B0ULL;
        CHECK(expect_fault([&] { fx.call(c.fn); }, &fault));
        CHECK(static_cast<FaultKind>(fault.info.kind) == c.kind);
        CHECK(fault.info.va == c.va);
        CHECK(fault.info.state == &fx.state());
        CHECK(fx.state().rip == c.va);
        CHECK(fault.message.rfind(c.text, 0) == 0);
        CHECK(fault.message.find("rbx=00000000b0b0b0b0") != std::string::npos);
        fx.reset_stack();
    }
}

void test_sentinel_and_stack_checks() {
    Fixture fx;
    // `pop rcx; jmp rcx` in the entry function jumps to the sentinel: the call ends cleanly.
    CHECK(fx.call(kJmpReturn) == 99);
    CHECK(g_seen_return_address == kGuestReturnSentinel);
    CHECK(fx.state().gpr[GuestReg::Rsp] == fx.thread.stack_top);

    GuestFault fault{};
    CHECK(expect_fault([&] { fx.call(kLeaky); }, &fault));
    CHECK(static_cast<FaultKind>(fault.info.kind) == FaultKind::StackImbalance);
    CHECK(fault.info.va == kLeaky);
    CHECK(fault.info.detail == fx.thread.stack_top - 40);  // entry rsp: nothing popped
    fx.reset_stack();

    fx.state().gpr[GuestReg::Rsp] = 0x700000000000ULL;  // not mapped
    CHECK(expect_fault([&] { fx.call(kAdd6); }, &fault));
    CHECK(static_cast<FaultKind>(fault.info.kind) == FaultKind::BadStack);
    CHECK(fault.info.detail == 0x700000000000ULL - 0x28);
    fx.state().gpr[GuestReg::Rsp] = 0x20;
    CHECK(expect_fault([&] { fx.call(kAdd6); }, &fault));
    CHECK(static_cast<FaultKind>(fault.info.kind) == FaultKind::BadStack);
    fx.reset_stack();
}

void test_fault_handler_install_and_format() {
    Fixture fx;
    CHECK(set_fault_handler(nullptr) == throwing_handler);
    CHECK(pg6_guest_set_fault_handler(throwing_handler) == nullptr);
    CHECK(pg6_guest_set_fault_handler(throwing_handler) == throwing_handler);

    // snprintf-style length reporting with a small buffer.
    const FaultInfo info{static_cast<uint32_t>(FaultKind::Trap), 0, 0x140001000ULL, 0, nullptr};
    char small[16];
    const size_t full = format_fault(info, small, sizeof(small));
    CHECK(full == std::strlen("guest fault: trap at 0x0000000140001000"));
    CHECK(std::strlen(small) == sizeof(small) - 1);
    CHECK(std::strcmp(fault_kind_name(FaultKind::BadStack), "guest stack not writable") == 0);
}

void test_c_abi_thread_and_call() {
    Fixture fx;
    os::win32::set_vmem_arena(&fx.arena);
    Pg6GuestThread thread{};
    CHECK(pg6_guest_thread_create(&thread, 0) == 1);
    CHECK(thread.stack_top - thread.stack_limit == kDefaultGuestStackSize);
    const uint64_t args[6] = {10, 20, 30, 40, 50, 60};
    CHECK(pg6_guest_call(&thread.state, kAdd6, args, 6) == 210);
    CHECK(thread.state.gpr[GuestReg::Rsp] == thread.stack_top);
    pg6_guest_thread_destroy(&thread);
    CHECK(thread.stack_top == 0);
    CHECK(pg6_guest_thread_create(nullptr, 0) == 0);
    os::win32::set_vmem_arena(nullptr);
}

void bulk_fn(GuestState* s) {
    gpr(s, GuestReg::Rax) = s->rip;  // the dispatcher stores the target in rip
    ret(s);
}

constexpr uint64_t kBulkBase = 0x200000000ULL;
constexpr size_t kBulkCount = 200000;

std::vector<LiftedFunctionEntry>& bulk_table() {
    static std::vector<LiftedFunctionEntry> table = [] {
        std::vector<LiftedFunctionEntry> t;
        t.reserve(kBulkCount);
        for (size_t i = 0; i < kBulkCount; ++i) {
            t.push_back({kBulkBase + i * 16, bulk_fn});
        }
        return t;
    }();
    return table;
}

void test_bulk_registration() {
    Fixture fx;
    const auto& table = bulk_table();
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(register_lifted_functions(table));
    const auto t1 = std::chrono::steady_clock::now();
    CHECK(lifted_function_count() == kBulkCount + sizeof(kImageFunctions) / sizeof(kImageFunctions[0]));

    size_t hits = 0;
    size_t misses = 0;
    for (size_t i = 0; i < kBulkCount; ++i) {
        hits += find_lifted_function(kBulkBase + i * 16) == bulk_fn ? 1 : 0;
        misses += find_lifted_function(kBulkBase + i * 16 + 8) == nullptr ? 1 : 0;
    }
    const auto t2 = std::chrono::steady_clock::now();
    CHECK(hits == kBulkCount);
    CHECK(misses == kBulkCount);

    const double register_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double lookup_ns =
        std::chrono::duration<double, std::nano>(t2 - t1).count() / (2.0 * kBulkCount);
    std::printf("bulk: registered %zu functions in %.3f ms, %.1f ns per lookup\n", kBulkCount,
                register_ms, lookup_ns);
    CHECK(register_ms < 1000.0);  // one validation pass, no per-entry allocation
    CHECK(lookup_ns < 20000.0);   // O(log n); generous for unoptimized/sanitizer builds

    const uint64_t last = kBulkBase + (kBulkCount - 1) * 16;
    CHECK(fx.call(last) == last);
}

void test_concurrent_dispatch() {
    Fixture fx;
    CHECK(register_lifted_functions(bulk_table()));
    const ImportSlotBinding slots[] = {{kIatRva, thunk_mul_add}, {kIatRva + 8, thunk_add}};
    CHECK(bind_import_slots(fx.arena, kImageBase, slots) == 2);

    constexpr int kThreads = 4;
    constexpr int kIterations = 5000;
    std::atomic<bool> start{false};
    std::atomic<int> errors{0};
    std::vector<std::thread> workers;
    for (int w = 0; w < kThreads; ++w) {
        workers.emplace_back([&, w] {
            GuestThread thread{};
            if (!create_guest_thread(fx.arena, 32 * 1024, thread)) {
                errors.fetch_add(1);
                return;
            }
            while (!start.load()) {
                std::this_thread::yield();
            }
            uint64_t x = 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(w + 1);
            for (int i = 0; i < kIterations; ++i) {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                const uint64_t va = kBulkBase + (x % kBulkCount) * 16;
                if (find_lifted_function(va) != bulk_fn) {
                    errors.fetch_add(1);
                }
                const uint64_t a = static_cast<uint64_t>(i);
                if (call_guest_args(fx.arena, thread.state, kViaIat, a, uint64_t{0}) != a * 10 + 1) {
                    errors.fetch_add(1);
                }
                // Host callables being registered concurrently are either invisible or complete.
                SyntheticTarget info{};
                const uint64_t probe = kSyntheticBase + (1 + x % 6000) * kSyntheticStride;
                if (describe_synthetic(probe, &info) && info.thunk == nullptr) {
                    errors.fetch_add(1);
                }
            }
            destroy_guest_thread(fx.arena, thread);
        });
    }
    start.store(true);
    uint64_t last = 0;
    for (int i = 0; i < 5000; ++i) {  // crosses a synthetic table chunk boundary
        last = register_host_callable(thunk_add);
    }
    for (auto& worker : workers) {
        worker.join();
    }
    CHECK(errors.load() == 0);
    CHECK(last == kSyntheticBase + 5002 * kSyntheticStride);
}

// ---------------------------------------------------------------------------
// Dispatch cache (O33): direct __playgta6_indirect_call, targets that only record the call
// ---------------------------------------------------------------------------

thread_local uint64_t t_last_kind = 0;  // 1..3 lifted fns, 10 + local_idx for shard dispatchers
thread_local uint64_t t_last_rip = 0;

void cache_fn_a(GuestState* s) {
    t_last_kind = 1;
    t_last_rip = s->rip;
}
void cache_fn_b(GuestState* s) {
    t_last_kind = 2;
    t_last_rip = s->rip;
}
void cache_fn_c(GuestState* s) {
    t_last_kind = 3;
    t_last_rip = s->rip;
}
void cache_shard(uint32_t local_idx, Pg6GuestState* s) {
    t_last_kind = 10 + local_idx;
    t_last_rip = s->rip;
}
void cache_thunk(void* state) {
    t_last_kind = 100;
    t_last_rip = static_cast<GuestState*>(state)->rip;
}

constexpr uint64_t kCacheBase = 0x300000000ULL;

// Dispatches `va` on a fresh state; returns the callee's kind, or 0 after an UnknownTarget fault
// (whose info lands in *fault).
// (Called through a pointer: with /EHsc MSVC assumes a direct call to an extern "C" function
// cannot throw, but the throwing fault handler leaves through it.)
void (*volatile g_indirect_call)(GuestState*, uint64_t) = __playgta6_indirect_call;

uint64_t dispatch(uint64_t va, GuestFault* fault = nullptr) {
    GuestState state{};
    t_last_kind = 0;
    t_last_rip = 0;
    GuestFault local{};
    if (expect_fault([&] { g_indirect_call(&state, va); }, fault != nullptr ? fault : &local)) {
        return 0;
    }
    return t_last_rip == va ? t_last_kind : 0xBAD;
}

bool register_shard_table(const Pg6ShardFunctionEntry* entries, uint64_t count, const Pg6ShardDispatchFn* shards,
                          uint32_t shard_count) {
    Pg6ShardDispatchTable table{};
    table.version = kPg6ShardDispatchVersion;
    table.shard_count = shard_count;
    table.entry_count = count;
    table.shards = shards;
    table.entries = entries;
    return register_shard_dispatch_table(table);
}

void test_dispatch_cache_semantics() {
    for (bool enabled : {true, false}) {
        reset_guest_runtime();
        set_fault_handler(throwing_handler);
        set_dispatch_cache_enabled(enabled);
        static const LiftedFunctionEntry table[] = {{kCacheBase + 0x10, cache_fn_a},
                                                    {kCacheBase + 0x20, cache_fn_b}};
        static const Pg6ShardDispatchFn shards[] = {cache_shard};
        static const Pg6ShardFunctionEntry shard_entries[] = {{kCacheBase + 0x1000, 0, 7},
                                                              {kCacheBase + 0x1010, 0, 8}};
        CHECK(register_lifted_functions(table));
        CHECK(register_shard_table(shard_entries, 2, shards, 1));

        // Hits: the same answer on every call, both dispatch modes.
        for (int i = 0; i < 3; ++i) {
            CHECK(dispatch(kCacheBase + 0x10) == 1);
            CHECK(dispatch(kCacheBase + 0x20) == 2);
            CHECK(dispatch(kCacheBase + 0x1000) == 17);
            CHECK(dispatch(kCacheBase + 0x1010) == 18);
        }

        // Unknown targets keep faulting with the same report, also after hits nearby.
        for (int i = 0; i < 2; ++i) {
            GuestFault fault{};
            CHECK(dispatch(kCacheBase + 0x18, &fault) == 0);
            CHECK(static_cast<FaultKind>(fault.info.kind) == FaultKind::UnknownTarget);
            CHECK(fault.info.va == kCacheBase + 0x18 && fault.info.detail == kCacheBase + 0x10);
            CHECK(dispatch(kCacheBase + 0x1008, &fault) == 0);
            CHECK(fault.info.va == kCacheBase + 0x1008 && fault.info.detail == kCacheBase + 0x1000);
            CHECK(dispatch(0, &fault) == 0);
            CHECK(fault.info.va == 0 && fault.info.detail == 0);
            CHECK(dispatch(kSyntheticBase + 900 * kSyntheticStride, &fault) == 0);
            CHECK(fault.message.find("synthetic address not bound") != std::string::npos);
        }

        // A later per-function table takes precedence over a shard entry the thread has cached.
        static const LiftedFunctionEntry shadow[] = {{kCacheBase + 0x1010, cache_fn_c}};
        const uint64_t generation = dispatch_cache_generation();
        CHECK(register_lifted_functions(shadow));
        CHECK(dispatch_cache_generation() > generation);
        CHECK(dispatch(kCacheBase + 0x1010) == 3);
        CHECK(dispatch(kCacheBase + 0x1000) == 17);

        // Host callables and import slots invalidate too, and dispatch to them is uncached.
        uint64_t g = dispatch_cache_generation();
        const uint64_t host = register_host_callable(cache_thunk, "cache_thunk");
        CHECK(host != 0 && dispatch_cache_generation() > g);
        CHECK(dispatch(host) == 100);
        CHECK(dispatch(host) == 100);
        CHECK(dispatch(kCacheBase + 0x10) == 1);

        // reset_guest_runtime drops cached entries: the same VA now resolves to the new table.
        reset_guest_runtime();
        set_fault_handler(throwing_handler);
        GuestFault fault{};
        CHECK(dispatch(kCacheBase + 0x10, &fault) == 0);
        CHECK(static_cast<FaultKind>(fault.info.kind) == FaultKind::UnknownTarget);
        static const LiftedFunctionEntry replacement[] = {{kCacheBase + 0x10, cache_fn_c}};
        CHECK(register_lifted_functions(replacement));
        CHECK(dispatch(kCacheBase + 0x10) == 3);
        g = dispatch_cache_generation();
        CHECK(set_dispatch_cache_enabled(true) == true || !enabled);
        CHECK(dispatch_cache_generation() > g);
    }
    reset_guest_runtime();
}

// Many VAs that share cache slots: every dispatch still reaches its own function.
void test_dispatch_cache_collisions() {
    reset_guest_runtime();
    set_fault_handler(throwing_handler);
    static std::vector<LiftedFunctionEntry> table = [] {
        std::vector<LiftedFunctionEntry> t;
        for (uint64_t i = 0; i < 20000; ++i) {
            t.push_back({kCacheBase + 0x100000 + i * 16, (i % 2) != 0 ? cache_fn_b : cache_fn_a});
        }
        return t;
    }();
    CHECK(register_lifted_functions(table));
    int wrong = 0;
    for (int pass = 0; pass < 3; ++pass) {
        for (uint64_t i = 0; i < 20000; i += 1 + pass) {
            if (dispatch(kCacheBase + 0x100000 + i * 16) != ((i % 2) != 0 ? 2u : 1u)) {
                ++wrong;
            }
        }
    }
    CHECK(wrong == 0);
    reset_guest_runtime();
}

// Readers on many threads keep dispatching while the main thread registers a table that shadows
// a shard entry they have cached and host callables: once a reader has seen the registration
// complete, it must never get the stale target again.
void test_dispatch_cache_concurrent_invalidation() {
    reset_guest_runtime();
    set_fault_handler(throwing_handler);
    static const Pg6ShardDispatchFn shards[] = {cache_shard};
    static const Pg6ShardFunctionEntry shard_entries[] = {{kCacheBase + 0x2000, 0, 5},
                                                          {kCacheBase + 0x2010, 0, 6}};
    CHECK(register_shard_table(shard_entries, 2, shards, 1));
    static const LiftedFunctionEntry base[] = {{kCacheBase + 0x10, cache_fn_a}};
    CHECK(register_lifted_functions(base));

    constexpr int kThreads = 8;
    std::atomic<bool> start{false};
    std::atomic<bool> shadowed{false};
    std::atomic<bool> stop{false};
    std::atomic<int> errors{0};
    std::atomic<int> saw_new{0};
    std::vector<std::thread> workers;
    for (int w = 0; w < kThreads; ++w) {
        workers.emplace_back([&] {
            while (!start.load()) {
                std::this_thread::yield();
            }
            bool done = false;
            while (!done) {
                done = stop.load(std::memory_order_acquire);
                const bool after = shadowed.load(std::memory_order_acquire);
                const uint64_t k = dispatch(kCacheBase + 0x2000);
                if (after ? k != 2 : (k != 15 && k != 2)) {
                    errors.fetch_add(1);
                }
                if (dispatch(kCacheBase + 0x2010) != 16 || dispatch(kCacheBase + 0x10) != 1) {
                    errors.fetch_add(1);
                }
                if (after && k == 2) {
                    saw_new.fetch_add(1);
                }
            }
        });
    }
    start.store(true);
    for (int i = 0; i < 2000; ++i) {
        register_host_callable(cache_thunk);
    }
    static const LiftedFunctionEntry shadow[] = {{kCacheBase + 0x2000, cache_fn_b}};
    CHECK(register_lifted_functions(shadow));
    shadowed.store(true, std::memory_order_release);
    for (int i = 0; i < 2000; ++i) {
        register_host_callable(cache_thunk);
    }
    stop.store(true, std::memory_order_release);
    for (auto& worker : workers) {
        worker.join();
    }
    CHECK(errors.load() == 0);
    CHECK(saw_new.load() >= kThreads);  // every reader's last iteration ran after the shadowing
    reset_guest_runtime();
}

// ---------------------------------------------------------------------------
// O45: L1 dispatch cache, observer on hits, exact invalidation, O(1) synthetic snapshot
// ---------------------------------------------------------------------------

thread_local uint64_t t_observer_calls = 0;
thread_local uint64_t t_observer_last_target = 0;
thread_local uint64_t t_observer_last_rip = 0;

void counting_observer(GuestState* state, uint64_t target) {
    ++t_observer_calls;
    t_observer_last_target = target;
    t_observer_last_rip = state->rip;
}

void cache_thunk_alt(void* state) {
    t_last_kind = 101;
    t_last_rip = static_cast<GuestState*>(state)->rip;
}

void test_l1_dispatch_cache_and_observer() {
    reset_guest_runtime();
    set_fault_handler(throwing_handler);
    set_dispatch_cache_enabled(true);

    VirtualMemoryArena arena;
    CHECK(arena.reserve(kImageBase, 0x10000, PageProtect::ReadWrite) == kImageBase);
    CHECK(arena.commit(kImageBase, 0x4000, PageProtect::ReadWrite));
    const ImportSlotBinding import_slots[] = {{kIatRva, cache_thunk_alt}};
    CHECK(bind_import_slots(arena, kImageBase, import_slots) == 1);
    uint64_t import_va = 0;
    CHECK(arena.read(kImageBase + kIatRva, &import_va, sizeof(import_va)));

    // Two VAs engineered to collide in the 256-slot L1 index ((va>>4)^(va>>12)^(va>>20)) & 255
    // (bit 28 differs, bits 4..27 match), testing L1 eviction -> L2 hit -> L1 promotion.
    constexpr uint64_t kL1CollideA = kCacheBase + 0x3000;
    constexpr uint64_t kL1CollideB = kCacheBase + 0x10003000ULL;
    static const LiftedFunctionEntry lifted_table[] = {
        {kL1CollideA, cache_fn_a},
        {kL1CollideB, cache_fn_b},
    };
    static const Pg6ShardDispatchFn shards[] = {cache_shard};
    constexpr uint64_t kShardA = kCacheBase + 0x20004000ULL;
    constexpr uint64_t kShardB = kCacheBase + 0x20004010ULL;
    static const Pg6ShardFunctionEntry shard_entries[] = {
        {kShardA, 0, 3},
        {kShardB, 0, 4},
    };
    CHECK(register_lifted_functions(lifted_table));
    CHECK(register_shard_table(shard_entries, 2, shards, 1));
    const uint64_t host_va = register_host_callable(cache_thunk, "o45_host");
    CHECK(host_va != 0);

    CHECK(set_dispatch_observer(counting_observer) == nullptr);
    t_observer_calls = 0;
    t_observer_last_target = 0;
    t_observer_last_rip = 0;

    // Repeated calls to lifted, shard, host callable, and bound import hit L1 and fire observer.
    uint64_t expected_observer_calls = 0;
    for (int i = 0; i < 8; ++i) {
        CHECK(dispatch(kL1CollideA) == 1);
        ++expected_observer_calls;
        CHECK(t_observer_calls == expected_observer_calls);
        CHECK(t_observer_last_target == kL1CollideA && t_observer_last_rip == kL1CollideA);

        CHECK(dispatch(kShardA) == 13);
        ++expected_observer_calls;
        CHECK(t_observer_calls == expected_observer_calls);
        CHECK(t_observer_last_target == kShardA && t_observer_last_rip == kShardA);

        CHECK(dispatch(host_va) == 100);
        ++expected_observer_calls;
        CHECK(t_observer_calls == expected_observer_calls);
        CHECK(t_observer_last_target == host_va && t_observer_last_rip == host_va);

        CHECK(dispatch(import_va) == 101);
        ++expected_observer_calls;
        CHECK(t_observer_calls == expected_observer_calls);
        CHECK(t_observer_last_target == import_va && t_observer_last_rip == import_va);
    }

    // Alternating L1-colliding targets: both resolve cleanly via L2 promotion and fire observer.
    for (int i = 0; i < 6; ++i) {
        CHECK(dispatch(kL1CollideA) == 1);
        ++expected_observer_calls;
        CHECK(dispatch(kL1CollideB) == 2);
        ++expected_observer_calls;
    }
    CHECK(t_observer_calls == expected_observer_calls);

    // Empty L1 slots (va == 0, kind == 0) must never falsely match target == 0 once L1 is warm.
    GuestFault fault{};
    CHECK(dispatch(0, &fault) == 0);
    ++expected_observer_calls;
    CHECK(static_cast<FaultKind>(fault.info.kind) == FaultKind::UnknownTarget);
    CHECK(fault.info.va == 0 && fault.info.detail == 0);
    CHECK(t_observer_calls == expected_observer_calls);

    // Exact invalidation on register_host_callable().
    const uint64_t gen_before_host = dispatch_cache_generation();
    const uint64_t host_va2 = register_host_callable(cache_thunk_alt, "o45_host_2");
    CHECK(host_va2 != 0 && dispatch_cache_generation() == gen_before_host + 1);
    CHECK(dispatch(host_va2) == 101);
    CHECK(dispatch(host_va) == 100);
    expected_observer_calls += 2;
    CHECK(t_observer_calls == expected_observer_calls);

    // Exact invalidation when a new lifted table shadows a warm L1 shard target.
    CHECK(dispatch(kShardB) == 14);
    CHECK(dispatch(kShardB) == 14);  // warm in L1
    expected_observer_calls += 2;
    const uint64_t gen_before_shadow = dispatch_cache_generation();
    static const LiftedFunctionEntry shadow_table[] = {{kShardB, cache_fn_c}};
    CHECK(register_lifted_functions(shadow_table));
    CHECK(dispatch_cache_generation() == gen_before_shadow + 1);
    CHECK(dispatch(kShardB) == 3);  // must NOT serve stale shard entry from L1
    ++expected_observer_calls;
    CHECK(t_observer_calls == expected_observer_calls);

    // Exact invalidation on set_dispatch_cache_enabled(false) and re-enable.
    const uint64_t gen_before_disable = dispatch_cache_generation();
    CHECK(set_dispatch_cache_enabled(false) == true);
    CHECK(dispatch_cache_generation() == gen_before_disable + 1);
    for (int i = 0; i < 4; ++i) {
        CHECK(dispatch(kL1CollideA) == 1);
        CHECK(dispatch(host_va) == 100);
        CHECK(dispatch(kShardA) == 13);
        expected_observer_calls += 3;
    }
    CHECK(t_observer_calls == expected_observer_calls);

    const uint64_t gen_before_enable = dispatch_cache_generation();
    CHECK(set_dispatch_cache_enabled(true) == false);
    CHECK(dispatch_cache_generation() == gen_before_enable + 1);
    for (int i = 0; i < 4; ++i) {
        CHECK(dispatch(kL1CollideA) == 1);
        CHECK(dispatch(host_va) == 100);
        expected_observer_calls += 2;
    }
    CHECK(t_observer_calls == expected_observer_calls);

    // Reset invalidates cached lifted, shard, and synthetic targets.
    CHECK(set_dispatch_observer(nullptr) == counting_observer);
    reset_guest_runtime();
    set_fault_handler(throwing_handler);
    CHECK(dispatch(kL1CollideA, &fault) == 0);
    CHECK(static_cast<FaultKind>(fault.info.kind) == FaultKind::UnknownTarget);
    CHECK(dispatch(kShardA, &fault) == 0);
    CHECK(static_cast<FaultKind>(fault.info.kind) == FaultKind::UnknownTarget);
    CHECK(dispatch(host_va, &fault) == 0);
    CHECK(static_cast<FaultKind>(fault.info.kind) == FaultKind::UnknownTarget);
    CHECK(dispatch(import_va, &fault) == 0);
    CHECK(static_cast<FaultKind>(fault.info.kind) == FaultKind::UnknownTarget);
    reset_guest_runtime();
}

// Dispatch filter: unwatched lifted targets skip the observer (counted, ticked every
// kDispatchTickBatch), synthetic and watched targets reach it; every dispatch lands in the ring
// with the return address at [rsp].
thread_local uint64_t t_tick_calls = 0;
thread_local uint64_t t_tick_dispatches = 0;

void counting_tick(GuestState*, uint64_t, uint32_t dispatches) {
    ++t_tick_calls;
    t_tick_dispatches += dispatches;
}

void test_dispatch_filter() {
    reset_guest_runtime();
    set_fault_handler(throwing_handler);
    static const LiftedFunctionEntry table[] = {{kCacheBase + 0x5000, cache_fn_a}, {kCacheBase + 0x6000, cache_fn_b}};
    CHECK(register_lifted_functions(table));
    const uint64_t host_va = register_host_callable(cache_thunk, "filter_host");
    CHECK(host_va != 0);

    static DispatchFilter filter;
    filter = DispatchFilter{};
    filter.tick = counting_tick;
    filter.add_watch(kCacheBase + 0x6000);
    CHECK(filter.watches(kCacheBase + 0x6000));
    CHECK(set_dispatch_observer(counting_observer) == nullptr);
    CHECK(set_dispatch_filter(&filter) == nullptr);
    restart_dispatch_entries(false);
    (void)take_untold_dispatches();
    t_observer_calls = 0;
    t_tick_calls = 0;
    t_tick_dispatches = 0;

    // The return address sits at [rsp] in host memory reached through the guest base.
    alignas(8) static uint64_t stack_slot = 0x1400010ABull;
    GuestState state{};
    state.gpr[GuestReg::Rsp] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&stack_slot)) - __playgta6_guest_base;
    state.gpr[GuestReg::Rcx] = 0x11;
    for (uint32_t i = 0; i < kDispatchTickBatch + 3; ++i) {
        g_indirect_call(&state, kCacheBase + 0x5000);
    }
    CHECK(t_observer_calls == 0);
    CHECK(t_tick_calls == 1 && t_tick_dispatches == kDispatchTickBatch);
    g_indirect_call(&state, kCacheBase + 0x6000);  // watched
    g_indirect_call(&state, host_va);              // synthetic
    CHECK(t_observer_calls == 2 && t_observer_last_target == host_va);
    CHECK(take_untold_dispatches() == 3);
    CHECK(take_untold_dispatches() == 0);

    DispatchEntry entries[kDispatchEntryRing];
    CHECK(recent_dispatch_entries(entries) == kDispatchEntryRing);
    CHECK(entries[kDispatchEntryRing - 1].target == host_va);
    CHECK(entries[kDispatchEntryRing - 2].target == kCacheBase + 0x6000);
    CHECK(entries[0].target == kCacheBase + 0x5000);
    CHECK(entries[0].return_address == 0x1400010ABull && entries[0].rcx == 0x11);
    restart_dispatch_entries(true);
    CHECK(recent_dispatch_entries(entries) == 1 && entries[0].target == host_va);

    // Without the filter the observer sees every dispatch again and the ring stays put.
    CHECK(set_dispatch_filter(nullptr) == &filter);
    g_indirect_call(&state, kCacheBase + 0x5000);
    CHECK(t_observer_calls == 3);
    CHECK(recent_dispatch_entries(entries) == 1);
    CHECK(set_dispatch_observer(nullptr) == counting_observer);
    reset_guest_runtime();
}

// Inline cache of lifted indirect call sites: the miss helper dispatches like
// __playgta6_indirect_call and points the site word at a write-once entry of the published table;
// the table is withdrawn while an unfiltered observer needs every call, and recording follows the
// filter.
void (*volatile g_indirect_call_ic)(GuestState*, uint64_t, uint64_t*) = __playgta6_indirect_call_ic;

const Pg6IcEntry* ic_entry(uint64_t word) {
    const Pg6IcTable* table = __playgta6_ic_table;
    if (table == nullptr || word == 0 || (word >> 32) != table->epoch) {
        return nullptr;
    }
    return &table->entries[static_cast<uint32_t>(word)];
}

// #2419: the boot's tables go in as one publish (published registries stay allocated for good), all or
// nothing; a single-table registration still publishes on its own.
void test_shard_tables_publish_once() {
    reset_guest_runtime();
    static const Pg6ShardDispatchFn shards[] = {cache_shard};
    static const Pg6ShardFunctionEntry first[] = {{kCacheBase + 0x9000, 0, 1}};
    static const Pg6ShardFunctionEntry second[] = {{kCacheBase + 0x9100, 0, 2}, {kCacheBase + 0x9200, 0, 3}};
    static const Pg6ShardFunctionEntry dup[] = {{kCacheBase + 0x9100, 0, 4}};
    auto table_of = [](const Pg6ShardFunctionEntry* entries, uint64_t count) {
        Pg6ShardDispatchTable t{};
        t.version = kPg6ShardDispatchVersion;
        t.shard_count = 1;
        t.entry_count = count;
        t.shards = shards;
        t.entries = entries;
        return t;
    };
    const Pg6ShardDispatchTable t1 = table_of(first, 1);
    const Pg6ShardDispatchTable t2 = table_of(second, 2);
    const Pg6ShardDispatchTable t3 = table_of(dup, 1);
    const Pg6ShardDispatchTable* both[] = {&t1, &t2};
    CHECK(register_shard_dispatch_tables(both));
    CHECK(shard_dispatch_registry_versions() == 1);
    CHECK(shard_dispatch_function_count() == 3);
    ResolvedShardTarget out{};
    CHECK(find_shard_dispatch_target(kCacheBase + 0x9000, out) && out.local_idx == 1);
    CHECK(find_shard_dispatch_target(kCacheBase + 0x9200, out) && out.local_idx == 3);

    // A failing batch publishes nothing and names the table.
    static const Pg6ShardFunctionEntry fresh[] = {{kCacheBase + 0x9300, 0, 5}};
    const Pg6ShardDispatchTable t4 = table_of(fresh, 1);
    const Pg6ShardDispatchTable* failing[] = {&t4, &t3};
    std::string error;
    size_t failed = 99;
    CHECK(!register_shard_dispatch_tables(failing, &error, &failed));
    CHECK(failed == 1 && !error.empty());
    CHECK(shard_dispatch_registry_versions() == 1);
    CHECK(!find_shard_dispatch_target(kCacheBase + 0x9300, out));

    CHECK(register_shard_dispatch_table(t4));
    CHECK(shard_dispatch_registry_versions() == 2);
    CHECK(find_shard_dispatch_target(kCacheBase + 0x9300, out) && out.local_idx == 5);
    CHECK(register_shard_dispatch_tables({}));
    CHECK(shard_dispatch_registry_versions() == 2);
    reset_guest_runtime();
    CHECK(shard_dispatch_registry_versions() == 0);
}

void test_indirect_call_ic() {
    reset_guest_runtime();
    set_fault_handler(throwing_handler);
    static const LiftedFunctionEntry table[] = {{kCacheBase + 0x7000, cache_fn_a}, {kCacheBase + 0x7100, cache_fn_b}};
    CHECK(register_lifted_functions(table));
    static const Pg6ShardDispatchFn shards[] = {cache_shard};
    static const Pg6ShardFunctionEntry shard_entries[] = {{kCacheBase + 0x8000, 0, 3}};
    CHECK(register_shard_table(shard_entries, 1, shards, 1));
    const uint64_t host_va = register_host_callable(cache_thunk, "ic_host");
    CHECK(host_va != 0);
    const uint64_t misses_before = indirect_call_ic_misses();

    // No observer: lifted and shard targets are cached, synthetic and unknown ones are not.
    // The filter below reads the return address at [rsp] through the guest base, so rsp must name
    // real memory: rsp == 0 faults whenever the process arena missed its identity placement.
    alignas(8) static uint64_t stack_slot = 0x1400010ABull;
    GuestState state{};
    state.gpr[GuestReg::Rsp] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&stack_slot)) - __playgta6_guest_base;
    uint64_t site_a = 0;
    uint64_t site_a2 = 0;
    uint64_t site_s = 0;
    uint64_t site_h = 0;
    uint64_t site_x = 0;
    g_indirect_call_ic(&state, kCacheBase + 0x7000, &site_a);
    CHECK(t_last_kind == 1 && state.rip == kCacheBase + 0x7000);
    CHECK(__playgta6_ic_table != nullptr && __playgta6_ic_table->record == 0);
    const Pg6IcEntry* a = ic_entry(site_a);
    CHECK(a != nullptr && a->va == kCacheBase + 0x7000 && a->kind == kPg6IcEntryLifted);
    CHECK(a != nullptr && a->fn == reinterpret_cast<void*>(&cache_fn_a));
    CHECK(state.dispatch_ring != nullptr);
    g_indirect_call_ic(&state, kCacheBase + 0x7000, &site_a2);
    CHECK(site_a2 == site_a);  // one entry per target
    g_indirect_call_ic(&state, kCacheBase + 0x8000, &site_s);
    CHECK(t_last_kind == 13);
    const Pg6IcEntry* s = ic_entry(site_s);
    CHECK(s != nullptr && s->kind == kPg6IcEntryShard && s->local_idx == 3);
    CHECK(s != nullptr && s->fn == reinterpret_cast<void*>(&cache_shard));
    g_indirect_call_ic(&state, host_va, &site_h);
    CHECK(t_last_kind == 100 && site_h == 0);
    GuestFault fault{};
    CHECK(expect_fault([&] { g_indirect_call_ic(&state, kCacheBase + 0x7008, &site_x); }, &fault));
    CHECK(static_cast<FaultKind>(fault.info.kind) == FaultKind::UnknownTarget && site_x == 0);
    CHECK(indirect_call_ic_entries() == 2);
    CHECK(indirect_call_ic_misses() - misses_before == 5);

    // A site moves to the latest target.
    g_indirect_call_ic(&state, kCacheBase + 0x7100, &site_a2);
    CHECK(t_last_kind == 2 && ic_entry(site_a2) != nullptr && ic_entry(site_a2)->va == kCacheBase + 0x7100);

    // A site repointed 16 times keeps its entry: other targets then just miss.
    uint64_t site_p = 0;
    g_indirect_call_ic(&state, kCacheBase + 0x7000, &site_p);  // the first fill is no repoint
    for (int i = 0; i < 16; ++i) {
        g_indirect_call_ic(&state, (i & 1) != 0 ? kCacheBase + 0x7000 : kCacheBase + 0x7100, &site_p);
    }
    CHECK(indirect_call_ic_capped_sites() == 1);
    CHECK(ic_entry(site_p) != nullptr && ic_entry(site_p)->va == kCacheBase + 0x7000);
    g_indirect_call_ic(&state, kCacheBase + 0x7100, &site_p);
    CHECK(t_last_kind == 2 && ic_entry(site_p) != nullptr && ic_entry(site_p)->va == kCacheBase + 0x7000);

    // An observer without a filter sees every call: no table; misses still dispatch.
    t_observer_calls = 0;
    CHECK(set_dispatch_observer(counting_observer) == nullptr);
    CHECK(__playgta6_ic_table == nullptr);
    uint64_t site_o = 0;
    g_indirect_call_ic(&state, kCacheBase + 0x7000, &site_o);
    CHECK(t_last_kind == 1 && t_observer_calls == 1 && site_o == 0);

    // Behind a filter, hits record: the old site words are stale (new epoch), watched targets are
    // never cached, and the tick hands over the batch the hits counted.
    static DispatchFilter filter;
    filter = DispatchFilter{};
    filter.tick = counting_tick;
    filter.add_watch(kCacheBase + 0x7100);
    CHECK(set_dispatch_filter(&filter) == nullptr);
    CHECK(__playgta6_ic_table != nullptr && __playgta6_ic_table->record == 1);
    CHECK(ic_entry(site_a) == nullptr);
    restart_dispatch_entries(false);
    (void)take_untold_dispatches();
    t_tick_calls = 0;
    t_tick_dispatches = 0;
    g_indirect_call_ic(&state, kCacheBase + 0x7000, &site_a);
    CHECK(ic_entry(site_a) != nullptr && ic_entry(site_a)->va == kCacheBase + 0x7000);
    uint64_t site_w = 0;
    g_indirect_call_ic(&state, kCacheBase + 0x7100, &site_w);
    CHECK(t_last_kind == 2 && site_w == 0);
    DispatchEntry entries[kDispatchEntryRing];
    CHECK(recent_dispatch_entries(entries) == 2 && entries[1].target == kCacheBase + 0x7100);
    auto* ring = static_cast<Pg6DispatchRing*>(state.dispatch_ring);
    CHECK(ring != nullptr && ring->count == 2);
    ring->untold = kDispatchTickBatch;  // as the lifted hit path leaves it
    __playgta6_ic_tick(&state, kCacheBase + 0x7000);
    CHECK(t_tick_calls == 1 && t_tick_dispatches == kDispatchTickBatch && ring->untold == 0);

    // Switching the dispatch cache or the inline cache off withdraws the table.
    CHECK(set_dispatch_cache_enabled(false));
    CHECK(__playgta6_ic_table == nullptr);
    CHECK(!set_dispatch_cache_enabled(true));
    CHECK(__playgta6_ic_table != nullptr);
    CHECK(set_indirect_call_ic_enabled(false));
    CHECK(__playgta6_ic_table == nullptr);
    CHECK(!set_indirect_call_ic_enabled(true));
    CHECK(__playgta6_ic_table != nullptr);

    CHECK(set_dispatch_filter(nullptr) == &filter);
    CHECK(set_dispatch_observer(nullptr) == counting_observer);
    reset_guest_runtime();
    CHECK(indirect_call_ic_entries() == 0);
    CHECK(indirect_call_ic_capped_sites() == 0);
}

void test_describe_synthetic_bounds_and_concurrency() {
    reset_guest_runtime();
    set_fault_handler(throwing_handler);
    set_dispatch_cache_enabled(true);

    // Out-of-range, sentinel, misaligned, and unbound synthetic addresses all return false.
    SyntheticTarget info{};
    const uint64_t invalid_vas[] = {
        0ULL,
        1ULL,
        kImageBase,
        kAdd6,
        kSyntheticBase - kSyntheticStride,
        kSyntheticBase - 1,
        kGuestReturnSentinel,
        kSyntheticBase + 1,
        kSyntheticBase + 4,
        kSyntheticBase + 8,
        kSyntheticBase + 15,
        kSyntheticBase + kSyntheticStride,  // nothing registered yet
        kSyntheticBase + kMaxSyntheticTargets * kSyntheticStride,
        kSyntheticBase + (kMaxSyntheticTargets + 1) * kSyntheticStride,
        UINT64_MAX,
        UINT64_MAX & ~uint64_t{0xF},
    };
    for (uint64_t va : invalid_vas) {
        CHECK(!describe_synthetic(va, &info));
        CHECK(!describe_synthetic(va, nullptr));
    }

    // Bind import slots and host callables; verify exact metadata and boundary behavior.
    VirtualMemoryArena arena;
    CHECK(arena.reserve(kImageBase, 0x10000, PageProtect::ReadWrite) == kImageBase);
    CHECK(arena.commit(kImageBase, 0x4000, PageProtect::ReadWrite));
    const ImportSlotBinding slots[] = {
        {kIatRva, cache_thunk},
        {kIatRva + 8, cache_thunk_alt},
    };
    CHECK(bind_import_slots(arena, kImageBase, slots) == 2);
    uint64_t imp0 = 0;
    uint64_t imp1 = 0;
    CHECK(arena.read(kImageBase + kIatRva, &imp0, sizeof(imp0)));
    CHECK(arena.read(kImageBase + kIatRva + 8, &imp1, sizeof(imp1)));

    const uint64_t host_named = register_host_callable(cache_thunk, "named_callable");
    const uint64_t host_unnamed = register_host_callable(cache_thunk_alt, nullptr);
    CHECK(host_named != 0 && host_unnamed != 0);

    CHECK(describe_synthetic(imp0, &info));
    CHECK(info.is_import && info.thunk == cache_thunk && info.image_base == kImageBase &&
          info.slot_rva == kIatRva && info.name == nullptr);
    CHECK(describe_synthetic(imp1, &info));
    CHECK(info.is_import && info.thunk == cache_thunk_alt && info.image_base == kImageBase &&
          info.slot_rva == kIatRva + 8 && info.name == nullptr);
    CHECK(describe_synthetic(host_named, &info));
    CHECK(!info.is_import && info.thunk == cache_thunk && info.image_base == 0 &&
          info.slot_rva == 0 && info.name != nullptr && std::strcmp(info.name, "named_callable") == 0);
    CHECK(describe_synthetic(host_unnamed, &info));
    CHECK(!info.is_import && info.thunk == cache_thunk_alt && info.name == nullptr);
    CHECK(describe_synthetic(host_unnamed, nullptr));

    // Misaligned offsets within bound slots and the next unbound slot return false.
    CHECK(!describe_synthetic(host_named + 1, &info));
    CHECK(!describe_synthetic(host_named + 8, &info));
    CHECK(!describe_synthetic(host_unnamed + kSyntheticStride, &info));

    // Multi-threaded concurrent indirect calls + describe_synthetic while synthetic storage
    // grows across the initial 4096-entry snapshot capacity boundary.
    static const LiftedFunctionEntry lifted[] = {{kCacheBase + 0x5000, cache_fn_a}};
    static const Pg6ShardDispatchFn shards[] = {cache_shard};
    static const Pg6ShardFunctionEntry shard_entries[] = {{kCacheBase + 0x5100, 0, 9}};
    CHECK(register_lifted_functions(lifted));
    CHECK(register_shard_table(shard_entries, 1, shards, 1));

    constexpr int kWorkers = 6;
    constexpr uint64_t kGrowRegistrations = 5200;  // crosses 4096 -> 8192 flat array growth
    std::atomic<bool> start{false};
    std::atomic<bool> stop{false};
    std::atomic<int> errors{0};
    std::atomic<uint64_t> published_max{host_unnamed};
    std::vector<std::thread> workers;
    for (int w = 0; w < kWorkers; ++w) {
        workers.emplace_back([&, w] {
            while (!start.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            uint64_t rng = 0x517CC1B727220A95ULL * static_cast<uint64_t>(w + 1);
            while (!stop.load(std::memory_order_acquire)) {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;

                // Hot indirect calls (lifted + shard + synthetic).
                if (dispatch(kCacheBase + 0x5000) != 1 || dispatch(kCacheBase + 0x5100) != 19 ||
                    dispatch(host_named) != 100 || dispatch(imp1) != 101) {
                    errors.fetch_add(1, std::memory_order_relaxed);
                }

                // Concurrent describe_synthetic on published, growing, and invalid addresses.
                const uint64_t max_va = published_max.load(std::memory_order_acquire);
                const uint64_t max_idx = (max_va - kSyntheticBase) / kSyntheticStride;
                const uint64_t probe_idx = 1 + (rng % (max_idx + 128));
                const uint64_t probe_va = kSyntheticBase + probe_idx * kSyntheticStride;
                SyntheticTarget t{};
                const bool found = describe_synthetic(probe_va, &t);
                if (probe_idx <= max_idx && !found) {
                    errors.fetch_add(1, std::memory_order_relaxed);
                }
                if (found) {
                    if (t.thunk == nullptr) {
                        errors.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (!t.is_import && probe_va > host_unnamed &&
                        (t.name == nullptr || std::strcmp(t.name, "grow_callable") != 0)) {
                        errors.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                if (describe_synthetic(probe_va + 4, &t) ||
                    describe_synthetic(kGuestReturnSentinel, &t) ||
                    describe_synthetic(kSyntheticBase + kMaxSyntheticTargets * kSyntheticStride, &t)) {
                    errors.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }

    start.store(true, std::memory_order_release);
    for (uint64_t i = 0; i < kGrowRegistrations; ++i) {
        const uint64_t va =
            register_host_callable((i & 1) == 0 ? cache_thunk : cache_thunk_alt, "grow_callable");
        CHECK(va != 0);
        published_max.store(va, std::memory_order_release);
        if (i == 2000) {
            set_dispatch_cache_enabled(false);
        } else if (i == 2100) {
            set_dispatch_cache_enabled(true);
        }
    }
    stop.store(true, std::memory_order_release);
    for (auto& worker : workers) {
        worker.join();
    }
    CHECK(errors.load() == 0);
    // Final entry past the 4096 growth boundary is immediately dispatchable and describable.
    const uint64_t final_va = published_max.load();
    CHECK(describe_synthetic(final_va, &info));
    CHECK(info.thunk == cache_thunk_alt && info.name != nullptr &&
          std::strcmp(info.name, "grow_callable") == 0);
    CHECK(dispatch(final_va) == 101);
    CHECK(!describe_synthetic(final_va + kSyntheticStride, &info));
    reset_guest_runtime();
}

VirtualMemoryArena* g_stack_args_arena = nullptr;
size_t g_stack_args_expected = 0;

void sum_many_args(GuestState* s) {
    uint64_t sum = 0;
    const uint32_t regs[4] = {GuestReg::Rcx, GuestReg::Rdx, GuestReg::R8, GuestReg::R9};
    for (size_t i = 0; i < g_stack_args_expected && i < 4; ++i) {
        sum += s->gpr[regs[i]];
    }
    const uint64_t rsp = s->gpr[GuestReg::Rsp];
    for (size_t i = 4; i < g_stack_args_expected; ++i) {
        uint64_t v = 0;
        CHECK(g_stack_args_arena->read(rsp + kGuestStackArgOffset + 8 * (i - 4), &v, sizeof(v)));
        sum += v;
    }
    s->gpr[GuestReg::Rax] = sum;
    s->gpr[GuestReg::Rsp] = rsp + 8;
}

void test_call_guest_inline_and_overflow_stack_args() {
    reset_guest_runtime();
    set_fault_handler(throwing_handler);
    VirtualMemoryArena arena;
    GuestThread th{};
    CHECK(create_guest_thread(arena, 64 * 1024, th));
    constexpr uint64_t kSumMany = kImageBase + 0x7700;
    static const LiftedFunctionEntry tbl[] = {{kSumMany, sum_many_args}};
    CHECK(register_lifted_functions(tbl));
    g_stack_args_arena = &arena;

    // Covers 0, 4 (register-only), 8, 20 (exact inline 16-stack-arg boundary), and 24 (heap fallback).
    for (size_t count : {size_t{0}, size_t{4}, size_t{8}, size_t{20}, size_t{24}}) {
        std::vector<uint64_t> args(count);
        uint64_t want = 0;
        for (size_t i = 0; i < count; ++i) {
            args[i] = 100 + i * 7;
            want += args[i];
        }
        g_stack_args_expected = count;
        const uint64_t rsp_before = th.state.gpr[GuestReg::Rsp];
        const uint64_t got = call_guest(arena, th.state, kSumMany, args);
        CHECK(got == want);
        CHECK(th.state.gpr[GuestReg::Rsp] == rsp_before);
    }
    g_stack_args_arena = nullptr;
    destroy_guest_thread(arena, th);
    reset_guest_runtime();
}

}  // namespace

int main() {
    test_registry_lookup();
    test_guest_thread_stack();
    test_call_chain_with_win64_args();
    test_import_binding_and_dispatch();
    test_host_callable_and_nested_callback();
    test_unknown_targets_fault();
    test_non_returning_helpers_fault();
    test_sentinel_and_stack_checks();
    test_fault_handler_install_and_format();
    test_c_abi_thread_and_call();
    test_bulk_registration();
    test_concurrent_dispatch();
    test_dispatch_cache_semantics();
    test_dispatch_cache_collisions();
    test_dispatch_cache_concurrent_invalidation();
    test_l1_dispatch_cache_and_observer();
    test_dispatch_filter();
    test_indirect_call_ic();
    test_shard_tables_publish_once();
    test_describe_synthetic_bounds_and_concurrency();
    test_call_guest_inline_and_overflow_stack_args();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_guest_runtime failed with %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("All playgta6_guest_runtime_tests passed.\n");
    return 0;
}
