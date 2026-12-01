#include "guest/keymap.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string_view>

#include "os/data_root.h"
#include "os/game_input.h"
#include "os/window_hotkeys.h"

namespace playgta6::guest::keymap {

namespace button = playgta6::os::input_button;

namespace {

constexpr char ascii_lower(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c;
}

constexpr bool ascii_space(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

std::string_view trim_sv(std::string_view s) {
    size_t a = 0;
    size_t b = s.size();
    while (a < b && ascii_space(s[a])) ++a;
    while (b > a && ascii_space(s[b - 1])) --b;
    return s.substr(a, b - a);
}

// Lowercases ASCII `raw` into a fixed stack buffer; returns false if `raw` exceeds `N`.
template <size_t N>
bool lower_into(std::string_view raw, char (&buf)[N], std::string_view& out) {
    if (raw.size() > N) {
        return false;
    }
    for (size_t i = 0; i < raw.size(); ++i) {
        buf[i] = ascii_lower(raw[i]);
    }
    out = std::string_view(buf, raw.size());
    return true;
}

bool iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (ascii_lower(a[i]) != ascii_lower(b[i])) return false;
    }
    return true;
}

bool starts_with_icase(std::string_view s, std::string_view prefix) {
    return s.size() >= prefix.size() && iequals(s.substr(0, prefix.size()), prefix);
}

struct NamedKey {
    std::string_view name;
    int vk;
};

// Sorted alphabetically for O(log N) binary search. Virtual-key codes are the Windows values.
constexpr NamedKey kNamedKeys[] = {
    {"alt", 0x12},          {"backslash", 0xDC}, {"backspace", 0x08},    {"backtick", 0xC0},
    {"comma", 0xBC},        {"ctrl", 0x11},      {"delete", 0x2E},       {"down", 0x28},
    {"end", 0x23},          {"enter", 0x0D},     {"equals", 0xBB},       {"esc", 0x1B},
    {"escape", 0x1B},       {"home", 0x24},      {"insert", 0x2D},       {"lalt", 0xA4},
    {"lbracket", 0xDB},     {"lctrl", 0xA2},     {"left", 0x25},         {"lshift", 0xA0},
    {"minus", 0xBD},        {"mouse_left", 0x01},{"mouse_middle", 0x04}, {"mouse_right", 0x02},
    {"mouse_x1", 0x05},     {"mouse_x2", 0x06},  {"pagedown", 0x22},     {"pageup", 0x21},
    {"period", 0xBE},       {"quote", 0xDE},     {"ralt", 0xA5},         {"rbracket", 0xDD},
    {"rctrl", 0xA3},        {"return", 0x0D},    {"right", 0x27},        {"rshift", 0xA1},
    {"semicolon", 0xBA},    {"shift", 0x10},     {"slash", 0xBF},        {"space", 0x20},
    {"tab", 0x09},          {"up", 0x26},
};

template <typename T, size_t N>
constexpr bool is_sorted_by_name(const T (&arr)[N]) {
    for (size_t i = 1; i < N; ++i) {
        if (!(arr[i - 1].name < arr[i].name)) return false;
    }
    return true;
}
static_assert(is_sorted_by_name(kNamedKeys), "kNamedKeys must be strictly sorted by name");

bool key_from_name(std::string_view raw, int& vk) {
    char buf[32];
    std::string_view n;
    if (!lower_into(raw, buf, n)) {
        return false;
    }
    if (n.size() == 1) {
        if (n[0] >= 'a' && n[0] <= 'z') {
            vk = 'A' + (n[0] - 'a');
            return true;
        }
        if (n[0] >= '0' && n[0] <= '9') {
            vk = n[0];
            return true;
        }
        return false;
    }
    if (n[0] == 'f') {
        if (n.size() == 2 && n[1] >= '1' && n[1] <= '9') {
            vk = 0x70 + (n[1] - '1');
            return true;
        }
        if (n.size() == 3 && n[1] == '1' && n[2] >= '0' && n[2] <= '2') {
            vk = 0x70 + 9 + (n[2] - '0');
            return true;
        }
    }
    if (n.size() == 7 && n.substr(0, 6) == "numpad" && n[6] >= '0' && n[6] <= '9') {
        vk = 0x60 + (n[6] - '0');
        return true;
    }
    const auto* begin = std::begin(kNamedKeys);
    const auto* end = std::end(kNamedKeys);
    const auto* it = std::lower_bound(begin, end, n, [](const NamedKey& k, std::string_view v) { return k.name < v; });
    if (it != end && it->name == n) {
        vk = it->vk;
        return true;
    }
    return false;
}

struct NamedTarget {
    std::string_view name;
    Target t;
};
constexpr Target btn(uint32_t b) { return Target{b, Axis::None, 0.0f}; }
constexpr Target ax(Axis a, float sign) { return Target{0, a, sign}; }

// Sorted alphabetically for O(log N) binary search.
constexpr NamedTarget kTargets[] = {
    {"a", btn(button::kGamepadA)},
    {"b", btn(button::kGamepadB)},
    {"dpad_down", btn(button::kDPadDown)},
    {"dpad_left", btn(button::kDPadLeft)},
    {"dpad_right", btn(button::kDPadRight)},
    {"dpad_up", btn(button::kDPadUp)},
    {"l3", btn(button::kLeftStickPress)},
    {"lb", btn(button::kLeftBumper)},
    {"left_stick_down", ax(Axis::LeftY, -1.0f)},
    {"left_stick_left", ax(Axis::LeftX, -1.0f)},
    {"left_stick_right", ax(Axis::LeftX, 1.0f)},
    {"left_stick_up", ax(Axis::LeftY, 1.0f)},
    {"left_trigger", ax(Axis::LeftTrigger, 1.0f)},
    {"menu", btn(button::kMenu)},
    {"none", Target{}},
    {"r3", btn(button::kRightStickPress)},
    {"rb", btn(button::kRightBumper)},
    {"right_stick_down", ax(Axis::RightY, -1.0f)},
    {"right_stick_left", ax(Axis::RightX, -1.0f)},
    {"right_stick_right", ax(Axis::RightX, 1.0f)},
    {"right_stick_up", ax(Axis::RightY, 1.0f)},
    {"right_trigger", ax(Axis::RightTrigger, 1.0f)},
    {"view", btn(button::kView)},
    {"x", btn(button::kGamepadX)},
    {"y", btn(button::kGamepadY)},
};
static_assert(is_sorted_by_name(kTargets), "kTargets must be strictly sorted by name");

bool target_from_name(std::string_view raw, Target& t) {
    char buf[32];
    std::string_view n;
    if (!lower_into(raw, buf, n)) {
        return false;
    }
    const auto* begin = std::begin(kTargets);
    const auto* end = std::end(kTargets);
    const auto* it =
        std::lower_bound(begin, end, n, [](const NamedTarget& k, std::string_view v) { return k.name < v; });
    if (it != end && it->name == n) {
        t = it->t;
        return true;
    }
    return false;
}

struct DefaultEntry {
    const char* key;
    const char* target;
    Binding binding;
};

constexpr DefaultEntry kDefaults[] = {
    {"W", "left_stick_up", {'W', ax(Axis::LeftY, 1.0f)}},
    {"S", "left_stick_down", {'S', ax(Axis::LeftY, -1.0f)}},
    {"A", "left_stick_left", {'A', ax(Axis::LeftX, -1.0f)}},
    {"D", "left_stick_right", {'D', ax(Axis::LeftX, 1.0f)}},
    {"I", "right_stick_up", {'I', ax(Axis::RightY, 1.0f)}},
    {"K", "right_stick_down", {'K', ax(Axis::RightY, -1.0f)}},
    {"J", "right_stick_left", {'J', ax(Axis::RightX, -1.0f)}},
    {"L", "right_stick_right", {'L', ax(Axis::RightX, 1.0f)}},
    {"Up", "dpad_up", {0x26, btn(button::kDPadUp)}},
    {"Down", "dpad_down", {0x28, btn(button::kDPadDown)}},
    {"Left", "dpad_left", {0x25, btn(button::kDPadLeft)}},
    {"Right", "dpad_right", {0x27, btn(button::kDPadRight)}},
    {"Space", "a", {0x20, btn(button::kGamepadA)}},
    {"Enter", "a", {0x0D, btn(button::kGamepadA)}},
    {"Backspace", "b", {0x08, btn(button::kGamepadB)}},
    {"R", "x", {'R', btn(button::kGamepadX)}},
    {"F", "y", {'F', btn(button::kGamepadY)}},
    {"Q", "lb", {'Q', btn(button::kLeftBumper)}},
    {"E", "rb", {'E', btn(button::kRightBumper)}},
    {"Escape", "menu", {0x1B, btn(button::kMenu)}},
    {"Tab", "view", {0x09, btn(button::kView)}},
    {"Shift", "l3", {0x10, btn(button::kLeftStickPress)}},
    {"Ctrl", "r3", {0x11, btn(button::kRightStickPress)}},
    {"Z", "left_trigger", {'Z', ax(Axis::LeftTrigger, 1.0f)}},
    {"C", "right_trigger", {'C', ax(Axis::RightTrigger, 1.0f)}},
};

bool parse_bool(std::string_view v, bool& out) {
    char buf[8];
    std::string_view n;
    if (!lower_into(v, buf, n)) {
        return false;
    }
    if (n == "on" || n == "true" || n == "yes" || n == "1") {
        out = true;
        return true;
    }
    if (n == "off" || n == "false" || n == "no" || n == "0") {
        out = false;
        return true;
    }
    return false;
}

const playgta6::os::window_hotkeys::Info* find_hotkey_icase(std::string_view key) {
    for (const auto& h : playgta6::os::window_hotkeys::kTable) {
        if (iequals(key, h.name)) {
            return &h;
        }
    }
    return nullptr;
}

}  // namespace

Keymap default_keymap() {
    Keymap m;
    m.keys.reserve(std::size(kDefaults));
    for (const DefaultEntry& d : kDefaults) {
        m.keys.push_back(d.binding);
    }
    return m;
}

std::string default_keymap_text() {
    std::string s;
    s.reserve(2048);
    s.append(
        "# playgta6 native keymap (used by --host-input). Edit and restart.\n"
        "# Lines are \"Key = target\". This file is applied on top of the built-in table, so list only what you\n"
        "# change; \"Key = none\" unbinds a key. Comments start with # or ;.\n"
        "#\n"
        "# Keys: A-Z, 0-9, F1-F12, Numpad0-9, Up Down Left Right, Space Enter Backspace Tab Escape, Shift Ctrl Alt\n"
        "#       (LShift RShift LCtrl RCtrl LAlt RAlt), Insert Delete Home End PageUp PageDown, Comma Period Slash\n"
        "#       Semicolon Quote Minus Equals Backtick LBracket RBracket Backslash, Mouse_Left Mouse_Right\n"
        "#       Mouse_Middle Mouse_X1 Mouse_X2.\n"
        "# Targets: a b x y lb rb menu view l3 r3 dpad_up dpad_down dpad_left dpad_right, left_stick_up/down/left/right,\n"
        "#          right_stick_up/down/left/right, left_trigger right_trigger, none.\n"
        "# Each key can be bound once per file. Keys and mouse only act while the game window has focus.\n"
        "# [hotkeys] rebinds the live window's own keys (value: Key or Ctrl+Key); two actions cannot share a key,\n"
        "# and a plain hotkey cannot reuse a key bound in [keys].\n"
        "\n[keys]\n");
    for (const DefaultEntry& d : kDefaults) {
        s.append(d.key);
        s.append(" = ");
        s.append(d.target);
        s.push_back('\n');
    }
    s.append(
        "\n[mouse]\n"
        "# Real mouse movement drives the right stick. In the live window the cursor is captured (Raw Input,\n"
        "# hidden and confined to the window) while it has focus; release_key toggles the capture, a click\n"
        "# in the window re-captures. Focus loss and minimising release it too.\n"
        "look = off\n"
        "# Stick deflection per pixel moved per 8 ms poll (0.001 .. 10).\n"
        "sensitivity = 0.05\n"
        "invert_y = off\n"
        "# release_key is kept for old files; it is the same as [hotkeys] mouse_release.\n"
        "release_key = F8\n"
        "\n[hotkeys]\n");
    for (const auto& h : playgta6::os::window_hotkeys::kTable) {
        s.append("# ");
        s.append(h.help);
        s.push_back('\n');
        s.append(h.name);
        s.append(" = ");
        s.append(playgta6::os::window_hotkeys::chord_name(h.def));
        s.push_back('\n');
    }
    return s;
}

static std::string dup_key_hint(const playgta6::os::window_hotkeys::Table& t) {
    namespace wh = playgta6::os::window_hotkeys;
    for (size_t a = 0; a < wh::kCount; ++a)
        for (size_t b = a + 1; b < wh::kCount; ++b)
            if (t[a] == t[b]) return wh::chord_name(t[a]);
    return "";
}

bool parse_keymap(const std::string& text, Keymap& out, std::vector<std::string>& errors) {
    out = default_keymap();
    errors.clear();
    enum class Section { None, Keys, Mouse, Hotkeys } section = Section::None;
    // Flat O(1) LUTs indexed by Windows VK [0..255] (zero RB-tree / linear scan overhead).
    std::array<int, 256> seen{};
    std::array<int, 256> vk_to_idx{};
    vk_to_idx.fill(-1);
    for (size_t i = 0; i < out.keys.size(); ++i) {
        const int vk = out.keys[i].vk;
        if (vk >= 0 && vk < 256) {
            vk_to_idx[static_cast<size_t>(vk)] = static_cast<int>(i);
        }
    }

    int line_no = 0;
    size_t pos = 0;
    const std::string_view sv(text);
    auto err = [&](const std::string& m) { errors.push_back("line " + std::to_string(line_no) + ": " + m); };
    while (pos <= sv.size()) {
        size_t end = sv.find('\n', pos);
        if (end == std::string_view::npos) end = sv.size();
        std::string_view line = sv.substr(pos, end - pos);
        pos = end + 1;
        ++line_no;
        const size_t c = line.find_first_of("#;");
        if (c != std::string_view::npos) line = line.substr(0, c);
        line = trim_sv(line);
        if (line.empty()) continue;
        if (line.front() == '[') {
            const std::string_view inner =
                line.back() == ']' ? trim_sv(line.substr(1, line.size() - 2)) : std::string_view{};
            if (iequals(inner, "keys")) {
                section = Section::Keys;
            } else if (iequals(inner, "mouse")) {
                section = Section::Mouse;
            } else if (iequals(inner, "hotkeys")) {
                section = Section::Hotkeys;
            } else {
                err("unknown section '" + std::string(line) + "' (expected [keys], [mouse] or [hotkeys])");
                section = Section::None;
            }
            continue;
        }
        const size_t eq = line.find('=');
        if (eq == std::string_view::npos) {
            err("expected 'name = value', got '" + std::string(line) + "'");
            continue;
        }
        const std::string_view key = trim_sv(line.substr(0, eq));
        const std::string_view value = trim_sv(line.substr(eq + 1));
        if (key.empty() || value.empty()) {
            err("missing name or value in '" + std::string(line) + "'");
            continue;
        }
        if (section == Section::None) {
            err("'" + std::string(line) + "' is outside a [keys], [mouse] or [hotkeys] section");
            continue;
        }
        if (section == Section::Keys) {
            int vk = 0;
            Target t;
            if (!key_from_name(key, vk)) {
                err("unknown key '" + std::string(key) + "'");
                continue;
            }
            if (!target_from_name(value, t)) {
                err("unknown target '" + std::string(value) + "' for key " + std::string(key));
                continue;
            }
            if (vk >= 0 && vk < 256) {
                const size_t idx_vk = static_cast<size_t>(vk);
                if (seen[idx_vk] != 0) {
                    err("key '" + std::string(key) + "' is already bound on line " + std::to_string(seen[idx_vk]));
                    continue;
                }
                seen[idx_vk] = line_no;
                const int existing = vk_to_idx[idx_vk];
                if (existing >= 0) {
                    out.keys[static_cast<size_t>(existing)].target = t;
                } else {
                    vk_to_idx[idx_vk] = static_cast<int>(out.keys.size());
                    out.keys.push_back(Binding{vk, t});
                }
            }
        } else if (section == Section::Hotkeys) {
            namespace wh = playgta6::os::window_hotkeys;
            const wh::Info* info = find_hotkey_icase(key);
            if (!info) {
                std::string names;
                for (const auto& h : wh::kTable) names += std::string(names.empty() ? "" : ", ") + h.name;
                err("unknown hotkey '" + std::string(key) + "' (expected " + names + ")");
                continue;
            }
            std::string_view keyname = value;
            bool ctrl = false;
            if (starts_with_icase(keyname, "ctrl+")) {
                ctrl = true;
                keyname = trim_sv(keyname.substr(5));
            }
            int vk = 0;
            if (!key_from_name(keyname, vk)) {
                err("unknown key '" + std::string(value) + "' for hotkey " + std::string(key));
                continue;
            }
            out.hotkeys[static_cast<size_t>(info->action)] = wh::Chord{vk, ctrl};
        } else {
            if (iequals(key, "look") || iequals(key, "invert_y")) {
                const bool is_look = iequals(key, "look");
                bool b = false;
                if (!parse_bool(value, b)) {
                    err(std::string(is_look ? "look" : "invert_y") + " must be on or off, got '" +
                        std::string(value) + "'");
                    continue;
                }
                (is_look ? out.mouse_look : out.mouse_invert_y) = b;
            } else if (iequals(key, "sensitivity")) {
                char num_buf[64];
                if (value.size() >= sizeof(num_buf)) {
                    err("sensitivity must be a number from 0.001 to 10, got '" + std::string(value) + "'");
                    continue;
                }
                std::memcpy(num_buf, value.data(), value.size());
                num_buf[value.size()] = '\0';
                char* e = nullptr;
                const float f = std::strtof(num_buf, &e);
                if (e == num_buf || *e != '\0' || !(f >= 0.001f && f <= 10.0f)) {
                    err("sensitivity must be a number from 0.001 to 10, got '" + std::string(value) + "'");
                    continue;
                }
                out.mouse_sensitivity = f;
            } else if (iequals(key, "release_key")) {
                int vk = 0;
                if (!key_from_name(value, vk)) {
                    err("unknown key '" + std::string(value) + "' for release_key");
                    continue;
                }
                out.hotkeys[static_cast<size_t>(playgta6::os::window_hotkeys::Action::MouseRelease)] =
                    playgta6::os::window_hotkeys::Chord{vk, false};
            } else {
                err("unknown mouse setting '" + std::string(key) +
                    "' (expected look, sensitivity, invert_y, release_key)");
            }
        }
    }
    if (errors.empty()) {
        namespace wh = playgta6::os::window_hotkeys;
        const std::string dup = wh::find_duplicate(out.hotkeys);
        if (!dup.empty()) errors.push_back("[hotkeys]: " + dup + " (" + dup_key_hint(out.hotkeys) + ")");
        for (size_t i = 0; i < wh::kCount; ++i) {
            const wh::Chord& c = out.hotkeys[i];
            if (c.ctrl || c.vk < 0 || c.vk >= 256) continue;
            const int idx = vk_to_idx[static_cast<size_t>(c.vk)];
            if (idx >= 0 && !out.keys[static_cast<size_t>(idx)].target.none()) {
                errors.push_back(std::string("[hotkeys]: ") + wh::kTable[i].name + " uses " + wh::chord_name(c) +
                                 ", which is also bound in [keys]");
            }
        }
    }
    return errors.empty();
}

bool load_keymap(const std::string& explicit_path, Keymap& out, std::vector<std::string>& errors, std::string& used_path) {
    namespace fs = std::filesystem;
    errors.clear();
    fs::path path;
    bool create_default = false;
    if (!explicit_path.empty()) {
        path = explicit_path;
    } else if (const std::string root = playgta6::os::data_root_override(); !root.empty()) {
        path = fs::path(root) / "keymap.ini";
        create_default = true;
    } else {
        std::string local_buf;
#ifdef _MSC_VER
        char* raw_local = nullptr;
        size_t raw_len = 0;
        if (_dupenv_s(&raw_local, &raw_len, "LOCALAPPDATA") == 0 && raw_local != nullptr) {
            local_buf.assign(raw_local);
            std::free(raw_local);
        }
#else
        if (const char* raw_local = std::getenv("LOCALAPPDATA"); raw_local != nullptr) {
            local_buf.assign(raw_local);
        }
#endif
        if (local_buf.empty()) {
            out = default_keymap();  // no per-user location on this host: built-in table
            used_path.clear();
            return true;
        }
        path = fs::path(local_buf) / "playgta6" / "keymap.ini";
        create_default = true;
    }
    used_path = path.string();
    std::error_code ec;
    if (!fs::exists(path, ec)) {
        if (!create_default) {
            errors.push_back("keymap file not found: " + used_path);
            return false;
        }
        fs::create_directories(path.parent_path(), ec);
        std::ofstream f(path, std::ios::binary);
        if (f) {
            f << default_keymap_text();
        }  // best effort: a read-only profile just runs the defaults
        out = default_keymap();
        return true;
    }
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        errors.push_back("cannot read keymap file: " + used_path);
        return false;
    }
    const std::streamoff sz = in.tellg();
    std::string text;
    if (sz > 0) {
        text.resize(static_cast<size_t>(sz));
        in.seekg(0, std::ios::beg);
        in.read(text.data(), sz);
        text.resize(static_cast<size_t>(in.gcount()));
    }
    if (!parse_keymap(text, out, errors)) {
        for (std::string& e : errors) {
            e = used_path + ": " + e;
        }
        return false;
    }
    return true;
}

}  // namespace playgta6::guest::keymap
