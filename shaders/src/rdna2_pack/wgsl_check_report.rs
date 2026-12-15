//! Pack-time WGSL check report (ROADMAP S4): `--best-effort` packs record stages whose translation
//! or WGSL round-trip parse/validation failed in `summary.failures` and pack the rest, so a bad
//! translation would only show up as a missing shader (a black frame) in game. `pack-rdna2`
//! prints this report on stderr after every pack, and `--strict-wgsl` turns WGSL check failures
//! into a failing exit code.

use std::fmt::Write as _;

use crate::convert::ShaderStage;
use crate::rdna2_to_wgsl::RoundtripStats;

use super::types::Rdna2PackFailureSummary;

/// Per-shader lines printed before the report points at the `--json` summary for the rest.
pub const WGSL_CHECK_REPORT_MAX_LINES: usize = 25;

/// Why a stage was left out of a pack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum PackFailureClass {
    /// The final WGSL text did not parse again (`naga::front::wgsl`).
    WgslParse,
    /// Naga validation of the module or of the re-parsed WGSL failed.
    WgslValidation,
    /// Naga could not write WGSL for the module.
    WgslEmit,
    /// Any other translation, pairing, I/O or size failure.
    Other,
}

impl PackFailureClass {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WgslParse => "wgsl_parse",
            Self::WgslValidation => "wgsl_validation",
            Self::WgslEmit => "wgsl_emit",
            Self::Other => "other",
        }
    }

    /// `true` for the classes `--strict-wgsl` fails the pack on.
    pub const fn is_wgsl_check(self) -> bool {
        !matches!(self, Self::Other)
    }

    pub fn classify(reason: &str) -> Self {
        if reason.contains("Naga WGSL parse check failed") {
            Self::WgslParse
        } else if reason.contains("Naga WGSL validation failed")
            || reason.contains("did not pass Naga validation")
        {
            Self::WgslValidation
        } else if reason.contains("Naga WGSL emission failed") {
            Self::WgslEmit
        } else {
            Self::Other
        }
    }
}

/// Failure counts by class (in [`PackFailureClass`] order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WgslCheckCounts {
    pub wgsl_parse: usize,
    pub wgsl_validation: usize,
    pub wgsl_emit: usize,
    pub other: usize,
}

impl WgslCheckCounts {
    pub fn from_failures(failures: &[Rdna2PackFailureSummary]) -> Self {
        let mut counts = Self::default();
        for failure in failures {
            match PackFailureClass::classify(&failure.reason) {
                PackFailureClass::WgslParse => counts.wgsl_parse += 1,
                PackFailureClass::WgslValidation => counts.wgsl_validation += 1,
                PackFailureClass::WgslEmit => counts.wgsl_emit += 1,
                PackFailureClass::Other => counts.other += 1,
            }
        }
        counts
    }

    /// Stages that failed the WGSL check (parse, validation or emission).
    pub const fn wgsl_failures(&self) -> usize {
        self.wgsl_parse + self.wgsl_validation + self.wgsl_emit
    }
}

/// First line of a failure reason (Naga's diagnostics continue with source excerpts).
fn first_line(reason: &str) -> &str {
    let line = reason.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
    line.trim_end()
}

/// Render the stderr report: one `[wgsl-check]` summary line, the round-trip cost, and one line
/// per WGSL check failure (stage, code identity, first line of the error).
pub fn render_wgsl_check_report(
    failures: &[Rdna2PackFailureSummary],
    translated_ok: usize,
    roundtrip: RoundtripStats,
) -> String {
    let counts = WgslCheckCounts::from_failures(failures);
    let mut out = String::new();
    let _ = writeln!(
        out,
        "[wgsl-check] packed={translated_ok} wgsl_failures={} (parse={} validation={} emit={}) other_failures={}",
        counts.wgsl_failures(),
        counts.wgsl_parse,
        counts.wgsl_validation,
        counts.wgsl_emit,
        counts.other
    );
    if roundtrip.checks > 0 {
        let secs = roundtrip.nanos as f64 / 1e9;
        let _ = writeln!(
            out,
            "[wgsl-check] round-trip parse+validate: {} stage(s), {secs:.2} s total across threads ({:.2} ms/stage)",
            roundtrip.checks,
            secs * 1e3 / roundtrip.checks as f64
        );
    }
    let mut shown = 0usize;
    for failure in failures {
        let class = PackFailureClass::classify(&failure.reason);
        if !class.is_wgsl_check() {
            continue;
        }
        if shown == WGSL_CHECK_REPORT_MAX_LINES {
            let _ = writeln!(
                out,
                "[wgsl-check] ... {} more (see the `failures` list of the --json summary)",
                counts.wgsl_failures() - shown
            );
            break;
        }
        shown += 1;
        let stage = failure.stage.map(ShaderStage::as_str).unwrap_or("unknown");
        let id = failure
            .code_identity
            .map(|id| format!("0x{id:016x}"))
            .unwrap_or_else(|| "<unknown>".to_string());
        let _ = writeln!(
            out,
            "[wgsl-check] FAIL {} {stage} {id}: {}",
            class.as_str(),
            first_line(&failure.reason)
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn failure(reason: &str) -> Rdna2PackFailureSummary {
        Rdna2PackFailureSummary {
            code_identity: Some(0x1234),
            stage: Some(ShaderStage::Fragment),
            reason: reason.to_string(),
        }
    }

    #[test]
    fn classifies_translate_error_texts() {
        let cases = [
            ("RDNA2->WGSL translation failed: Naga WGSL parse check failed: error: x", PackFailureClass::WgslParse),
            ("RDNA2->WGSL translation failed: Naga WGSL validation failed: bad", PackFailureClass::WgslValidation),
            ("translated WGSL did not pass Naga validation", PackFailureClass::WgslValidation),
            ("RDNA2->WGSL translation failed: Naga WGSL emission failed: e", PackFailureClass::WgslEmit),
            ("vertex shader is missing output location 3", PackFailureClass::Other),
        ];
        for (reason, want) in cases {
            assert_eq!(PackFailureClass::classify(reason), want, "{reason}");
        }
    }

    #[test]
    fn report_counts_classes_and_lists_only_wgsl_failures() {
        let failures = vec![
            failure("RDNA2->WGSL translation failed: Naga WGSL parse check failed: error: expected ';'\n  ┌─ wgsl:3:1\n"),
            failure("RDNA2->WGSL translation failed: Naga WGSL validation failed: type mismatch"),
            failure("wgsl exceeds size limit"),
        ];
        let report = render_wgsl_check_report(&failures, 7, RoundtripStats { checks: 4, nanos: 2_000_000 });
        assert!(report.contains("packed=7 wgsl_failures=2 (parse=1 validation=1 emit=0) other_failures=1"), "{report}");
        assert!(report.contains("4 stage(s), 0.00 s total across threads (0.50 ms/stage)"), "{report}");
        assert!(report.contains("FAIL wgsl_parse fragment 0x0000000000001234: RDNA2->WGSL translation failed: Naga WGSL parse check failed: error: expected ';'\n"), "{report}");
        assert!(!report.contains("wgsl:3:1"), "only the first line of a diagnostic: {report}");
        assert!(!report.contains("size limit"), "{report}");
    }

    #[test]
    fn report_caps_per_shader_lines() {
        let failures: Vec<_> = (0..WGSL_CHECK_REPORT_MAX_LINES + 3)
            .map(|_| failure("Naga WGSL validation failed: x"))
            .collect();
        let report = render_wgsl_check_report(&failures, 0, RoundtripStats::default());
        assert_eq!(report.matches("[wgsl-check] FAIL").count(), WGSL_CHECK_REPORT_MAX_LINES);
        assert!(report.contains("... 3 more"), "{report}");
        assert!(!report.contains("round-trip"), "no timing line without checks: {report}");
    }
}
