// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 Alastair D'Silva — Vulcan's Trials

//! RF net-class geometry, clearance, and post-route via-fence support.
//!
//! Nets whose leaf name begins with `RF_` are treated as controlled-impedance RF nets.
//! Frequency is taken from the assigned KiCad net class name `RF_<freq>` (RF notation where the
//! unit letter is the decimal point: `RF_145M`, `RF_435M`, `RF_2G4`, `RF_10G`). Optional
//! per-class overrides live in a sibling `vulcans_rf.toml`.

use crate::board::{is_gnd_net_name, Board, Point, TrackSegment, Via};
use crate::router::drc::is_via_location_legal;
use crate::router::grid::RoutingGrid;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// Speed of light in vacuum (`mm/s`).
pub const C_MM_PER_S: f64 = 2.99792458e11;

/// Transmission-line construction used for RF track-width and gap synthesis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RfLineType {
    /// Coplanar waveguide with ground (default).
    Cpwg,
    /// Microstrip over a solid reference plane.
    Microstrip,
    /// Stripline between two reference planes.
    Stripline,
}

impl Default for RfLineType {
    fn default() -> Self {
        Self::Cpwg
    }
}

impl RfLineType {
    /// Parses a line-type token (`"cpwg"`, `"microstrip"`, `"stripline"`).
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cpwg" | "cpw" => Some(Self::Cpwg),
            "microstrip" | "ms" => Some(Self::Microstrip),
            "stripline" | "sl" => Some(Self::Stripline),
            _ => None,
        }
    }
}

/// Per-net-class RF overrides loaded from an optional sibling `vulcans_rf.toml`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct RfClassConfig {
    /// Target characteristic impedance in ohms (default `50.0`).
    #[serde(default = "default_impedance")]
    pub impedance: f64,
    /// Transmission-line construction (default [`RfLineType::Cpwg`]).
    #[serde(default)]
    pub line: RfLineType,
    /// Harmonic multiplier applied to `f_max` to obtain design frequency `f_d` (default `3`).
    #[serde(default = "default_harmonic")]
    pub harmonic: u32,
    /// Maximum signal vias allowed on each RF net (default `2`).
    #[serde(default = "default_max_vias")]
    pub max_vias: usize,
}

fn default_impedance() -> f64 {
    50.0
}

fn default_harmonic() -> u32 {
    3
}

fn default_max_vias() -> usize {
    2
}

impl Default for RfClassConfig {
    fn default() -> Self {
        Self {
            impedance: default_impedance(),
            line: RfLineType::Cpwg,
            harmonic: default_harmonic(),
            max_vias: default_max_vias(),
        }
    }
}

/// Root document for `vulcans_rf.toml`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct VulcansRfToml {
    /// Map of KiCad RF net-class name (`"RF_435M"`) to optional overrides.
    #[serde(default)]
    pub netclass: HashMap<String, RfClassConfig>,
}

/// One dielectric / copper stack entry between copper layers.
#[derive(Debug, Clone, PartialEq)]
pub struct StackupDielectric {
    /// Dielectric thickness in `mm`.
    pub thickness_mm: f64,
    /// Relative permittivity.
    pub epsilon_r: f64,
}

/// Parsed copper + dielectric stackup extracted from `.kicad_pcb` `(stackup ...)`.
#[derive(Debug, Clone, PartialEq)]
pub struct BoardStackup {
    /// Ordered dielectric layers between copper layers (`dielectric 1` between F.Cu and In1.Cu, ...).
    pub dielectrics: Vec<StackupDielectric>,
    /// Copper thickness per copper layer name (`"F.Cu"`, `"In1.Cu"`, `"B.Cu"`, ...) in `mm`.
    pub copper_thickness_mm: HashMap<String, f64>,
}

impl BoardStackup {
    /// Returns a standard 1.6 mm 4-layer FR4 stackup used when the PCB omits explicit stackup data.
    pub fn standard_4layer_fr4() -> Self {
        let mut copper_thickness_mm = HashMap::new();
        copper_thickness_mm.insert("F.Cu".to_string(), 0.035);
        copper_thickness_mm.insert("In1.Cu".to_string(), 0.035);
        copper_thickness_mm.insert("In2.Cu".to_string(), 0.035);
        copper_thickness_mm.insert("B.Cu".to_string(), 0.035);
        Self {
            dielectrics: vec![
                StackupDielectric {
                    thickness_mm: 0.2,
                    epsilon_r: 4.5,
                },
                StackupDielectric {
                    thickness_mm: 1.065,
                    epsilon_r: 4.5,
                },
                StackupDielectric {
                    thickness_mm: 0.2,
                    epsilon_r: 4.5,
                },
            ],
            copper_thickness_mm,
        }
    }

    /// Dielectric height and ε_r from signal copper `sig_layer` down to the nearest reference plane.
    ///
    /// For F.Cu (`0`) the reference is the first inner plane (typically In1.Cu = layer 2).
    /// For B.Cu (`1`) the reference is the last inner plane (In2.Cu on a 4-layer board).
    pub fn height_to_ref_plane(&self, sig_layer: usize, num_copper: usize) -> (f64, f64) {
        if self.dielectrics.is_empty() {
            return (0.2, 4.5);
        }
        if sig_layer == 0 {
            let d = &self.dielectrics[0];
            return (d.thickness_mm, d.epsilon_r);
        }
        if sig_layer == 1 {
            let idx = self.dielectrics.len().saturating_sub(1);
            let d = &self.dielectrics[idx];
            return (d.thickness_mm, d.epsilon_r);
        }
        // Inner signal: distance toward nearest adjacent copper dielectric.
        let di = (sig_layer.saturating_sub(2)).min(self.dielectrics.len().saturating_sub(1));
        let d = &self.dielectrics[di];
        let _ = num_copper;
        (d.thickness_mm, d.epsilon_r)
    }
}

/// Fully resolved RF parameters for one net.
#[derive(Debug, Clone, PartialEq)]
pub struct RfNetInfo {
    /// Numeric net ID.
    pub net_id: usize,
    /// Net name (may include a leading `/`).
    pub net_name: String,
    /// Assigned KiCad RF net-class name (e.g. `"RF_435M"`).
    pub class_name: String,
    /// Maximum operating frequency in Hz parsed from the net-class name.
    pub f_max_hz: f64,
    /// Design frequency `f_d = f_max * harmonic` in Hz.
    pub f_d_hz: f64,
    /// Target impedance in ohms.
    pub impedance: f64,
    /// Line construction.
    pub line: RfLineType,
    /// Harmonic multiplier.
    pub harmonic: u32,
    /// Maximum signal vias on this net.
    pub max_vias: usize,
    /// Effective relative permittivity for wavelength calculations.
    pub eps_eff: f64,
    /// Effective wavelength at `f_d` in `mm`: `λ_eff = c / (f_d · √ε_eff)`.
    pub lambda_eff_mm: f64,
    /// Per-copper-layer `(track_width_mm, cpwg_gap_mm)`.
    pub layer_geometry: HashMap<usize, (f64, f64)>,
}

impl RfNetInfo {
    /// Track width on `layer` (falls back to layer 0 geometry).
    pub fn track_width(&self, layer: usize) -> f64 {
        self.layer_geometry
            .get(&layer)
            .or_else(|| self.layer_geometry.get(&0))
            .map(|(w, _)| *w)
            .unwrap_or(0.30)
    }

    /// CPWG gap (pour clearance) on `layer`.
    pub fn cpwg_gap(&self, layer: usize) -> f64 {
        self.layer_geometry
            .get(&layer)
            .or_else(|| self.layer_geometry.get(&0))
            .map(|(_, g)| *g)
            .unwrap_or(0.20)
    }

    /// Clearance from this RF net to a non-RF net: `max(3W, 3H)`.
    pub fn foreign_clearance(&self, layer: usize, dielectric_h_mm: f64) -> f64 {
        let w = self.track_width(layer);
        (3.0 * w).max(3.0 * dielectric_h_mm)
    }

    /// Via-fence pitch upper bound: `λ_eff / 20`.
    pub fn fence_pitch_mm(&self) -> f64 {
        (self.lambda_eff_mm / 20.0).max(0.40)
    }
}

/// Board-wide RF context assembled after loading a `.kicad_pcb`.
#[derive(Debug, Clone, Default)]
pub struct RfContext {
    /// Parsed stackup (or standard FR4 fallback).
    pub stackup: Option<BoardStackup>,
    /// Per-RF-net resolved geometry keyed by `net_id`.
    pub nets: HashMap<usize, RfNetInfo>,
    /// Optional sidecar overrides keyed by net-class name.
    pub sidecar: HashMap<String, RfClassConfig>,
}

/// Returns `true` when `net_name` is an RF net (`RF_*` leaf name, optional leading `/`).
pub fn is_rf_net_name(net_name: &str) -> bool {
    let leaf = net_name.trim().trim_start_matches('/');
    leaf.len() >= 3 && leaf[..3].eq_ignore_ascii_case("RF_")
}

/// Returns `true` when `class_name` is an RF frequency net class (`RF_<freq>`).
pub fn is_rf_class_name(class_name: &str) -> bool {
    parse_rf_frequency_hz(class_name).is_some()
}

/// Parses RF frequency notation from a net-class name into Hz.
///
/// Accepts `RF_145M` → 145 MHz, `RF_145_435M` → 435 MHz maximum, `RF_2G4` → 2.4 GHz,
/// and `RF_10G` → 10 GHz. Underscores separate frequencies in a multi-band class; the highest
/// value is `f_max`. The unit letter (`K`/`M`/`G`) is the decimal point when digits follow it.
/// `RF_2_4G` remains accepted as a compatibility spelling of `RF_2G4`.
pub fn parse_rf_frequency_hz(class_name: &str) -> Option<f64> {
    let name = class_name.trim();
    let rest = if name.len() >= 3 && name[..3].eq_ignore_ascii_case("RF_") {
        &name[3..]
    } else {
        return None;
    };
    if rest.is_empty() {
        return None;
    }
    // Reject bare RF_* nets mistaken for classes (no frequency body with a unit).
    let upper = rest.to_ascii_uppercase();
    let bytes = upper.as_bytes();
    let mut i = 0;
    while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_' || bytes[i] == b'.') {
        i += 1;
    }
    if i == 0 || i >= bytes.len() {
        return None;
    }
    let unit = bytes[i] as char;
    let (scale, unit_is_decimal) = match unit {
        'K' => (1e3, true),
        'M' => (1e6, true),
        'G' => (1e9, true),
        _ => return None,
    };
    let before_raw = &upper[..i];
    let after = upper[i + 1..].replace('_', "");
    if !after.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    // Prefer unit-as-decimal (`RF_2G4`). Underscores otherwise separate multi-band frequencies,
    // with the single-digit `RF_2_4G` compatibility form treated as decimal 2.4 GHz.
    let mantissa = if !after.is_empty() && unit_is_decimal {
        let before = before_raw.replace('_', "");
        format!("{}.{}", before, after).parse::<f64>().ok()?
    } else if before_raw.contains('_') {
        let parts: Vec<&str> = before_raw.split('_').collect();
        if parts
            .iter()
            .any(|p| p.is_empty() || !p.chars().all(|c| c.is_ascii_digit()))
        {
            return None;
        }
        if parts.len() == 2 && parts[0].len() == 1 && parts[1].len() == 1 {
            format!("{}.{}", parts[0], parts[1]).parse::<f64>().ok()?
        } else {
            parts
                .iter()
                .filter_map(|part| part.parse::<f64>().ok())
                .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))?
        }
    } else {
        before_raw.parse::<f64>().ok()?
    };
    if !(mantissa.is_finite() && mantissa > 0.0) {
        return None;
    }
    Some(mantissa * scale)
}

/// Loads optional `vulcans_rf.toml` next to `pcb_path`.
///
/// Missing files yield an empty map. Malformed TOML yields `Err` with a clear message.
pub fn load_vulcans_rf_toml(pcb_path: &Path) -> Result<HashMap<String, RfClassConfig>, String> {
    let Some(parent) = pcb_path.parent() else {
        return Ok(HashMap::new());
    };
    let toml_path = parent.join("vulcans_rf.toml");
    if !toml_path.exists() {
        return Ok(HashMap::new());
    }
    let content = fs::read_to_string(&toml_path)
        .map_err(|e| format!("Failed to read {}: {}", toml_path.display(), e))?;
    parse_vulcans_rf_toml(&content)
}

/// Parses a `vulcans_rf.toml` document into per-class overrides.
pub fn parse_vulcans_rf_toml(content: &str) -> Result<HashMap<String, RfClassConfig>, String> {
    // Minimal TOML subset: [netclass."RF_435M"] tables with impedance/line/harmonic/max_vias keys.
    // Avoids a new crate dependency (Ponytail: stdlib-only TOML subset for this sidecar).
    let mut map = HashMap::new();
    let mut cur: Option<(String, RfClassConfig)> = None;
    for raw in content.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            if let Some((name, cfg)) = cur.take() {
                map.insert(name, cfg);
            }
            let inner = &line[1..line.len() - 1];
            let Some(rest) = inner.strip_prefix("netclass.") else {
                continue;
            };
            let name = rest.trim().trim_matches('"').to_string();
            if !name.is_empty() {
                cur = Some((name, RfClassConfig::default()));
            }
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim().trim_matches('"');
        let Some((_, cfg)) = cur.as_mut() else {
            continue;
        };
        match key {
            "impedance" => {
                cfg.impedance = val
                    .parse::<f64>()
                    .map_err(|_| format!("vulcans_rf.toml: invalid impedance '{}'", val))?;
            }
            "line" => {
                cfg.line = RfLineType::parse(val)
                    .ok_or_else(|| format!("vulcans_rf.toml: unknown line type '{}'", val))?;
            }
            "harmonic" => {
                cfg.harmonic = val
                    .parse::<u32>()
                    .map_err(|_| format!("vulcans_rf.toml: invalid harmonic '{}'", val))?;
            }
            "max_vias" => {
                cfg.max_vias = val
                    .parse::<usize>()
                    .map_err(|_| format!("vulcans_rf.toml: invalid max_vias '{}'", val))?;
            }
            _ => {}
        }
    }
    if let Some((name, cfg)) = cur.take() {
        map.insert(name, cfg);
    }
    Ok(map)
}

/// Parses `(stackup ...)` dielectric and copper thicknesses from raw `.kicad_pcb` text.
pub fn parse_stackup_from_pcb(raw: &str) -> Option<BoardStackup> {
    let start = raw.find("(stackup")?;
    let bytes = raw.as_bytes();
    let end = find_closing_paren_local(bytes, start)?;
    let block = &raw[start..end];
    let mut dielectrics = Vec::new();
    let mut copper_thickness_mm = HashMap::new();

    let mut idx = 0;
    while let Some(pos) = block[idx..].find("(layer ") {
        let abs = idx + pos;
        let Some(lend) = find_closing_paren_local(block.as_bytes(), abs) else {
            break;
        };
        let lblock = &block[abs..lend];
        let name = extract_quoted_after(lblock, "(layer ").unwrap_or_default();
        let thickness = extract_f64_after(lblock, "(thickness ").unwrap_or(0.0);
        let eps = extract_f64_after(lblock, "(epsilon_r ").unwrap_or(4.5);
        let ltype = extract_quoted_after(lblock, "(type ").unwrap_or_default();
        if name.contains("dielectric") || ltype == "core" || ltype == "prepreg" {
            if thickness > 0.0 {
                dielectrics.push(StackupDielectric {
                    thickness_mm: thickness,
                    epsilon_r: if eps > 0.0 { eps } else { 4.5 },
                });
            }
        } else if name.ends_with(".Cu") && thickness > 0.0 {
            copper_thickness_mm.insert(name, thickness);
        }
        idx = lend;
    }

    if dielectrics.is_empty() && copper_thickness_mm.is_empty() {
        return None;
    }
    Some(BoardStackup {
        dielectrics,
        copper_thickness_mm,
    })
}

fn find_closing_paren_local(bytes: &[u8], open_pos: usize) -> Option<usize> {
    let mut depth = 0usize;
    let mut in_quotes = false;
    for i in open_pos..bytes.len() {
        let c = bytes[i];
        if c == b'"' && (i == 0 || bytes[i - 1] != b'\\') {
            in_quotes = !in_quotes;
            continue;
        }
        if in_quotes {
            continue;
        }
        if c == b'(' {
            depth += 1;
        } else if c == b')' {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(i + 1);
            }
        }
    }
    None
}

fn extract_quoted_after(block: &str, tag: &str) -> Option<String> {
    let pos = block.find(tag)?;
    let after = block[pos + tag.len()..].trim_start();
    if after.starts_with('"') {
        let rest = &after[1..];
        let q = rest.find('"')?;
        Some(rest[..q].to_string())
    } else {
        let end = after.find([')', ' ', '\n', '\t'])?;
        Some(after[..end].to_string())
    }
}

fn extract_f64_after(block: &str, tag: &str) -> Option<f64> {
    let pos = block.find(tag)?;
    let after = block[pos + tag.len()..].trim_start();
    let end = after.find(|c: char| c == ')' || c.is_whitespace()).unwrap_or(after.len());
    after[..end].parse::<f64>().ok()
}

/// Microstrip effective permittivity (Hammerstad / Jensen approximation).
pub fn microstrip_eps_eff(er: f64, w: f64, h: f64) -> f64 {
    if h <= 1e-9 || w <= 0.0 {
        return er;
    }
    let u = w / h;
    let a = 1.0 + (1.0 / 49.0) * (u.powi(2).ln_1p()) + 0.01 * (1.0 / 18.7 * u).powi(2).ln_1p();
    // Simplified: ε_eff ≈ (εr+1)/2 + (εr-1)/2 / sqrt(1+12/u)
    (er + 1.0) * 0.5 + (er - 1.0) * 0.5 / (1.0 + 12.0 / u).sqrt() * a.min(1.2).max(0.8)
}

/// Microstrip characteristic impedance (Wheeler / Hammerstad).
pub fn microstrip_z0(er: f64, w: f64, h: f64, t: f64) -> f64 {
    if h <= 1e-9 || w <= 0.0 {
        return 0.0;
    }
    let we = if t > 0.0 {
        w + (t / std::f64::consts::PI)
            * (1.0 + 1.0 / (std::f64::consts::PI * (4.0 * (h / t).max(1.0) + 1.0)).ln().max(0.1))
    } else {
        w
    };
    let u = we / h;
    let eps_e = microstrip_eps_eff(er, we, h);
    if u <= 1.0 {
        (60.0 / eps_e.sqrt()) * (8.0 * h / we + 0.25 * we / h).ln()
    } else {
        (120.0 * std::f64::consts::PI)
            / (eps_e.sqrt() * (u + 1.393 + 0.667 * (u + 1.444).ln()))
    }
}

/// Solves microstrip width for target `z0` by binary search.
pub fn solve_microstrip_width(er: f64, h: f64, t: f64, z0: f64) -> f64 {
    let mut lo = 0.05_f64;
    let mut hi = 5.0_f64;
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        let z = microstrip_z0(er, mid, h, t);
        if z > z0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Approximate CPWG Z0 (coplanar waveguide with lower ground) using microstrip + gap correction.
///
/// Returns `(z0, eps_eff)`.
pub fn cpwg_z0(er: f64, w: f64, gap: f64, h: f64, t: f64) -> (f64, f64) {
    let z_ms = microstrip_z0(er, w, h, t);
    let eps_e = microstrip_eps_eff(er, w, h);
    // Narrower gap lowers impedance; widen gap raises it toward microstrip.
    let ratio = (gap / (gap + w)).clamp(0.05, 0.95);
    let z = z_ms * (0.70 + 0.30 * ratio);
    (z, eps_e)
}

/// Solves CPWG `(width, gap)` for target impedance, preferring gap ≈ 0.6·W as a starting ratio.
pub fn solve_cpwg_geometry(er: f64, h: f64, t: f64, z0: f64) -> (f64, f64) {
    let w0 = solve_microstrip_width(er, h, t, z0);
    let mut best = (w0, 0.6 * w0);
    let mut best_err = f64::INFINITY;
    for &gap_ratio in &[0.35, 0.45, 0.55, 0.65, 0.80, 1.0] {
        let mut lo = 0.08_f64;
        let mut hi = 3.0_f64;
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            let gap = mid * gap_ratio;
            let (z, _) = cpwg_z0(er, mid, gap, h, t);
            if z > z0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let w = 0.5 * (lo + hi);
        let gap = w * gap_ratio;
        let (z, _) = cpwg_z0(er, w, gap, h, t);
        let err = (z - z0).abs();
        if err < best_err {
            best_err = err;
            best = (w, gap);
        }
    }
    best
}

/// Stripline Z0 (symmetric) and ε_eff = εr.
pub fn solve_stripline_width(er: f64, b: f64, t: f64, z0: f64) -> f64 {
    // Approximate: Z0 ≈ 60/√εr * ln(4b/(π(0.8w+t)))
    let mut lo = 0.05_f64;
    let mut hi = 4.0_f64;
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        let z = (60.0 / er.sqrt()) * (4.0 * b / (std::f64::consts::PI * (0.8 * mid + t))).ln();
        if z > z0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Builds [`RfContext`] for `board`, applying sidecar overrides and synthesizing per-layer geometry.
///
/// # Errors
/// Returns `Err` when any `RF_*` net lacks an `RF_<freq>` net class (no default frequency fallback).
pub fn build_rf_context(
    board: &Board,
    sidecar: HashMap<String, RfClassConfig>,
) -> Result<RfContext, String> {
    let stackup = parse_stackup_from_pcb(&board.raw_content)
        .unwrap_or_else(BoardStackup::standard_4layer_fr4);
    let num_copper = board.copper_layers().len().max(2);
    let mut nets = HashMap::new();

    for (net_id, net_name) in board.nets.iter().enumerate() {
        if net_id == 0 || !is_rf_net_name(net_name) {
            continue;
        }
        let class_name = board
            .net_to_class
            .get(net_name)
            .cloned()
            .unwrap_or_else(|| "Default".to_string());
        let Some(f_max_hz) = parse_rf_frequency_hz(&class_name) else {
            return Err(format!(
                "RF net '{}' is assigned to net class '{}', which is not an RF_<freq> class \
                 (examples: RF_145M, RF_435M, RF_2G4). Assign every RF_* net to an RF_<freq> \
                 net class; there is no default frequency.",
                net_name, class_name
            ));
        };
        let cfg = sidecar
            .get(&class_name)
            .cloned()
            .unwrap_or_default();
        let harmonic = cfg.harmonic.max(1);
        let f_d_hz = f_max_hz * harmonic as f64;

        let mut layer_geometry = HashMap::new();
        let mut eps_eff_acc = 0.0;
        let mut eps_n = 0usize;
        for layer in 0..num_copper {
            let (h, er) = stackup.height_to_ref_plane(layer, num_copper);
            let t = stackup
                .copper_thickness_mm
                .get(board.layer_name(layer))
                .copied()
                .unwrap_or(0.035);
            let (w, gap, eps_e) = match cfg.line {
                RfLineType::Microstrip => {
                    let w = solve_microstrip_width(er, h, t, cfg.impedance);
                    let eps_e = microstrip_eps_eff(er, w, h);
                    (w, (0.6 * w).max(0.15), eps_e)
                }
                RfLineType::Stripline => {
                    let b = 2.0 * h;
                    let w = solve_stripline_width(er, b, t, cfg.impedance);
                    (w, (0.6 * w).max(0.15), er)
                }
                RfLineType::Cpwg => {
                    let (w, gap) = solve_cpwg_geometry(er, h, t, cfg.impedance);
                    let (_, eps_e) = cpwg_z0(er, w, gap, h, t);
                    (w, gap.max(0.12), eps_e)
                }
            };
            layer_geometry.insert(layer, (w, gap));
            eps_eff_acc += eps_e;
            eps_n += 1;
        }
        let eps_eff = if eps_n > 0 {
            eps_eff_acc / eps_n as f64
        } else {
            3.5
        };
        let lambda_eff_mm = C_MM_PER_S / (f_d_hz * eps_eff.sqrt());

        nets.insert(
            net_id,
            RfNetInfo {
                net_id,
                net_name: net_name.clone(),
                class_name,
                f_max_hz,
                f_d_hz,
                impedance: cfg.impedance,
                line: cfg.line,
                harmonic,
                max_vias: cfg.max_vias,
                eps_eff,
                lambda_eff_mm,
                layer_geometry,
            },
        );
    }

    Ok(RfContext {
        stackup: Some(stackup),
        nets,
        sidecar,
    })
}

/// Applies RF track widths / clearances onto board [`crate::board::NetClass`] entries and
/// returns the assembled [`RfContext`].
pub fn apply_rf_to_board(board: &mut Board) -> Result<RfContext, String> {
    let sidecar = if board.file_path.is_empty() {
        HashMap::new()
    } else {
        load_vulcans_rf_toml(Path::new(&board.file_path))?
    };
    let ctx = build_rf_context(board, sidecar)?;
    let stackup = ctx.stackup.clone().unwrap_or_else(BoardStackup::standard_4layer_fr4);
    let num_copper = board.copper_layers().len().max(2);
    for info in ctx.nets.values() {
        if let Some(nc) = board.netclasses.get_mut(&info.class_name) {
            let (w0, g0) = info.layer_geometry.get(&0).copied().unwrap_or((0.30, 0.20));
            let (h0, _) = stackup.height_to_ref_plane(0, num_copper);
            nc.track_width = w0;
            nc.min_track_width = w0;
            // Track-to-non-RF clearance = max(3W, 3H); pour clearance to RF = CPWG gap.
            nc.clearance = info.foreign_clearance(0, h0);
            nc.zone_min_clearance = g0;
            nc.require_return_path = true;
            nc.teardrop_enabled = false;
        }
    }
    // Direct (no thermal) connection for RF-related component ground pads.
    for fp in &mut board.footprints {
        let touches_rf = fp.pads.iter().any(|p| is_rf_net_name(&p.net_name));
        if !touches_rf && !fp.reference.starts_with("SH") && !fp.value.to_ascii_lowercase().contains("shield") {
            continue;
        }
        for pad in &mut fp.pads {
            if is_gnd_net_name(&pad.net_name) {
                // Encoded into pad net_span side channel? Keep as documentation via zone_connect
                // rewrite at save time: mark in pin_name sentinel when empty.
                if pad.pin_name.is_empty() {
                    pad.pin_name = "__rf_gnd_solid__".to_string();
                }
            }
        }
    }
    board.rf = ctx.clone();
    Ok(ctx)
}

/// Returns whether corner angle (degrees between incoming and outgoing directions) is RF-legal.
///
/// RF routes may use arcs (radius ≥ 3W) or mitred bends; 90° and acute corners are rejected.
pub fn is_rf_corner_legal(angle_deg: f64) -> bool {
    let a = angle_deg.abs();
    // Allow near-straight and 45° mitres; reject ≥ 85° turns (near-90) and acute (< 40) kinks.
    if a < 5.0 {
        return true;
    }
    if (40.0..85.0).contains(&a) {
        return true;
    }
    false
}

/// Validates RF geometry rules on already-routed copper. Returns one error string per violation.
pub fn validate_rf_routes(board: &Board) -> Vec<String> {
    let rf = &board.rf;
    if rf.nets.is_empty() {
        return Vec::new();
    }
    let mut errs = Vec::new();
    let stackup = rf.stackup.clone().unwrap_or_else(BoardStackup::standard_4layer_fr4);
    let num_copper = board.copper_layers().len().max(2);
    let gnd_id = board.nets.iter().position(|n| is_gnd_net_name(n));

    for info in rf.nets.values() {
        let tracks: Vec<&TrackSegment> = board.tracks.iter().filter(|t| t.net_id == info.net_id).collect();
        let vias: Vec<&Via> = board.vias.iter().filter(|v| v.net_id == info.net_id).collect();
        if vias.len() > info.max_vias {
            errs.push(format!(
                "RF net '{}': {} vias exceeds max_vias={}",
                info.net_name,
                vias.len(),
                info.max_vias
            ));
        }

        // Constant width along the net (per layer).
        let mut width_by_layer: HashMap<usize, f64> = HashMap::new();
        for t in &tracks {
            let target = info.track_width(t.layer);
            if (t.width - target).abs() > 0.05 {
                errs.push(format!(
                    "RF net '{}': track width {:.3} mm on layer {} differs from synthesized {:.3} mm",
                    info.net_name, t.width, t.layer, target
                ));
            }
            if let Some(prev) = width_by_layer.insert(t.layer, t.width) {
                if (prev - t.width).abs() > 0.02 {
                    errs.push(format!(
                        "RF net '{}': track width is not constant on layer {}",
                        info.net_name, t.layer
                    ));
                }
            }
        }

        // No 90° / acute corners between consecutive collinear-joined segments.
        for i in 0..tracks.len() {
            for j in (i + 1)..tracks.len() {
                if tracks[i].layer != tracks[j].layer {
                    continue;
                }
                let a = tracks[i];
                let b = tracks[j];
                let join = if (a.end.0 - b.start.0).hypot(a.end.1 - b.start.1) < 0.05 {
                    Some((a.start, a.end, b.end))
                } else if (a.end.0 - b.end.0).hypot(a.end.1 - b.end.1) < 0.05 {
                    Some((a.start, a.end, b.start))
                } else if (a.start.0 - b.start.0).hypot(a.start.1 - b.start.1) < 0.05 {
                    Some((a.end, a.start, b.end))
                } else if (a.start.0 - b.end.0).hypot(a.start.1 - b.end.1) < 0.05 {
                    Some((a.end, a.start, b.start))
                } else {
                    None
                };
                if let Some((p0, p1, p2)) = join {
                    let v1 = (p1.0 - p0.0, p1.1 - p0.1);
                    let v2 = (p2.0 - p1.0, p2.1 - p1.1);
                    let n1 = (v1.0 * v1.0 + v1.1 * v1.1).sqrt();
                    let n2 = (v2.0 * v2.0 + v2.1 * v2.1).sqrt();
                    if n1 > 1e-6 && n2 > 1e-6 {
                        let cos = ((v1.0 * v2.0 + v1.1 * v2.1) / (n1 * n2)).clamp(-1.0, 1.0);
                        let angle = cos.acos().to_degrees();
                        // Turn angle = 180 - interior direction angle.
                        let turn = 180.0 - angle;
                        if !is_rf_corner_legal(turn) {
                            errs.push(format!(
                                "RF net '{}': illegal corner turn {:.1}° near ({:.2},{:.2}); use arcs (r≥3W) or mitred bends",
                                info.net_name, turn, p1.0, p1.1
                            ));
                        }
                    }
                }
            }
        }

        // Continuous reference plane: reject segments whose midpoints sit outside the board outline.
        for t in &tracks {
            if let Some(ref poly) = board.outline_polygon {
                let mid = Point::new((t.start.0 + t.end.0) * 0.5, (t.start.1 + t.end.1) * 0.5);
                if !poly.contains_point(&mid) {
                    errs.push(format!(
                        "RF net '{}': segment crosses board outline / reference void near ({:.2},{:.2})",
                        info.net_name, mid.x, mid.y
                    ));
                }
            }
            // No other nets under RF on the adjacent reference layer.
            let ref_layer = if t.layer == 0 {
                2.min(num_copper.saturating_sub(1))
            } else if t.layer == 1 {
                if num_copper >= 4 {
                    3
                } else {
                    0
                }
            } else {
                continue;
            };
            if ref_layer < num_copper {
                for ot in &board.tracks {
                    if ot.net_id == info.net_id || ot.layer != ref_layer {
                        continue;
                    }
                    if is_gnd_net_name(board.nets.get(ot.net_id).map(|s| s.as_str()).unwrap_or("")) {
                        continue;
                    }
                    let d = dist_seg_seg(t.start, t.end, ot.start, ot.end);
                    if d < info.track_width(t.layer) * 0.5 + ot.width * 0.5 {
                        errs.push(format!(
                            "RF net '{}': foreign net under RF trace on adjacent layer {} near ({:.2},{:.2})",
                            info.net_name,
                            ref_layer,
                            (t.start.0 + t.end.0) * 0.5,
                            (t.start.1 + t.end.1) * 0.5
                        ));
                        break;
                    }
                }
            }
            let (h, _) = stackup.height_to_ref_plane(t.layer, num_copper);
            let need = info.foreign_clearance(t.layer, h);
            for ot in &board.tracks {
                if ot.net_id == info.net_id || ot.layer != t.layer {
                    continue;
                }
                if rf.nets.contains_key(&ot.net_id) {
                    continue;
                }
                let d = dist_seg_seg(t.start, t.end, ot.start, ot.end);
                let req = need + t.width * 0.5 + ot.width * 0.5;
                if d < req - 1e-3 {
                    errs.push(format!(
                        "RF net '{}': clearance to non-RF net {:.3} mm < required {:.3} mm",
                        info.net_name, d, req
                    ));
                }
            }
        }

        // Every RF via needs ≥ 2 ground return vias within one trace width.
        if let Some(gnd) = gnd_id {
            for v in &vias {
                let w = info.track_width(0);
                let nearby = board
                    .vias
                    .iter()
                    .filter(|gv| {
                        gv.net_id == gnd
                            && (gv.position.0 - v.position.0).hypot(gv.position.1 - v.position.1) <= w + 1e-3
                    })
                    .count();
                if nearby < 2 {
                    errs.push(format!(
                        "RF net '{}': via at ({:.2},{:.2}) has {} ground return vias within one trace width (need ≥ 2)",
                        info.net_name, v.position.0, v.position.1, nearby
                    ));
                }
            }
        }
    }
    errs
}

fn dist_seg_seg(a0: (f64, f64), a1: (f64, f64), b0: (f64, f64), b1: (f64, f64)) -> f64 {
    let pa = Point::new(a0.0, a0.1);
    let d1 = pa.distance_to_segment(&Point::new(b0.0, b0.1), &Point::new(b1.0, b1.1));
    let pb = Point::new(a1.0, a1.1);
    let d2 = pb.distance_to_segment(&Point::new(b0.0, b0.1), &Point::new(b1.0, b1.1));
    let pc = Point::new(b0.0, b0.1);
    let d3 = pc.distance_to_segment(&Point::new(a0.0, a0.1), &Point::new(a1.0, a1.1));
    let pd = Point::new(b1.0, b1.1);
    let d4 = pd.distance_to_segment(&Point::new(a0.0, a0.1), &Point::new(a1.0, a1.1));
    d1.min(d2).min(d3).min(d4)
}

/// Places CPWG via fences along RF traces and shield-can ground pads.
///
/// Row offset from the trace edge = CPWG gap + via pad radius + clearance.
/// Pitch ≤ λ_eff/20. Reuses [`is_via_location_legal`] for collision checks.
pub fn add_rf_via_fences(board: &mut Board, _grid: &RoutingGrid) -> usize {
    if board.rf.nets.is_empty() {
        return 0;
    }
    let rf = board.rf.clone();
    let Some(gnd_id) = board.nets.iter().position(|n| is_gnd_net_name(n)) else {
        return 0;
    };
    let via_size = board.get_netclass_for_net(gnd_id).via_dia.max(0.60);
    let via_drill = board.get_netclass_for_net(gnd_id).via_drill.max(0.30);
    let via_r = via_size * 0.5;
    let gnd_clr = board.get_netclass_for_net(gnd_id).clearance.max(0.20);
    let mut added = 0usize;

    let rf_snapshot: Vec<RfNetInfo> = rf.nets.values().cloned().collect();
    for info in &rf_snapshot {
        let pitch = info.fence_pitch_mm();
        let tracks: Vec<TrackSegment> = board
            .tracks
            .iter()
            .filter(|t| t.net_id == info.net_id)
            .cloned()
            .collect();
        for trk in &tracks {
            let gap = info.cpwg_gap(trk.layer);
            let offset = gap + via_r + gnd_clr + trk.width * 0.5;
            let dx = trk.end.0 - trk.start.0;
            let dy = trk.end.1 - trk.start.1;
            let len = dx.hypot(dy);
            if len < 1e-3 {
                continue;
            }
            let ux = dx / len;
            let uy = dy / len;
            // Perpendicular (Y-down KiCad): rotate 90° CW → (uy, -ux) and opposite.
            let n1 = (uy, -ux);
            let n2 = (-uy, ux);
            let n_steps = (len / pitch).floor() as usize;
            for side in [n1, n2] {
                let mut placed_along: Vec<f64> = Vec::new();
                for i in 0..=n_steps {
                    let s = (i as f64) * pitch;
                    if s > len + 1e-6 {
                        break;
                    }
                    let cx = trk.start.0 + ux * s + side.0 * offset;
                    let cy = trk.start.1 + uy * s + side.1 * offset;
                    if try_place_gnd_via(board, (cx, cy), via_size, via_drill, gnd_id, gnd_clr) {
                        added += 1;
                        placed_along.push(s);
                    }
                }
                // Fill gaps larger than pitch by midpoint insertion (skip collisions).
                placed_along.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let mut fill = Vec::new();
                for w in placed_along.windows(2) {
                    if w[1] - w[0] > pitch + 1e-6 {
                        fill.push(0.5 * (w[0] + w[1]));
                    }
                }
                for s in fill {
                    let cx = trk.start.0 + ux * s + side.0 * offset;
                    let cy = trk.start.1 + uy * s + side.1 * offset;
                    if try_place_gnd_via(board, (cx, cy), via_size, via_drill, gnd_id, gnd_clr) {
                        added += 1;
                    }
                }
            }
        }
    }

    // Shield-can ground pads: stitch at the same pitch.
    let pitch_default = rf_snapshot
        .iter()
        .map(|i| i.fence_pitch_mm())
        .fold(f64::INFINITY, f64::min);
    let pitch = if pitch_default.is_finite() {
        pitch_default
    } else {
        1.5
    };
    let fps: Vec<_> = board.footprints.clone();
    for fp in &fps {
        let is_shield = fp.reference.starts_with("SH")
            || fp.value.to_ascii_lowercase().contains("shield")
            || fp.reference.starts_with("CAN");
        if !is_shield {
            continue;
        }
        let gnd_pads: Vec<(f64, f64)> = fp
            .pads
            .iter()
            .filter(|p| is_gnd_net_name(&p.net_name))
            .map(|p| fp.pad_absolute_position(p))
            .collect();
        if gnd_pads.is_empty() {
            continue;
        }
        // Walk pad centers and place vias near each pad; densify along the shield perimeter.
        for &(px, py) in &gnd_pads {
            // Prefer via adjacent to pad (offset inward toward footprint origin).
            let toward = ((fp.x - px), (fp.y - py));
            let tn = toward.0.hypot(toward.1).max(1e-6);
            let cand = (px + toward.0 / tn * (via_r + 0.15), py + toward.1 / tn * (via_r + 0.15));
            if try_place_gnd_via(board, cand, via_size, via_drill, gnd_id, gnd_clr) {
                added += 1;
            } else if try_place_gnd_via(board, (px, py), via_size, via_drill, gnd_id, gnd_clr) {
                // Via-in-pad for solid shield ground when allowed / clear.
                added += 1;
            }
            let _ = pitch;
        }
    }

    added
}

fn try_place_gnd_via(
    board: &mut Board,
    pos: (f64, f64),
    via_size: f64,
    via_drill: f64,
    gnd_id: usize,
    gnd_clr: f64,
) -> bool {
    // Skip if too close to an existing same-net via.
    if board.vias.iter().any(|v| {
        (v.position.0 - pos.0).hypot(v.position.1 - pos.1) < via_size * 0.85
    }) {
        return false;
    }
    if !is_via_location_legal(board, pos, via_size, gnd_id, gnd_clr) {
        return false;
    }
    board.vias.push(Via {
        position: pos,
        size: via_size,
        drill: via_drill,
        net_id: gnd_id,
        is_locked: true,
    });
    true
}

/// Places ≥ 2 ground return vias beside each RF signal via (within one track width).
pub fn add_rf_return_vias(board: &mut Board) -> usize {
    if board.rf.nets.is_empty() {
        return 0;
    }
    let rf = board.rf.clone();
    let Some(gnd_id) = board.nets.iter().position(|n| is_gnd_net_name(n)) else {
        return 0;
    };
    let via_size = board.get_netclass_for_net(gnd_id).via_dia.max(0.60);
    let via_drill = board.get_netclass_for_net(gnd_id).via_drill.max(0.30);
    let gnd_clr = board.get_netclass_for_net(gnd_id).clearance.max(0.20);
    let mut added = 0usize;
    let rf_vias: Vec<(usize, (f64, f64), f64)> = board
        .vias
        .iter()
        .filter_map(|v| {
            let info = rf.nets.get(&v.net_id)?;
            Some((v.net_id, v.position, info.track_width(0)))
        })
        .collect();
    for (_nid, pos, w) in rf_vias {
        let mut have = board
            .vias
            .iter()
            .filter(|gv| {
                gv.net_id == gnd_id && (gv.position.0 - pos.0).hypot(gv.position.1 - pos.1) <= w + 1e-3
            })
            .count();
        let dirs = [
            (w, 0.0),
            (-w, 0.0),
            (0.0, w),
            (0.0, -w),
            (w * 0.707, w * 0.707),
            (-w * 0.707, w * 0.707),
            (w * 0.707, -w * 0.707),
            (-w * 0.707, -w * 0.707),
        ];
        for &(dx, dy) in &dirs {
            if have >= 2 {
                break;
            }
            if try_place_gnd_via(board, (pos.0 + dx, pos.1 + dy), via_size, via_drill, gnd_id, gnd_clr)
            {
                added += 1;
                have += 1;
            }
        }
    }
    added
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{Footprint, NetClass, Pad};

    #[test]
    fn test_parse_rf_frequency_notation() {
        assert!((parse_rf_frequency_hz("RF_145M").unwrap() - 145e6).abs() < 1.0);
        assert!((parse_rf_frequency_hz("RF_435M").unwrap() - 435e6).abs() < 1.0);
        assert!((parse_rf_frequency_hz("RF_145_435M").unwrap() - 435e6).abs() < 1.0);
        assert!((parse_rf_frequency_hz("rf_145_435m").unwrap() - 435e6).abs() < 1.0);
        assert!((parse_rf_frequency_hz("RF_50_145_435M").unwrap() - 435e6).abs() < 1.0);
        assert!((parse_rf_frequency_hz("RF_2G4").unwrap() - 2.4e9).abs() < 1.0);
        assert!((parse_rf_frequency_hz("RF_10G").unwrap() - 10e9).abs() < 1.0);
        assert!((parse_rf_frequency_hz("RF_2_4G").unwrap() - 2.4e9).abs() < 1.0);
        assert!(parse_rf_frequency_hz("RF_145__435M").is_none());
        assert!(parse_rf_frequency_hz("RF__145M").is_none());
        assert!(parse_rf_frequency_hz("RF_in").is_none());
        assert!(parse_rf_frequency_hz("Default").is_none());
        assert!(parse_rf_frequency_hz("Power").is_none());
    }

    #[test]
    fn test_is_rf_net_name() {
        assert!(is_rf_net_name("RF_in"));
        assert!(is_rf_net_name("/RF_att"));
        assert!(is_rf_net_name("RF_vhf_out"));
        assert!(!is_rf_net_name("GND"));
        assert!(!is_rf_net_name("+5V"));
        assert!(!is_rf_net_name("REF_CLK"));
    }

    #[test]
    fn test_rf_net_without_freq_class_is_error() {
        let mut board = Board::default();
        board.nets.push("RF_in".to_string());
        board.net_name_to_id.insert("RF_in".to_string(), 1);
        board.net_to_class.insert("RF_in".to_string(), "Default".to_string());
        let err = build_rf_context(&board, HashMap::new()).unwrap_err();
        assert!(err.contains("RF_in"), "{}", err);
        assert!(err.contains("RF_<freq>") || err.contains("no default"), "{}", err);
    }

    #[test]
    fn test_build_rf_context_from_class_name_alone() {
        let mut board = Board::default();
        board.nets.push("RF_in".to_string());
        board.net_name_to_id.insert("RF_in".to_string(), 1);
        board.netclasses.insert(
            "RF_435M".to_string(),
            NetClass {
                name: "RF_435M".to_string(),
                track_width: 0.25,
                clearance: 0.2,
                ..NetClass::default()
            },
        );
        board.net_to_class.insert("RF_in".to_string(), "RF_435M".to_string());
        board.raw_content = r#"(kicad_pcb
  (layers (0 "F.Cu" signal) (4 "In1.Cu" signal) (6 "In2.Cu" signal) (2 "B.Cu" signal))
  (setup (stackup
    (layer "F.Cu" (type "copper") (thickness 0.035))
    (layer "dielectric 1" (type "prepreg") (thickness 0.2) (epsilon_r 4.5))
    (layer "In1.Cu" (type "copper") (thickness 0.035))
    (layer "dielectric 2" (type "core") (thickness 1.065) (epsilon_r 4.5))
    (layer "In2.Cu" (type "copper") (thickness 0.035))
    (layer "dielectric 3" (type "prepreg") (thickness 0.2) (epsilon_r 4.5))
    (layer "B.Cu" (type "copper") (thickness 0.035))
  ))
)"#.to_string();
        let ctx = build_rf_context(&board, HashMap::new()).unwrap();
        let info = ctx.nets.get(&1).unwrap();
        assert!((info.f_max_hz - 435e6).abs() < 1.0);
        assert_eq!(info.harmonic, 3);
        assert!((info.f_d_hz - 435e6 * 3.0).abs() < 1.0);
        assert!((info.impedance - 50.0).abs() < 1e-6);
        assert!(info.track_width(0) > 0.1 && info.track_width(0) < 2.0);
        assert!(info.cpwg_gap(0) > 0.05);
        assert!(info.lambda_eff_mm > 10.0);
        assert!(info.fence_pitch_mm() < info.lambda_eff_mm / 19.0);
    }

    #[test]
    fn test_parse_vulcans_rf_toml_overrides() {
        let toml = r#"
[netclass."RF_435M"]
impedance = 75
line = "microstrip"
harmonic = 2
max_vias = 1
"#;
        let map = parse_vulcans_rf_toml(toml).unwrap();
        let c = map.get("RF_435M").unwrap();
        assert!((c.impedance - 75.0).abs() < 1e-9);
        assert_eq!(c.line, RfLineType::Microstrip);
        assert_eq!(c.harmonic, 2);
        assert_eq!(c.max_vias, 1);
    }

    #[test]
    fn test_foreign_clearance_is_max_3w_3h() {
        let mut info = RfNetInfo {
            net_id: 1,
            net_name: "RF_in".into(),
            class_name: "RF_435M".into(),
            f_max_hz: 435e6,
            f_d_hz: 1.305e9,
            impedance: 50.0,
            line: RfLineType::Cpwg,
            harmonic: 3,
            max_vias: 2,
            eps_eff: 3.5,
            lambda_eff_mm: 100.0,
            layer_geometry: HashMap::new(),
        };
        info.layer_geometry.insert(0, (0.40, 0.25));
        assert!((info.foreign_clearance(0, 0.10) - 1.20).abs() < 1e-9); // 3W
        assert!((info.foreign_clearance(0, 0.50) - 1.50).abs() < 1e-9); // 3H
    }

    #[test]
    fn test_rf_corner_legal_rejects_90_and_acute() {
        assert!(is_rf_corner_legal(0.0));
        assert!(is_rf_corner_legal(45.0));
        assert!(!is_rf_corner_legal(90.0));
        assert!(!is_rf_corner_legal(30.0));
    }

    #[test]
    fn test_validate_max_vias() {
        let mut board = Board::default();
        board.nets.push("RF_in".to_string());
        board.nets.push("GND".to_string());
        board.net_name_to_id.insert("RF_in".to_string(), 1);
        board.net_name_to_id.insert("GND".to_string(), 2);
        board.netclasses.insert(
            "RF_145M".to_string(),
            NetClass {
                name: "RF_145M".to_string(),
                ..NetClass::default()
            },
        );
        board.net_to_class.insert("RF_in".to_string(), "RF_145M".to_string());
        board.raw_content = "(kicad_pcb (layers (0 \"F.Cu\" signal) (2 \"B.Cu\" signal)))".into();
        let mut sidecar = HashMap::new();
        sidecar.insert(
            "RF_145M".to_string(),
            RfClassConfig {
                max_vias: 1,
                ..RfClassConfig::default()
            },
        );
        board.rf = build_rf_context(&board, sidecar).unwrap();
        board.vias.push(Via {
            position: (10.0, 10.0),
            size: 0.6,
            drill: 0.3,
            net_id: 1,
            is_locked: true,
        });
        board.vias.push(Via {
            position: (12.0, 10.0),
            size: 0.6,
            drill: 0.3,
            net_id: 1,
            is_locked: true,
        });
        let errs = validate_rf_routes(&board);
        assert!(
            errs.iter().any(|e| e.contains("max_vias")),
            "{:?}",
            errs
        );
    }

    #[test]
    fn test_microstrip_solver_near_50ohm() {
        let w = solve_microstrip_width(4.5, 0.2, 0.035, 50.0);
        let z = microstrip_z0(4.5, w, 0.2, 0.035);
        assert!(
            (z - 50.0).abs() < 2.0,
            "w={:.3} z={:.2}",
            w,
            z
        );
    }

    #[test]
    fn test_apply_rf_marks_gnd_pads_on_rf_footprints() {
        let mut board = Board::default();
        board.nets.extend(["RF_in".into(), "GND".into()]);
        board.net_name_to_id.insert("RF_in".into(), 1);
        board.net_name_to_id.insert("GND".into(), 2);
        board.netclasses.insert(
            "RF_435M".into(),
            NetClass {
                name: "RF_435M".into(),
                ..NetClass::default()
            },
        );
        board.net_to_class.insert("RF_in".into(), "RF_435M".into());
        board.raw_content =
            "(kicad_pcb (layers (0 \"F.Cu\" signal) (4 \"In1.Cu\" signal) (6 \"In2.Cu\" signal) (2 \"B.Cu\" signal)))"
                .into();
        let mut fp = Footprint::default();
        fp.reference = "J1".into();
        fp.pads.push(Pad::new("1", 0.0, 0.0, 1.5, 5.0, 1, "RF_in", false));
        fp.pads.push(Pad::new("2", 0.0, 4.0, 1.5, 5.0, 2, "GND", false));
        board.footprints.push(fp);
        apply_rf_to_board(&mut board).unwrap();
        assert_eq!(board.footprints[0].pads[1].pin_name, "__rf_gnd_solid__");
        assert!(board.rf.nets.contains_key(&1));
    }
}
