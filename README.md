# 🔥 Vulcan's Trials (`vulcans-trials`)

**Vulkan GPU + Multithreaded CPU Auto-Placer & Auto-Router for KiCad**  
Published by **InfernoEmbedded** — Licensed under **GNU GPLv3 (`GPL-3.0-only`)**

---

<p align="center">
  <a href="https://www.youtube.com/watch?v=riDXxB78Nfg">
    <img src="https://img.youtube.com/vi/riDXxB78Nfg/maxresdefault.jpg" alt="Vulcan's Trials Auto-Placer and Auto-Router in Action" width="800">
  </a>
  <br>
  <em>▶️ <b>Watch Vulcan's Trials in Action:</b> Real-time 1080p Auto-Placement & Auto-Routing on the 4-layer P1P2ESP board (Click to play on YouTube)</em>
</p>

---

## Overview

**Vulcan's Trials** is a unified, hardware-accelerated PCB Auto-Placer and Auto-Router written in Rust for KiCad (`8.0` / `9.0` / `10.0`). It combines:

1. **Schematic-Aware Parallel Tempering Auto-Placer (`src/placer.rs`):**
   - Automatically parses sibling `.kicad_sch` files to extract functional circuit clusters (e.g., Buck Converter, Surge/ESD Front-End, Transceiver, MCU) and passive decoupling/bias affinities.
   - Enforces exact polygon courtyard clearances using Separating Axis Theorem (SAT) collision detection (`0` courtyard overlaps) while respecting locked components and off-board RF antenna overhang zones.
   - Minimizes ratsnest topological crossings and Euclidean Minimum Spanning Tree (MST) wirelength across all CPU cores using Parallel Tempering Simulated Annealing.

2. **Vulkan Compute + Negotiated-Congestion 3D Auto-Router (`src/vulkan.rs`, `src/router.rs`):**
   - Explicitly targets **Vulkan** (`wgpu::Backends::VULKAN`) with WGSL compute shaders (`DISTANCE_FIELD_WGSL`) to accelerate 2D obstacle Euclidean Distance Field transforms on the GPU.
   - Enforces bidirectional per-netclass clearance ($\max(\text{clearance}_A, \text{clearance}_B)$), project netclass track widths (Power, Differential Pairs, High-Speed Buses, Default), keepout zones, and fine-pitch SMD pad-to-via exclusions.
   - Generates deterministic staggered pin-escape stubs ($\Delta \ge 0.75\text{ mm}$) for fine-pitch QFN, BGA, and USB-C packages, plus automated ground-plane via stitching.
   - Supports dynamic component nudging (`NudgeEngine`) and multi-pass PathFinder negotiated-congestion rip-up and reroute.
   - Routes `RF_*` nets first using frequency-bearing `RF_<freq>` KiCad net classes, stackup-derived controlled-impedance geometry, locked RF copper, return vias, and automatic ground-via fences.

3. **Real-Time Interactive GUI (`src/gui.rs`):**
   - Live 2D PCB viewport with pan/zoom, layer toggles (`F.Cu`, `B.Cu`, Courtyards, Ratsnest, Vias, Keepouts, Reference Designators), and live trial progress.
   - Real-time **CPU Load %** (`/proc/stat`) and **Vulkan GPU Load %** (`VulkanEngine` compute duty cycle + `nvidia-smi` / DRM sysfs) gauges and sparkline histories.

---

## Quick Start

### 1. Build Release Binary & Run Self-Test
```bash
git clone https://github.com/InfernoEmbedded/vulcans-trials.git
cd vulcans-trials
cargo build --release
./target/release/vulcans-trials --self-test
```

### 2. Launch the Interactive GUI
```bash
./target/release/vulcans-trials --input /path/to/board.kicad_pcb --output /path/to/board_routed.kicad_pcb
```

### 3. Run in Headless CLI Mode
```bash
# Auto-route only
./target/release/vulcans-trials --headless --mode route \
  --input /path/to/board.kicad_pcb \
  --output /path/to/board_routed.kicad_pcb

# Full Trial (Auto-Place + Auto-Route)
./target/release/vulcans-trials --headless --mode both --duration 30 \
  --input /path/to/board.kicad_pcb \
  --output /path/to/board_vulcan.kicad_pcb
```

### 4. KiCad Action Plugin Installation

#### Option A: KiCad Plugin and Content Manager (PCM)
In KiCad (8.0, 9.0, or 10.0), open **Plugin and Content Manager → Settings (gear icon) → Add Repository** and add:
```
https://infernoembedded.github.io/vulcans-trials/repository.json
```
Then search for **Vulcan's Trials** and click **Install**.

#### Option B: Manual Plugin Symlink
Symlink `kicad_plugin` into your KiCad scripting plugins directory:
```bash
ln -s "$(pwd)/kicad_plugin" ~/.local/share/kicad/10.0/scripting/plugins/vulcans_trials
```

---

## RF Net Classes

Name RF nets with the `RF_` prefix, such as `RF_in`, `RF_att`, or `RF_out`, and assign each one to a frequency-bearing KiCad net class. RF notation uses the unit letter as the decimal point:

- `RF_145M` = 145 MHz
- `RF_445M` = 445 MHz
- `RF_145_435M` = multi-band 145/435 MHz, with 435 MHz used as `f_max`
- `RF_2G4` = 2.4 GHz
- `RF_10G` = 10 GHz

For multi-band names, underscores separate frequencies that share the trailing unit and the highest frequency becomes `f_max`. An `RF_*` net without an `RF_<freq>` class is rejected; Vulcan's Trials never guesses a fallback frequency. Track width and CPWG gap are synthesized per layer from the `.kicad_pcb` stackup and remain constant along each RF net. The design frequency is `f_max` multiplied by the configured harmonic, and the effective wavelength controls via-fence pitch.

An optional `vulcans_rf.toml` beside the PCB can override each RF class:

```toml
[netclass."RF_445M"]
impedance = 50
line = "cpwg"       # cpwg, microstrip, or stripline
harmonic = 3
max_vias = 2
```

RF routing enforces reference-plane continuity, non-RF clearance, adjacent-layer exclusion, mitred or curved bends, signal-via limits, nearby ground return vias, solid RF-component ground connections, and two-sided ground-via fences. If a rule cannot be met, the router reports the net and reason instead of weakening the rule.

The self-contained, placed, unrouted four-layer example in [`examples/rf_test_board/`](./examples/rf_test_board/) includes 445 MHz and 145 MHz paths, relay selection, a pi attenuator, a shielded low-pass filter, relay drivers, and project-local shield-can footprint and 3D models.

---

## End-to-End Tutorial & Sample Project
See [`TUTORIAL.md`](./TUTORIAL.md) for a complete walkthrough of designing a schematic with numbered functional clusters (`1. USB & UART BRIDGE`, `2. 3.3V LDO POWER`, `3. ESP32-C3 MCU`, `4. 1-WIRE SENSOR`) and schematic decoupling capacitor affinity, locking fixed edge components on the PCB (`J1`, `U3` with antenna overhang + keepout, `J2`), and auto-placing and auto-routing the board with Vulcan's Trials.

The full sample KiCad 10 project and matching ESPHome firmware configuration are located in [`examples/esphome_1wire_sensor/`](./examples/esphome_1wire_sensor/).

---

## Commercial Feature Comparison & Roadmap
See [`ROADMAP.md`](./ROADMAP.md) for the full feature comparison against commercial EDA autorouters (Cadence Allegro / Specctra, Altium ActiveRoute, Siemens Xpedition, Zuken CR-8000, Eremex TopoR) and the 6-phase development roadmap.

## License
This project is licensed under the **GNU General Public License v3.0 only** (`GPL-3.0-only`). See [`LICENSE`](./LICENSE) for full terms.
