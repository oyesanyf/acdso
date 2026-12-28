// ============================================================================
// ACDSO Native C++17 ROOT6 / MAT-MINERvA Multiplicity, E_nu & Target Harvester
// ============================================================================
// Harvests MINERvA Open Data / Playlist 1A ROOT6 AnaTuples directly using
// compiled ROOT6 C++ libraries (TChain, TTreeReader, TH1D, TH2D, TMatrixD)
// with zero PyROOT dependency. When compiled with -DHAVE_PLOTUTILS=1 against
// the MINERvA Analysis Toolkit (MAT / PlotUtils), also books native
// PlotUtils::MnvH1D / MnvH2D histograms with multi-universe systematic bands.
//
// Scientific & Physics Provenance Invariants:
//   1. GENIE 2.12 Base-Model Verification:
//      Reconstructs E_nu_reco = E_mu + E_recoil (matching CVUniverse.h) and
//      standard Data/MC cross-check kinematics (vtx x/y/z, p_||, theta_mu,
//      Q^2, q_3, E_recoil, tdead) on both DATA and MC. On MC ONLY (when real
//      truth branches mc_incomingE, mc_intType, mc_targetZ exist), harvests
//      true E_nu, E_nu migration, GENIE 2.12 interaction channels (QE=1,
//      RES=2, DIS=3, COH=4, 2p2h=8), mc_targetZ breakdown, Truth-tree
//      efficiency denominator, target bleed-through (reco_region x true_region),
//      and real 24x24 (N_p, p_T) response matrix. Sets
//      "genie_base_mc_present": false on DATA-only files (never fabricates MC).
//   2. Explicit Nuclear-Target Separation (synchronized 1:1 with targets.py):
//      Separates the downstream CH scintillator tracker (5980 <= z <= 8422 mm,
//      Modules 27-79, apothem <= 850 mm — default --region tracker_ch for
//      multiplicity) from MINERvA's upstream passive nuclear targets (Targets
//      1-5 Fe/Pb/C with 25 mm transverse seam buffers, WaterTarget, and
//      disjoint PlasticSideband_US / PlasticSideband_DS CH scintillator planes,
//      while preserving "PlasticSideband_US_DS" aggregate compatibility).
//   3. Fail-Closed Blinding Invariant:
//      Data multiplicity yields (N_p, N_ch) and 24-cell reco spectra are NEVER
//      filled on DATA unless BOTH --unblind-multiplicity AND --gates-verified
//      are explicitly supplied on the command line.
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "TBranch.h"
#include "TChain.h"
#include "TFile.h"
#include "TH1D.h"
#include "TH2D.h"
#include "TMatrixD.h"
#include "TROOT.h"
#include "TTree.h"
#include "TTreeReader.h"
#include "TTreeReaderArray.h"
#include "TTreeReaderValue.h"

#ifdef HAVE_PLOTUTILS
#include "PlotUtils/MnvH1D.h"
#include "PlotUtils/MnvH2D.h"
#endif

namespace {

// Official MINERvA-101-Cross-Section constants (event/CVUniverse.h & runEventLoop.cpp)
constexpr double kMNucleonGeV    = 0.9389187;
constexpr double kMProtonGeV     = 0.938272013;
constexpr double kMMuonGeV       = 0.1056583755;
constexpr double kProtonMinKeGeV = 0.125;  // 125 MeV provisional proton KE threshold
constexpr double kMinZmm         = 5980.0;
constexpr double kMaxZmm         = 8422.0;
constexpr double kApothemMm      = 850.0;
constexpr double kSeamBufMm      = 25.0;   // Dead-zone buffer around passive Fe/Pb/C target seams
constexpr double kSeamOffsetMm   = 205.0;  // Target 1/2/5 seam offset along 150/30 deg axis
constexpr double kMaxThetaDeg    = 20.0;
constexpr double kMinPzGeV       = 1.5;
constexpr double kMaxPzGeV       = 60.0;
constexpr double kNumiBeamTiltRad = 0.05887;
constexpr double kBlindMinDeg    = 70.0;
constexpr double kBlindMaxDeg    = 110.0;
constexpr double kRadToDeg       = 180.0 / 3.14159265358979323846;

inline void rotate_detector_to_beam(double px_d, double py_d, double pz_d,
                                    double& px_b, double& py_b, double& pz_b) {
    const double c = std::cos(kNumiBeamTiltRad);
    const double s = std::sin(kNumiBeamTiltRad);
    px_b = px_d;
    py_b = c * py_d + s * pz_d;
    pz_b = -s * py_d + c * pz_d;
}

// Joint 4x6 = 24-cell multiplicity x p_T grid (GeV/c)
constexpr int kNMultBins = 4;  // N = 0, 1, 2, >=3
constexpr int kNPtBins   = 6;
constexpr int kNCells    = kNMultBins * kNPtBins;
constexpr std::array<double, kNPtBins + 1> kPtEdges = {
    0.0, 0.25, 0.40, 0.55, 0.85, 1.25, 2.50
};

// Standard ME neutrino energy E_nu cross-check grid (GeV) for Data vs GENIE 2.12 validation
constexpr int kNEnuBins = 12;
constexpr std::array<double, kNEnuBins + 1> kEnuEdges = {
    0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0, 20.0, 50.0
};

// Recoil energy E_recoil spectrum (GeV)
constexpr int kNRecoilBins = 12;
constexpr std::array<double, kNRecoilBins + 1> kRecoilEdges = {
    0.0, 0.25, 0.50, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 10.0
};

// MINERvA detector longitudinal & transverse target regions (synchronized with targets.py)
enum class DetectorRegion : int {
    TrackerCH = 0,          // Modules 27-79 active plastic scintillator (5980..8422 mm)
    Target1_Fe,             // Target 1 (4450..4520 mm) Fe sector (u150 <= 180 mm)
    Target1_Pb,             // Target 1 (4450..4520 mm) Pb sector (u150 >= 230 mm)
    Target2_Fe,             // Target 2 (4670..4740 mm) Fe sector (u30 <= 180 mm)
    Target2_Pb,             // Target 2 (4670..4740 mm) Pb sector (u30 >= 230 mm)
    Target3_C,              // Target 3 (4890..4990 mm) C sector (u60 >= +25 mm)
    Target3_Fe,             // Target 3 (4890..4990 mm) Fe sector (u60 <= -25 mm, x <= -25 mm)
    Target3_Pb,             // Target 3 (4890..4990 mm) Pb sector (u60 <= -25 mm, x >= +25 mm)
    WaterTarget,            // Passive H2O target (5170..5420 mm)
    Target4_Pb,             // Target 4 (5610..5680 mm) pure Pb
    Target5_Fe,             // Target 5 (5745..5815 mm) Fe sector (u150 <= 180 mm)
    Target5_Pb,             // Target 5 (5745..5815 mm) Pb sector (u150 >= 230 mm)
    PlasticSideband_US,     // Upstream active CH scintillator sideband planes
    PlasticSideband_DS,     // Downstream active CH scintillator sideband planes
    OutOfFiducial,          // Outside apothem, seam dead-zone, or outside z range
    kCount,
    PlasticSideband_US_DS = PlasticSideband_US  // Compatibility alias for aggregate US+DS reporting
};

constexpr int kNRegions = static_cast<int>(DetectorRegion::kCount);
const std::array<const char*, kNRegions> kRegionNames = {
    "Tracker_CH",
    "Target1_Fe",
    "Target1_Pb",
    "Target2_Fe",
    "Target2_Pb",
    "Target3_C",
    "Target3_Fe",
    "Target3_Pb",
    "WaterTarget_H2O",
    "Target4_Pb",
    "Target5_Fe",
    "Target5_Pb",
    "PlasticSideband_US",
    "PlasticSideband_DS",
    "OutOfFiducial"
};

// Disjoint US / DS active CH plastic sideband Z windows matching targets.py
constexpr std::array<std::pair<double, double>, 6> kPlasticSidebandUSWindows = {{
    {4300.0, 4450.0},
    {4595.0, 4670.0},
    {4815.0, 4890.0},
    {5080.0, 5170.0},
    {5515.0, 5610.0},
    {5712.5, 5745.0}
}};

constexpr std::array<std::pair<double, double>, 6> kPlasticSidebandDSWindows = {{
    {4520.0, 4595.0},
    {4740.0, 4815.0},
    {4990.0, 5080.0},
    {5420.0, 5515.0},
    {5680.0, 5712.5},
    {5815.0, 5980.0}
}};

double hex_apothem_mm(double vx, double vy) {
    const double s3 = std::sqrt(3.0) * 0.5;
    return std::max({std::abs(vx), std::abs(0.5 * vx + s3 * vy), std::abs(0.5 * vx - s3 * vy)});
}

// Explicit MINERvA detector-region and passive nuclear-target classifier.
// Synchronized 1:1 with src/acdso/physics/targets.py.
DetectorRegion classify_detector_region(double vx, double vy, double vz) {
    if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz)) {
        return DetectorRegion::OutOfFiducial;
    }
    if (hex_apothem_mm(vx, vy) > kApothemMm) {
        return DetectorRegion::OutOfFiducial;
    }
    // 1. Downstream active CH scintillator tracker (Multiplicity fiducial volume)
    if (vz >= kMinZmm && vz <= kMaxZmm) {
        return DetectorRegion::TrackerCH;
    }
    // 2. Upstream passive nuclear-target region (z ~ 4300..5980 mm)
    const double s3 = std::sqrt(3.0) * 0.5;
    const double u150 = -s3 * vx + 0.5 * vy;
    const double u30  =  s3 * vx + 0.5 * vy;
    const double u60  = 0.5 * vx +  s3 * vy;
    // Target 1 (~4481 mm): Fe/Pb split along -sqrt(3)/2*x + 0.5*y = 205 mm with 25 mm buffer
    if (vz >= 4450.0 && vz <= 4520.0) {
        if (std::abs(u150 - kSeamOffsetMm) < kSeamBufMm) return DetectorRegion::OutOfFiducial;
        return (u150 > kSeamOffsetMm) ? DetectorRegion::Target1_Pb : DetectorRegion::Target1_Fe;
    }
    // Target 2 (~4702 mm): Fe/Pb split along +sqrt(3)/2*x + 0.5*y = 205 mm with 25 mm buffer
    if (vz >= 4670.0 && vz <= 4740.0) {
        if (std::abs(u30 - kSeamOffsetMm) < kSeamBufMm) return DetectorRegion::OutOfFiducial;
        return (u30 > kSeamOffsetMm) ? DetectorRegion::Target2_Pb : DetectorRegion::Target2_Fe;
    }
    // Target 3 (~4923..4990 mm): 3-sector 1/2 C (u60 >= 25), 1/3 Fe (u60 <= -25, x <= -25), 1/6 Pb (u60 <= -25, x >= 25)
    if (vz >= 4890.0 && vz <= 4990.0) {
        if (std::abs(u60) < kSeamBufMm) return DetectorRegion::OutOfFiducial;
        if (u60 > 0.0) return DetectorRegion::Target3_C;
        if (std::abs(vx) < kSeamBufMm) return DetectorRegion::OutOfFiducial;
        return (vx > 0.0) ? DetectorRegion::Target3_Pb : DetectorRegion::Target3_Fe;
    }
    // Passive Water Target (~5170..5420 mm)
    if (vz >= 5170.0 && vz <= 5420.0) {
        return DetectorRegion::WaterTarget;
    }
    // Target 4 (~5645 mm): full-plane Pb
    if (vz >= 5610.0 && vz <= 5680.0) {
        return DetectorRegion::Target4_Pb;
    }
    // Target 5 (~5778 mm): Fe/Pb split along -sqrt(3)/2*x + 0.5*y = 205 mm with 25 mm buffer
    if (vz >= 5745.0 && vz <= 5815.0) {
        if (std::abs(u150 - kSeamOffsetMm) < kSeamBufMm) return DetectorRegion::OutOfFiducial;
        return (u150 > kSeamOffsetMm) ? DetectorRegion::Target5_Pb : DetectorRegion::Target5_Fe;
    }
    // Active CH scintillator planes between/adjacent to passive targets (US vs DS plastic sidebands)
    for (const auto& w : kPlasticSidebandUSWindows) {
        if (vz >= w.first && vz < w.second) {
            return DetectorRegion::PlasticSideband_US;
        }
    }
    for (const auto& w : kPlasticSidebandDSWindows) {
        if (vz > w.first && vz < w.second) {
            return DetectorRegion::PlasticSideband_DS;
        }
    }
    return DetectorRegion::OutOfFiducial;
}

bool region_passes_mode(DetectorRegion reg, const std::string& mode) {
    if (mode == "tracker_ch") {
        return reg == DetectorRegion::TrackerCH;
    }
    if (mode == "nuclear_targets") {
        return reg != DetectorRegion::TrackerCH && reg != DetectorRegion::OutOfFiducial;
    }
    // "all": any in-fiducial detector region (TrackerCH + Nuclear Targets + Plastic Sidebands)
    return reg != DetectorRegion::OutOfFiducial;
}

int find_pt_bin(double pt_gev) {
    if (!std::isfinite(pt_gev) || pt_gev < kPtEdges.front() || pt_gev >= kPtEdges.back()) {
        return -1;
    }
    for (int b = 0; b < kNPtBins; ++b) {
        if (pt_gev >= kPtEdges[b] && pt_gev < kPtEdges[b + 1]) {
            return b;
        }
    }
    return -1;
}

struct Config {
    std::vector<std::string> input_files;
    std::string playlist_txt;
    std::string tree_name    = "MasterAnaDev";
    std::string region_mode  = "tracker_ch";  // tracker_ch | nuclear_targets | all
    std::string output_root  = "harvested_minerva.root";
    std::string output_json  = "harvest_summary.json";
    int64_t     max_events   = -1;
    bool        unblind_req  = false;
    bool        gates_ok     = false;
    bool        enable_mt    = true;
};

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "  --input <file.root>        Input ROOT6 AnaTuple (repeatable)\n"
        << "  --playlist <list.txt>      Text file with one ROOT6 file/URL per line\n"
        << "  --tree <name>              TTree name (default: MasterAnaDev)\n"
        << "  --region <mode>            Detector region: tracker_ch (default) | nuclear_targets | all\n"
        << "  --output-root <file.root>  Output ROOT6 file with TH1D/TH2D/TMatrixD\n"
        << "  --output-json <file.json>  Output JSON summary for ACDSO bridge\n"
        << "  --max-events <N>           Cap events processed (-1 = all)\n"
        << "  --no-mt                    Disable ROOT::EnableImplicitMT()\n"
        << "  --unblind-multiplicity     Request unblinded data multiplicity\n"
        << "  --gates-verified           Confirm Gates 0, 1, 2 passed (required with --unblind-multiplicity)\n"
        << "  --help                     Show this message\n";
}

bool parse_args(int argc, char** argv, Config& cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "[ERROR] Missing value after " << flag << "\n";
                return "";
            }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            return false;
        } else if (a == "--input" || a == "-i") {
            std::string v = need(a);
            if (v.empty()) return false;
            cfg.input_files.push_back(v);
        } else if (a == "--playlist" || a == "-p") {
            cfg.playlist_txt = need(a);
        } else if (a == "--tree") {
            cfg.tree_name = need(a);
        } else if (a == "--region") {
            cfg.region_mode = need(a);
            if (cfg.region_mode != "tracker_ch" &&
                cfg.region_mode != "nuclear_targets" &&
                cfg.region_mode != "all") {
                std::cerr << "[ERROR] --region must be tracker_ch, nuclear_targets, or all\n";
                return false;
            }
        } else if (a == "--output-root") {
            cfg.output_root = need(a);
        } else if (a == "--output-json") {
            cfg.output_json = need(a);
        } else if (a == "--max-events") {
            cfg.max_events = std::stoll(need(a));
        } else if (a == "--no-mt") {
            cfg.enable_mt = false;
        } else if (a == "--unblind-multiplicity") {
            cfg.unblind_req = true;
        } else if (a == "--gates-verified") {
            cfg.gates_ok = true;
        } else {
            std::cerr << "[ERROR] Unknown argument: " << a << "\n";
            return false;
        }
    }

    if (!cfg.playlist_txt.empty()) {
        std::ifstream fin(cfg.playlist_txt);
        if (!fin.is_open()) {
            std::cerr << "[ERROR] Cannot open playlist file: " << cfg.playlist_txt << "\n";
            return false;
        }
        std::string line;
        while (std::getline(fin, line)) {
            const auto first = line.find_first_not_of(" \t\r\n");
            if (first == std::string::npos) continue;
            const auto last = line.find_last_not_of(" \t\r\n");
            std::string trimmed = line.substr(first, last - first + 1);
            if (trimmed.empty() || trimmed[0] == '#') continue;
            cfg.input_files.push_back(trimmed);
        }
    }

    if (cfg.input_files.empty()) {
        std::cerr << "[ERROR] Provide at least one --input <file.root> or --playlist <list.txt>\n";
        return false;
    }
    return true;
}

std::string json_escape(const std::string& s) {
    std::ostringstream oss;
    for (char c : s) {
        switch (c) {
            case '\\': oss << "\\\\"; break;
            case '"':  oss << "\\\""; break;
            case '\n': oss << "\\n";  break;
            case '\r': oss << "\\r";  break;
            case '\t': oss << "\\t";  break;
            default:   oss << c;      break;
        }
    }
    return oss.str();
}

bool has_branch(TTree* tree, const char* name) {
    return tree != nullptr && tree->GetBranch(name) != nullptr;
}

const char* first_existing_branch(TTree* tree, std::initializer_list<const char*> candidates) {
    for (const char* name : candidates) {
        if (has_branch(tree, name)) {
            return name;
        }
    }
    return nullptr;
}

double compute_median(std::vector<double>& vals) {
    if (vals.empty()) return 0.0;
    const size_t mid = vals.size() / 2;
    std::nth_element(vals.begin(), vals.begin() + mid, vals.end());
    double m = vals[mid];
    if (vals.size() % 2 == 0) {
        const auto max_it = std::max_element(vals.begin(), vals.begin() + mid);
        m = 0.5 * (*max_it + m);
    }
    return m;
}

struct BranchUnitScales {
    double lepton_e_to_gev   = 1e-3;
    double recoil_e_to_gev   = 1e-3;
    double q2_to_gev2        = 1e-6;
    double w_to_gev          = 1e-3;
    double mc_enu_to_gev     = 1e-3;
    double mc_lep_to_gev     = 1e-3;
    double mc_fse_to_gev     = 1e-3;
    bool   theta_is_rad      = true;
};

BranchUnitScales detect_branch_scales(
    TTree* tree,
    const char* b_recoil,
    bool recoil_is_arr,
    const char* b_q2,
    const char* b_w,
    const char* b_theta,
    bool theta_is_arr
) {
    BranchUnitScales sc;
    if (!tree) return sc;

    TTreeReader pre(tree);
    auto p_d = [&](const char* b) -> std::unique_ptr<TTreeReaderValue<double>> {
        return (b && has_branch(tree, b)) ? std::make_unique<TTreeReaderValue<double>>(pre, b) : nullptr;
    };
    auto p_da = [&](const char* b) -> std::unique_ptr<TTreeReaderArray<double>> {
        return (b && has_branch(tree, b)) ? std::make_unique<TTreeReaderArray<double>>(pre, b) : nullptr;
    };

    auto r_lep   = p_da("MasterAnaDev_leptonE");
    auto r_rec_s = (!recoil_is_arr) ? p_d(b_recoil) : nullptr;
    auto r_rec_a = recoil_is_arr ? p_da(b_recoil) : nullptr;
    auto r_q2    = p_d(b_q2);
    auto r_w     = p_d(b_w);
    auto r_th_s  = (!theta_is_arr) ? p_d(b_theta) : nullptr;
    auto r_th_a  = theta_is_arr ? p_da(b_theta) : nullptr;
    auto r_mc_e  = p_d("mc_incomingE");
    auto r_mc_l  = p_da("mc_primFSLepton");
    auto r_mc_fs = p_da("mc_FSPartE");

    std::vector<double> v_lep, v_rec, v_q2, v_w, v_th, v_mce, v_mcl, v_mcfs;
    int64_t n = 0;
    while (pre.Next() && n < 2000) {
        ++n;
        if (r_lep && r_lep->GetSize() >= 4) {
            const double v = std::abs((*r_lep)[3]);
            if (std::isfinite(v) && v > 0.0) v_lep.push_back(v);
        }
        if (r_rec_s && std::isfinite(**r_rec_s) && std::abs(**r_rec_s) > 0.0) {
            v_rec.push_back(std::abs(**r_rec_s));
        } else if (r_rec_a && r_rec_a->GetSize() >= 1) {
            const double v = std::abs((*r_rec_a)[0]);
            if (std::isfinite(v) && v > 0.0) v_rec.push_back(v);
        }
        if (r_q2 && std::isfinite(**r_q2) && **r_q2 > 0.0) {
            v_q2.push_back(**r_q2);
        }
        if (r_w && std::isfinite(**r_w) && **r_w > 0.0) {
            v_w.push_back(**r_w);
        }
        if (r_th_s && std::isfinite(**r_th_s) && **r_th_s >= 0.0) {
            v_th.push_back(**r_th_s);
        } else if (r_th_a && r_th_a->GetSize() >= 1) {
            const double v = (*r_th_a)[0];
            if (std::isfinite(v) && v >= 0.0) v_th.push_back(v);
        }
        if (r_mc_e && std::isfinite(**r_mc_e) && std::abs(**r_mc_e) > 0.0) {
            v_mce.push_back(std::abs(**r_mc_e));
        }
        if (r_mc_l && r_mc_l->GetSize() >= 4) {
            const double v = std::abs((*r_mc_l)[3]);
            if (std::isfinite(v) && v > 0.0) v_mcl.push_back(v);
        }
        if (r_mc_fs) {
            for (size_t i = 0; i < r_mc_fs->GetSize() && v_mcfs.size() < 2000; ++i) {
                const double v = std::abs((*r_mc_fs)[i]);
                if (std::isfinite(v) && v > 0.0) v_mcfs.push_back(v);
            }
        }
    }

    if (!v_lep.empty())  sc.lepton_e_to_gev = (compute_median(v_lep) > 50.0) ? 1e-3 : 1.0;
    if (!v_rec.empty())  sc.recoil_e_to_gev = (compute_median(v_rec) > 50.0) ? 1e-3 : 1.0;
    if (!v_q2.empty())   sc.q2_to_gev2      = (compute_median(v_q2)  > 500.0) ? 1e-6 : 1.0;
    if (!v_w.empty())    sc.w_to_gev        = (compute_median(v_w)   > 50.0) ? 1e-3 : 1.0;
    if (!v_mce.empty())  sc.mc_enu_to_gev   = (compute_median(v_mce) > 50.0) ? 1e-3 : 1.0;
    if (!v_mcl.empty())  sc.mc_lep_to_gev   = (compute_median(v_mcl) > 50.0) ? 1e-3 : 1.0;
    if (!v_mcfs.empty()) sc.mc_fse_to_gev   = (compute_median(v_mcfs) > 50.0) ? 1e-3 : 1.0;
    if (b_theta) {
        const std::string tname(b_theta);
        if (tname == "muon_theta" || tname == "muon_theta_allNodes") {
            sc.theta_is_rad = true;
        } else if (!v_th.empty()) {
            sc.theta_is_rad = (compute_median(v_th) <= 3.24159265358979323846);
        }
    }
    return sc;
}

}  // namespace

int main(int argc, char** argv) {
    Config cfg;
    if (!parse_args(argc, argv, cfg)) {
        return 1;
    }

    // Fail-closed blinding enforcement: never unblind DATA without verified gates
    if (cfg.unblind_req && !cfg.gates_ok) {
        std::cerr << "[BLINDING_VIOLATION] Refusing --unblind-multiplicity without --gates-verified.\n";
        return 2;
    }

    if (cfg.enable_mt) {
        ROOT::EnableImplicitMT();
    }

    // Build native ROOT6 TChain for AnaTuple, Truth, and Meta POT trees
    TChain ana_chain(cfg.tree_name.c_str());
    TChain truth_chain("Truth");
    TChain meta_chain("Meta");
    for (const auto& f : cfg.input_files) {
        ana_chain.Add(f.c_str());
        truth_chain.Add(f.c_str());
        meta_chain.Add(f.c_str());
    }

    const int64_t total_entries = ana_chain.GetEntries();
    if (total_entries <= 0) {
        std::cerr << "[ERROR] TChain '" << cfg.tree_name << "' contains 0 entries.\n";
        return 1;
    }

    // Ensure first tree is loaded so branch metadata is available
    ana_chain.LoadTree(0);
    TTree* first_tree = ana_chain.GetTree();
    const bool has_mc_incomingE = has_branch(first_tree, "mc_incomingE");
    const bool has_mc_intType   = has_branch(first_tree, "mc_intType");
    const bool has_mc_targetZ   = has_branch(first_tree, "mc_targetZ");
    const bool is_mc = has_mc_incomingE ||
                       has_branch(first_tree, "mc_primFSLepton") ||
                       has_branch(first_tree, "mc_FSPartPDG");
    const bool genie_base_mc_present = has_mc_incomingE && has_mc_intType && has_mc_targetZ;

    // Sum Meta POT_Used and POT_Total across all files in chain
    double pot_used = 0.0;
    double pot_total = 0.0;
    if (meta_chain.GetEntries() > 0) {
        meta_chain.LoadTree(0);
        TTreeReader meta_reader(&meta_chain);
        TTree* mtree = meta_chain.GetTree();
        std::unique_ptr<TTreeReaderValue<double>> r_pot_used;
        std::unique_ptr<TTreeReaderValue<double>> r_pot_total;
        if (has_branch(mtree, "POT_Used"))  r_pot_used  = std::make_unique<TTreeReaderValue<double>>(meta_reader, "POT_Used");
        if (has_branch(mtree, "POT_Total")) r_pot_total = std::make_unique<TTreeReaderValue<double>>(meta_reader, "POT_Total");
        while (meta_reader.Next()) {
            if (r_pot_used && std::isfinite(**r_pot_used))   pot_used  += **r_pot_used;
            if (r_pot_total && std::isfinite(**r_pot_total)) pot_total += **r_pot_total;
        }
    }

    // Native ROOT6 output file and standard TH1D/TH2D/TMatrixD containers
    TFile out_file(cfg.output_root.c_str(), "RECREATE");
    if (out_file.IsZombie()) {
        std::cerr << "[ERROR] Cannot create output ROOT6 file: " << cfg.output_root << "\n";
        return 1;
    }

    // Inclusive Gate-1-safe kinematics & E_nu spectrum (Data vs GENIE 2.12 cross-checks)
    TH1D h_pt_inclusive("h_pt_inclusive", "Inclusive Selected Muon p_{T};p_{T,#mu} (GeV/c);Events", kNPtBins, kPtEdges.data());
    TH1D h_enu_reco("h_enu_reco", "Reconstructed Neutrino Energy E_{#nu,reco} = E_{#mu} + E_{recoil};E_{#nu,reco} (GeV);Events", kNEnuBins, kEnuEdges.data());
    TH1D h_enu_true("h_enu_true", "True Neutrino Energy (GENIE 2.12 MC Only);E_{#nu,true} (GeV);Events", kNEnuBins, kEnuEdges.data());
    TH2D h_enu_migration("h_enu_migration", "E_{#nu} Migration Matrix (GENIE 2.12 MC Only);E_{#nu,true} (GeV);E_{#nu,reco} (GeV)", kNEnuBins, kEnuEdges.data(), kNEnuBins, kEnuEdges.data());
    TH1D h_enu_qe("h_enu_qe", "GENIE 2.12 QE (mc_intType==1);E_{#nu,reco} (GeV);Events", kNEnuBins, kEnuEdges.data());
    TH1D h_enu_res("h_enu_res", "GENIE 2.12 RES (mc_intType==2);E_{#nu,reco} (GeV);Events", kNEnuBins, kEnuEdges.data());
    TH1D h_enu_dis("h_enu_dis", "GENIE 2.12 DIS (mc_intType==3);E_{#nu,reco} (GeV);Events", kNEnuBins, kEnuEdges.data());
    TH1D h_enu_coh("h_enu_coh", "GENIE 2.12 COH (mc_intType==4);E_{#nu,reco} (GeV);Events", kNEnuBins, kEnuEdges.data());
    TH1D h_enu_2p2h("h_enu_2p2h", "GENIE 2.12 2p2h/MEC (mc_intType==8);E_{#nu,reco} (GeV);Events", kNEnuBins, kEnuEdges.data());

    // Recoil energy & nuclear-target bleed-through histograms
    TH1D h_recoil_e("h_recoil_e", "Spline-Corrected Recoil Energy E_{recoil};E_{recoil} (GeV);Events", kNRecoilBins, kRecoilEdges.data());
    TH2D h_target_bleedthrough(
        "h_target_bleedthrough",
        "Nuclear Target Reco vs True Region Bleed-Through;True Region;Reco Region",
        kNRegions, 0.5, kNRegions + 0.5,
        kNRegions, 0.5, kNRegions + 0.5
    );
    for (int r = 0; r < kNRegions; ++r) {
        h_target_bleedthrough.GetXaxis()->SetBinLabel(r + 1, kRegionNames[r]);
        h_target_bleedthrough.GetYaxis()->SetBinLabel(r + 1, kRegionNames[r]);
    }

    // Standard MINERvA Data/MC cross-check histograms (PRD 104 092007 / TechNote checks)
    TH1D h_vtx_z("h_vtx_z", "Reconstructed Vertex Z (All Pre-Region Events);vtx_{z} (mm);Events", 100, 4000.0, 9000.0);
    TH1D h_vtx_x("h_vtx_x", "Selected Vertex X;vtx_{x} (mm);Events", 80, -1000.0, 1000.0);
    TH1D h_vtx_y("h_vtx_y", "Selected Vertex Y;vtx_{y} (mm);Events", 80, -1000.0, 1000.0);
    TH1D h_muon_pz("h_muon_pz", "Selected Muon Parallel Momentum;p_{||,#mu} (GeV/c);Events", 60, 0.0, 30.0);
    TH1D h_muon_theta("h_muon_theta", "Selected Muon Polar Angle;#theta_{#mu} (deg);Events", 40, 0.0, 20.0);
    TH1D h_q2_reco("h_q2_reco", "Reconstructed Four-Momentum Transfer Q^{2};Q^{2} (GeV^{2});Events", 60, 0.0, 6.0);
    TH1D h_q3_reco("h_q3_reco", "Reconstructed Three-Momentum Transfer q_{3};q_{3} (GeV/c);Events", 50, 0.0, 2.5);
    TH1D h_tdead("h_tdead", "Upstream Dead Discriminator Pairs;tdead;Events", 6, -0.5, 5.5);
    TH1D h_detector_region("h_detector_region", "MINERvA Detector Region & Nuclear Target Census;Region;Events", kNRegions, 0.5, kNRegions + 0.5);
    for (int r = 0; r < kNRegions; ++r) {
        h_detector_region.GetXaxis()->SetBinLabel(r + 1, kRegionNames[r]);
    }

    TH1D h_w_exp("h_w_exp", "Reconstructed Hadronic Invariant Mass W_{exp};W_{exp} (GeV);Events", 60, 0.6, 3.6);
    TH1D h_proton_score1("h_proton_score1", "Primary Proton PID Score;MasterAnaDev_proton_score1;Events", 50, 0.0, 1.0);
    TH1D h_pion_score1("h_pion_score1", "Primary Pion PID Score;MasterAnaDev_pion_score1;Events", 50, 0.0, 1.0);
    TH1D h_nmichel("h_nmichel", "Reconstructed Michel Electron Count;improved_nmichel;Events", 8, -0.5, 7.5);
    TH1D h_cutflow("h_cutflow", "Official MINERvA-101 Inclusive Selection Cutflow;Stage;Events", 8, 0.5, 8.5);

    // 24x24 response, Truth-tree efficiency denominator & 24-cell reco templates
    TH2D h_response_24x24("h_response_24x24", "24x24 Joint (N, p_{T}) Response Matrix;True Cell;Reco Cell", kNCells, 0.0, kNCells, kNCells, 0.0, kNCells);
    TH1D h_truth_eff_denom_24("h_truth_eff_denom_24", "24-Cell Truth Efficiency Denominator (MC Truth Tree);True Cell;Events", kNCells, 0.0, kNCells);
    TH1D h_reco_24("h_reco_24", "24-Cell Reconstructed Yield (Blinded on DATA unless verified);Reco Cell;Events", kNCells, 0.0, kNCells);

#ifdef HAVE_PLOTUTILS
    // Native MAT-MINERvA MnvH1D containers ready for vertical & lateral universe bands
    PlotUtils::MnvH1D mnv_pt_inclusive("mnv_pt_inclusive", "MAT Inclusive Muon p_{T};p_{T,#mu} (GeV/c);Events", kNPtBins, kPtEdges.data());
    PlotUtils::MnvH1D mnv_enu_reco("mnv_enu_reco", "MAT Reconstructed E_{#nu};E_{#nu,reco} (GeV);Events", kNEnuBins, kEnuEdges.data());
#endif

    // Resolve branch aliases identically to acdso.physics.minerva_phase2.MASTERANADEV_BRANCH_ALIASES
    const char* b_minos = first_existing_branch(first_tree, {"isMinosMatchTrack", "minos_match_track"});
    const char* b_qp    = first_existing_branch(first_tree, {"MasterAnaDev_minos_trk_qp", "minos_trk_qp", "qp"});
    const char* b_tdead = first_existing_branch(first_tree, {"phys_n_dead_discr_pair_upstream_prim_track_proj", "tdead"});
    const char* b_theta = first_existing_branch(first_tree, {"muon_theta", "MasterAnaDev_muon_theta", "thetamu_deg"});
    bool theta_is_arr = false;
    if (!b_theta && has_branch(first_tree, "muon_theta_allNodes")) {
        b_theta = "muon_theta_allNodes";
        theta_is_arr = true;
    }
    const char* b_w = first_existing_branch(first_tree, {"MasterAnaDev_W", "W_exp", "reco_W", "Wexp", "MasterAnaDev_Wexp"});
    const char* b_recoil = first_existing_branch(
        first_tree,
        {"recoilE_SplineCorrected", "MasterAnaDev_recoil_E", "MasterAnaDev_hadron_recoil_CCInc",
         "MasterAnaDev_hadron_recoil", "recoil_E", "Erecoil"}
    );
    bool recoil_is_arr = false;
    if (!b_recoil && has_branch(first_tree, "recoil_summed_energy")) {
        b_recoil = "recoil_summed_energy";
        recoil_is_arr = true;
    }
    const char* b_q2 = first_existing_branch(
        first_tree,
        {"qsquared_recoil", "MasterAnaDev_Q2_Inclusive", "MasterAnaDev_Q2", "Q2_reco", "q2_reco"}
    );
    const char* b_pscore1  = first_existing_branch(first_tree, {"MasterAnaDev_proton_score1", "MasterAnaDev_proton_score", "proton_score1"});
    const char* b_piscore1 = first_existing_branch(first_tree, {"MasterAnaDev_pion_score1", "pion_score1"});
    const char* b_nmichel  = first_existing_branch(first_tree, {"improved_nmichel", "n_michel", "n_improved_michel"});

    const BranchUnitScales unit_scales = detect_branch_scales(
        first_tree, b_recoil, recoil_is_arr, b_q2, b_w, b_theta, theta_is_arr
    );

    // ------------------------------------------------------------------------
    // Step 1: Read Truth tree efficiency denominator (if present on MC)
    // ------------------------------------------------------------------------
    const int64_t n_truth_entries_total = truth_chain.GetEntries();
    const bool truth_tree_present = is_mc && (n_truth_entries_total > 0);
    int64_t n_truth_processed = 0;
    int64_t n_truth_signal = 0;
    std::array<int64_t, kNCells> truth_eff_denom_24{};
    truth_eff_denom_24.fill(0);

    if (truth_tree_present) {
        truth_chain.LoadTree(0);
        TTree* ttree = truth_chain.GetTree();
        TTreeReader t_reader(&truth_chain);
        auto t_bind_int = [&](const char* b) -> std::unique_ptr<TTreeReaderValue<int>> {
            return has_branch(ttree, b) ? std::make_unique<TTreeReaderValue<int>>(t_reader, b) : nullptr;
        };
        auto t_bind_darr = [&](const char* b) -> std::unique_ptr<TTreeReaderArray<double>> {
            return has_branch(ttree, b) ? std::make_unique<TTreeReaderArray<double>>(t_reader, b) : nullptr;
        };
        auto t_bind_iarr = [&](const char* b) -> std::unique_ptr<TTreeReaderArray<int>> {
            return has_branch(ttree, b) ? std::make_unique<TTreeReaderArray<int>>(t_reader, b) : nullptr;
        };

        auto tr_vtx      = t_bind_darr("mc_vtx");
        auto tr_current  = t_bind_int("mc_current");
        auto tr_incoming = t_bind_int("mc_incoming");
        auto tr_primlep  = t_bind_darr("mc_primFSLepton");
        auto tr_fspdg    = t_bind_iarr("mc_FSPartPDG");
        auto tr_fse      = t_bind_darr("mc_FSPartE");
        auto tr_fspx     = t_bind_darr("mc_FSPartPx");
        auto tr_fspy     = t_bind_darr("mc_FSPartPy");
        auto tr_fspz     = t_bind_darr("mc_FSPartPz");

        while (t_reader.Next()) {
            if (cfg.max_events >= 0 && n_truth_processed >= cfg.max_events) break;
            ++n_truth_processed;

            if (tr_current && **tr_current != 1) continue;
            if (tr_incoming && **tr_incoming != 14) continue;
            if (tr_vtx && tr_vtx->GetSize() >= 3) {
                const DetectorRegion t_reg = classify_detector_region((*tr_vtx)[0], (*tr_vtx)[1], (*tr_vtx)[2]);
                if (!region_passes_mode(t_reg, cfg.region_mode)) continue;
            }
            if (!tr_primlep || tr_primlep->GetSize() < 4) continue;
            const double sc = unit_scales.mc_lep_to_gev;
            double px = 0.0, py = 0.0, pz = 0.0;
            rotate_detector_to_beam((*tr_primlep)[0] * sc, (*tr_primlep)[1] * sc, (*tr_primlep)[2] * sc, px, py, pz);
            const double pmag = std::sqrt(std::max(0.0, px * px + py * py + pz * pz));
            const double pt = std::sqrt(std::max(0.0, px * px + py * py));
            const double theta_deg = (pmag > 0.0) ? (std::acos(std::clamp(pz / pmag, -1.0, 1.0)) * kRadToDeg) : 999.0;
            if (!std::isfinite(theta_deg) || theta_deg >= kMaxThetaDeg) continue;
            if (!std::isfinite(pz) || pz <= kMinPzGeV || pz >= kMaxPzGeV) continue;
            const int pt_bin = find_pt_bin(pt);
            if (pt_bin < 0) continue;

            int n_p_true = 0;
            if (tr_fspdg && tr_fse) {
                const int n_fs = static_cast<int>(std::min(tr_fspdg->GetSize(), tr_fse->GetSize()));
                for (int idx = 0; idx < n_fs; ++idx) {
                    if ((*tr_fspdg)[idx] != 2212) continue;
                    const double e_raw = (*tr_fse)[idx];
                    const double e_gev = e_raw * unit_scales.mc_fse_to_gev;
                    const double ke_gev = e_gev - kMProtonGeV;
                    if (!std::isfinite(ke_gev) || ke_gev <= kProtonMinKeGeV) continue;
                    if (tr_fspx && tr_fspy && tr_fspz &&
                        static_cast<int>(tr_fspx->GetSize()) > idx &&
                        static_cast<int>(tr_fspy->GetSize()) > idx &&
                        static_cast<int>(tr_fspz->GetSize()) > idx) {
                        const double hpx = (*tr_fspx)[idx];
                        const double hpy = (*tr_fspy)[idx];
                        const double hpz = (*tr_fspz)[idx];
                        const double hmag = std::sqrt(std::max(0.0, hpx * hpx + hpy * hpy + hpz * hpz));
                        if (hmag > 0.0) {
                            const double hth = std::acos(std::clamp(hpz / hmag, -1.0, 1.0)) * kRadToDeg;
                            if (hth >= kBlindMinDeg && hth <= kBlindMaxDeg) continue;
                        }
                    }
                    ++n_p_true;
                }
            }
            const int true_np_bin = std::min(n_p_true, kNMultBins - 1);
            const int true_cell = true_np_bin * kNPtBins + pt_bin;
            ++truth_eff_denom_24[true_cell];
            h_truth_eff_denom_24.Fill(static_cast<double>(true_cell) + 0.5);
            ++n_truth_signal;
        }
    }

    // ------------------------------------------------------------------------
    // Step 2: Stream MasterAnaDev reconstructed tree
    // ------------------------------------------------------------------------
    TTreeReader reader(&ana_chain);
    auto bind_double = [&](const char* b) -> std::unique_ptr<TTreeReaderValue<double>> {
        return (b && has_branch(first_tree, b)) ? std::make_unique<TTreeReaderValue<double>>(reader, b) : nullptr;
    };
    auto bind_int = [&](const char* b) -> std::unique_ptr<TTreeReaderValue<int>> {
        return (b && has_branch(first_tree, b)) ? std::make_unique<TTreeReaderValue<int>>(reader, b) : nullptr;
    };
    auto bind_darr = [&](const char* b) -> std::unique_ptr<TTreeReaderArray<double>> {
        return (b && has_branch(first_tree, b)) ? std::make_unique<TTreeReaderArray<double>>(reader, b) : nullptr;
    };
    auto bind_iarr = [&](const char* b) -> std::unique_ptr<TTreeReaderArray<int>> {
        return (b && has_branch(first_tree, b)) ? std::make_unique<TTreeReaderArray<int>>(reader, b) : nullptr;
    };

    auto r_vtx          = bind_darr("vtx");
    auto r_leptonE      = bind_darr("MasterAnaDev_leptonE");
    auto r_minos        = bind_int(b_minos);
    auto r_qp           = bind_double(b_qp);
    auto r_tdead        = bind_int(b_tdead);
    auto r_theta        = (!theta_is_arr) ? bind_double(b_theta) : nullptr;
    auto r_theta_arr    = theta_is_arr ? bind_darr(b_theta) : nullptr;
    auto r_w_mad        = bind_double(b_w);
    auto r_recoilE      = (!recoil_is_arr) ? bind_double(b_recoil) : nullptr;
    auto r_recoilE_arr  = recoil_is_arr ? bind_darr(b_recoil) : nullptr;
    auto r_q2_recoil    = bind_double(b_q2);
    auto r_pscore1      = bind_double(b_pscore1);
    auto r_pT_dedx      = bind_double("MasterAnaDev_proton_T_fromdEdx");
    auto r_pth_dedx     = bind_double("MasterAnaDev_proton_theta_fromdEdx");
    auto r_pE_birks     = bind_double("MasterAnaDev_proton_E_Birks_bias");
    auto r_ps1_birks    = bind_double("MasterAnaDev_proton_score1_Birks_bias");
    auto r_sec_pT       = bind_darr("MasterAnaDev_sec_protons_T_fromdEdx");
    auto r_sec_pth      = bind_darr("MasterAnaDev_sec_protons_theta_fromdEdx");
    auto r_sec_ps1      = bind_darr("MasterAnaDev_sec_protons_proton_scores1");
    auto r_piscore1     = bind_double(b_piscore1);
    auto r_nmichel      = bind_int(b_nmichel);
    auto r_n_short_p    = bind_int("n_anchored_short_trk_prongs");

    // GENIE 2.12 MC truth branches (strictly bound only when present in MC AnaTuples)
    auto r_mc_enu       = bind_double("mc_incomingE");
    auto r_mc_intType   = bind_int("mc_intType");
    auto r_mc_targetZ   = bind_int("mc_targetZ");
    auto r_mc_current   = bind_int("mc_current");
    auto r_mc_incoming  = bind_int("mc_incoming");
    auto r_mc_vtx       = bind_darr("mc_vtx");
    auto r_mc_primlep   = bind_darr("mc_primFSLepton");
    auto r_mc_fspdg     = bind_iarr("mc_FSPartPDG");
    auto r_mc_fse       = bind_darr("mc_FSPartE");
    auto r_mc_fspx      = bind_darr("mc_FSPartPx");
    auto r_mc_fspy      = bind_darr("mc_FSPartPy");
    auto r_mc_fspz      = bind_darr("mc_FSPartPz");

    int64_t n_total = 0, n_z = 0, n_ap = 0, n_minos = 0, n_qp = 0, n_tdead = 0, n_theta = 0, n_pz = 0;
    int64_t n_w_valid = 0, n_w_delta = 0, n_w_highres = 0, n_w_dis = 0;
    int64_t n_michel_ge1 = 0;
    int64_t n_mc_qe = 0, n_mc_res = 0, n_mc_dis = 0, n_mc_coh = 0, n_mc_2p2h = 0, n_mc_other = 0;
    int64_t n_z_h = 0, n_z_c = 0, n_z_o = 0, n_z_fe = 0, n_z_pb = 0, n_z_other = 0;
    int64_t n_response_filled = 0;
    double recoil_e_sum_gev = 0.0;
    int64_t n_recoil_valid = 0;

    std::array<int64_t, kNPtBins> pt_counts{};
    std::array<int64_t, kNEnuBins> enu_reco_counts{};
    std::array<int64_t, kNEnuBins> enu_true_counts{};
    std::array<int64_t, kNRecoilBins> recoil_counts{};
    std::array<int64_t, kNRegions> region_census{};
    std::array<int64_t, kNRegions> selected_region_counts{};
    std::array<std::array<int64_t, kNRegions>, kNRegions> bleedthrough_matrix{};
    std::array<std::array<int64_t, kNCells>, kNCells> response_24x24{};

    pt_counts.fill(0);
    enu_reco_counts.fill(0);
    enu_true_counts.fill(0);
    recoil_counts.fill(0);
    region_census.fill(0);
    selected_region_counts.fill(0);
    for (auto& row : bleedthrough_matrix) row.fill(0);
    for (auto& row : response_24x24) row.fill(0);

    while (reader.Next()) {
        if (cfg.max_events >= 0 && n_total >= cfg.max_events) break;
        ++n_total;

        // Classify full MINERvA detector region BEFORE applying the fiducial region filter
        double vx = 0.0, vy = 0.0, vz = 0.0;
        DetectorRegion reg = DetectorRegion::TrackerCH;
        if (r_vtx && r_vtx->GetSize() >= 3) {
            vx = (*r_vtx)[0];
            vy = (*r_vtx)[1];
            vz = (*r_vtx)[2];
            if (std::isfinite(vz)) h_vtx_z.Fill(vz);
            reg = classify_detector_region(vx, vy, vz);
            ++region_census[static_cast<int>(reg)];
            h_detector_region.Fill(static_cast<int>(reg) + 1);

            if (cfg.region_mode == "tracker_ch") {
                if (!std::isfinite(vz) || vz < kMinZmm || vz > kMaxZmm) continue;
                ++n_z;
                if (!std::isfinite(vx) || !std::isfinite(vy) || hex_apothem_mm(vx, vy) > kApothemMm) continue;
                ++n_ap;
            } else {
                if (!region_passes_mode(reg, cfg.region_mode)) continue;
                ++n_z;
                ++n_ap;
            }
        } else {
            ++region_census[static_cast<int>(DetectorRegion::TrackerCH)];
            ++n_z;
            ++n_ap;
        }

        // Cut 3: MINOS match
        if (r_minos && (**r_minos != 1)) continue;
        ++n_minos;

        // Cut 4: Negative muon charge (nu_mu FHC)
        if (r_qp && (!std::isfinite(**r_qp) || **r_qp >= 0.0)) continue;
        ++n_qp;

        // Cut 5: Dead time <= 1
        if (r_tdead) {
            h_tdead.Fill(**r_tdead);
            if (**r_tdead > 1) continue;
        }
        ++n_tdead;

        // Muon kinematics (MeV -> GeV median-detected scaling matching extract_masteranadev_kinematics)
        double emu_gev = 0.0, pt_gev = -1.0, pz_gev = -1.0, theta_deg = 999.0;
        bool has_emu = false;
        if (r_leptonE && r_leptonE->GetSize() >= 4) {
            const double raw_e = (*r_leptonE)[3];
            const double scale = unit_scales.lepton_e_to_gev;
            double px = 0.0, py = 0.0, pz = 0.0;
            rotate_detector_to_beam((*r_leptonE)[0] * scale, (*r_leptonE)[1] * scale, (*r_leptonE)[2] * scale, px, py, pz);
            emu_gev = raw_e * scale;
            has_emu = std::isfinite(emu_gev);
            const double pmag = std::sqrt(std::max(0.0, px * px + py * py + pz * pz));
            pt_gev = std::sqrt(std::max(0.0, px * px + py * py));
            pz_gev = pz;
            if (pmag > 0.0) {
                theta_deg = std::acos(std::clamp(pz / pmag, -1.0, 1.0)) * kRadToDeg;
            }
        }
        double raw_th = -1.0;
        bool has_th = false;
        if (r_theta && std::isfinite(**r_theta) && **r_theta >= 0.0) {
            raw_th = **r_theta;
            has_th = true;
        } else if (r_theta_arr && r_theta_arr->GetSize() >= 1 && std::isfinite((*r_theta_arr)[0]) && (*r_theta_arr)[0] >= 0.0) {
            raw_th = (*r_theta_arr)[0];
            has_th = true;
        }
        if (has_th) {
            const double th_rad = unit_scales.theta_is_rad ? raw_th : (raw_th / kRadToDeg);
            theta_deg = th_rad * kRadToDeg;
            if (has_emu && emu_gev > kMMuonGeV) {
                const double pmu_tot = std::sqrt(std::max(0.0, emu_gev * emu_gev - kMMuonGeV * kMMuonGeV));
                pt_gev = pmu_tot * std::sin(th_rad);
                pz_gev = pmu_tot * std::cos(th_rad);
            }
        }

        // Cut 6a & 6b: theta_mu < 20 deg and 1.5 < p_parallel < 60 GeV/c
        if (!std::isfinite(theta_deg) || theta_deg >= kMaxThetaDeg) continue;
        ++n_theta;
        if (!std::isfinite(pz_gev) || pz_gev <= kMinPzGeV || pz_gev >= kMaxPzGeV) continue;
        ++n_pz;
        ++selected_region_counts[static_cast<int>(reg)];

        // Fill Gate-1-safe inclusive p_T and standard MINERvA Data/MC cross-check histograms
        h_pt_inclusive.Fill(pt_gev);
        h_vtx_x.Fill(vx);
        h_vtx_y.Fill(vy);
        h_muon_pz.Fill(pz_gev);
        h_muon_theta.Fill(theta_deg);
#ifdef HAVE_PLOTUTILS
        mnv_pt_inclusive.Fill(pt_gev);
#endif
        const int reco_pt_bin = find_pt_bin(pt_gev);
        if (reco_pt_bin >= 0) {
            ++pt_counts[reco_pt_bin];
        }

        // Reconstructed neutrino energy E_nu_reco = E_mu + E_recoil, Q^2, and q_3 (CVUniverse.h)
        double e_had_gev = 0.0;
        bool has_recoil = false;
        double raw_rec = 0.0;
        if (r_recoilE && std::isfinite(**r_recoilE)) {
            raw_rec = **r_recoilE;
            has_recoil = true;
        } else if (r_recoilE_arr && r_recoilE_arr->GetSize() >= 1 && std::isfinite((*r_recoilE_arr)[0])) {
            raw_rec = (*r_recoilE_arr)[0];
            has_recoil = true;
        }
        if (has_recoil) {
            e_had_gev = std::max(0.0, raw_rec * unit_scales.recoil_e_to_gev);
            h_recoil_e.Fill(e_had_gev);
            recoil_e_sum_gev += e_had_gev;
            ++n_recoil_valid;
            for (int b = 0; b < kNRecoilBins; ++b) {
                if (e_had_gev >= kRecoilEdges[b] && e_had_gev < kRecoilEdges[b + 1]) {
                    ++recoil_counts[b];
                    break;
                }
            }
        }
        const bool has_enu_reco = has_emu && has_recoil;
        const double enu_reco_gev = has_enu_reco ? (emu_gev + e_had_gev) : -1.0;
        const double q2_gev2 = (r_q2_recoil && std::isfinite(**r_q2_recoil) && **r_q2_recoil >= 0.0)
            ? (**r_q2_recoil * unit_scales.q2_to_gev2)
            : (has_enu_reco ? (4.0 * enu_reco_gev * emu_gev * std::pow(std::sin(0.5 * theta_deg / kRadToDeg), 2)) : -1.0);
        const double q3_gev = (q2_gev2 >= 0.0 && has_recoil)
            ? std::sqrt(std::max(0.0, q2_gev2 + e_had_gev * e_had_gev))
            : -1.0;

        if (has_enu_reco && std::isfinite(enu_reco_gev) && enu_reco_gev >= 0.0) {
            h_enu_reco.Fill(enu_reco_gev);
#ifdef HAVE_PLOTUTILS
            mnv_enu_reco.Fill(enu_reco_gev);
#endif
            for (int b = 0; b < kNEnuBins; ++b) {
                if (enu_reco_gev >= kEnuEdges[b] && enu_reco_gev < kEnuEdges[b + 1]) {
                    ++enu_reco_counts[b];
                    break;
                }
            }
        }
        if (std::isfinite(q2_gev2) && q2_gev2 >= 0.0) h_q2_reco.Fill(q2_gev2);
        if (std::isfinite(q3_gev) && q3_gev >= 0.0)   h_q3_reco.Fill(q3_gev);

        // Reconstructed proton multiplicity from dedicated MasterAnaDev primary + secondary proton tracks
        int n_p_reco = 0;
        const bool has_dedicated_proton_t = (r_pT_dedx != nullptr);
        if (has_dedicated_proton_t) {
            const double p_ke_mev = **r_pT_dedx;
            const double p_sc = (r_pscore1 && std::isfinite(**r_pscore1)) ? **r_pscore1 : -1.0;
            double p_th_deg = 0.0;
            if (r_pth_dedx && std::isfinite(**r_pth_dedx) && **r_pth_dedx >= 0.0) {
                p_th_deg = (**r_pth_dedx <= 3.2) ? (**r_pth_dedx * kRadToDeg) : **r_pth_dedx;
            }
            const bool p_in_blind = (p_th_deg >= kBlindMinDeg && p_th_deg <= kBlindMaxDeg);
            if (std::isfinite(p_ke_mev) && p_ke_mev > kProtonMinKeGeV * 1000.0 && !p_in_blind && p_sc >= 0.20) {
                ++n_p_reco;
            }
            if (r_sec_pT && r_sec_ps1) {
                const int n_sec = static_cast<int>(std::min(r_sec_pT->GetSize(), r_sec_ps1->GetSize()));
                for (int s_i = 0; s_i < n_sec; ++s_i) {
                    const double s_ke = (*r_sec_pT)[s_i];
                    const double s_sc = (*r_sec_ps1)[s_i];
                    double s_th_deg = 0.0;
                    if (r_sec_pth && s_i < static_cast<int>(r_sec_pth->GetSize()) && std::isfinite((*r_sec_pth)[s_i]) && (*r_sec_pth)[s_i] >= 0.0) {
                        const double raw_sth = (*r_sec_pth)[s_i];
                        s_th_deg = (raw_sth <= 3.2) ? (raw_sth * kRadToDeg) : raw_sth;
                    }
                    const bool s_in_blind = (s_th_deg >= kBlindMinDeg && s_th_deg <= kBlindMaxDeg);
                    if (std::isfinite(s_ke) && s_ke > kProtonMinKeGeV * 1000.0 && !s_in_blind && std::isfinite(s_sc) && s_sc >= 0.20) {
                        ++n_p_reco;
                    }
                }
            }
        } else if (r_pscore1 && std::isfinite(**r_pscore1) && **r_pscore1 >= 0.5) {
            n_p_reco = 1;
            if (r_n_short_p && **r_n_short_p > 1) {
                n_p_reco = std::min(**r_n_short_p, kNMultBins - 1);
            }
        }
        (void)r_pE_birks;
        (void)r_ps1_birks;
        const int reco_np_bin = std::min(n_p_reco, kNMultBins - 1);
        const int reco_cell = (reco_pt_bin >= 0) ? (reco_np_bin * kNPtBins + reco_pt_bin) : -1;
        if (reco_cell >= 0 && (is_mc || (cfg.unblind_req && cfg.gates_ok))) {
            h_reco_24.Fill(static_cast<double>(reco_cell) + 0.5);
        }

        // GENIE 2.12 base-model truth histograms, target bleed-through, & 24x24 response (STRICTLY MC-ONLY)
        if (is_mc) {
            double enu_true_gev = -1.0;
            if (r_mc_enu && std::isfinite(**r_mc_enu) && **r_mc_enu > 0.0) {
                enu_true_gev = **r_mc_enu * unit_scales.mc_enu_to_gev;
                h_enu_true.Fill(enu_true_gev);
                if (has_enu_reco && enu_reco_gev > 0.0) {
                    h_enu_migration.Fill(enu_true_gev, enu_reco_gev);
                }
                for (int b = 0; b < kNEnuBins; ++b) {
                    if (enu_true_gev >= kEnuEdges[b] && enu_true_gev < kEnuEdges[b + 1]) {
                        ++enu_true_counts[b];
                        break;
                    }
                }
            }
            if (r_mc_intType) {
                const int it = **r_mc_intType;
                if (it == 1)      { ++n_mc_qe;   h_enu_qe.Fill(enu_reco_gev); }
                else if (it == 2) { ++n_mc_res;  h_enu_res.Fill(enu_reco_gev); }
                else if (it == 3) { ++n_mc_dis;  h_enu_dis.Fill(enu_reco_gev); }
                else if (it == 4) { ++n_mc_coh;  h_enu_coh.Fill(enu_reco_gev); }
                else if (it == 8) { ++n_mc_2p2h; h_enu_2p2h.Fill(enu_reco_gev); }
                else              { ++n_mc_other; }
            }
            if (r_mc_targetZ) {
                const int tz = **r_mc_targetZ;
                if (tz == 1)       ++n_z_h;
                else if (tz == 6)  ++n_z_c;
                else if (tz == 8)  ++n_z_o;
                else if (tz == 26) ++n_z_fe;
                else if (tz == 82) ++n_z_pb;
                else               ++n_z_other;
            }

            // Target bleed-through matrix: reco_region x true_region
            DetectorRegion true_reg = reg;
            if (r_mc_vtx && r_mc_vtx->GetSize() >= 3) {
                true_reg = classify_detector_region((*r_mc_vtx)[0], (*r_mc_vtx)[1], (*r_mc_vtx)[2]);
            }
            const int r_idx = static_cast<int>(reg);
            const int t_idx = static_cast<int>(true_reg);
            ++bleedthrough_matrix[r_idx][t_idx];
            h_target_bleedthrough.Fill(t_idx + 1, r_idx + 1);

            // Fill real GEANT4 24x24 response matrix for signal MC events
            const bool is_cc_numu = (!r_mc_current || **r_mc_current == 1) && (!r_mc_incoming || **r_mc_incoming == 14);
            const bool in_true_region = region_passes_mode(true_reg, cfg.region_mode);
            if (is_cc_numu && in_true_region && reco_cell >= 0 && r_mc_primlep && r_mc_primlep->GetSize() >= 4) {
                const double t_sc = unit_scales.mc_lep_to_gev;
                double tpx = 0.0, tpy = 0.0, tpz = 0.0;
                rotate_detector_to_beam((*r_mc_primlep)[0] * t_sc, (*r_mc_primlep)[1] * t_sc, (*r_mc_primlep)[2] * t_sc, tpx, tpy, tpz);
                const double tpmag = std::sqrt(std::max(0.0, tpx * tpx + tpy * tpy + tpz * tpz));
                const double tpt = std::sqrt(std::max(0.0, tpx * tpx + tpy * tpy));
                const double ttheta = (tpmag > 0.0) ? (std::acos(std::clamp(tpz / tpmag, -1.0, 1.0)) * kRadToDeg) : 999.0;
                const int true_pt_bin = find_pt_bin(tpt);
                if (ttheta < kMaxThetaDeg && tpz > kMinPzGeV && tpz < kMaxPzGeV && true_pt_bin >= 0) {
                    int n_p_true = 0;
                    if (r_mc_fspdg && r_mc_fse) {
                        const int n_fs = static_cast<int>(std::min(r_mc_fspdg->GetSize(), r_mc_fse->GetSize()));
                        for (int idx = 0; idx < n_fs; ++idx) {
                            if ((*r_mc_fspdg)[idx] != 2212) continue;
                            const double e_raw = (*r_mc_fse)[idx];
                            const double e_gev = e_raw * unit_scales.mc_fse_to_gev;
                            const double ke_gev = e_gev - kMProtonGeV;
                            if (!std::isfinite(ke_gev) || ke_gev <= kProtonMinKeGeV) continue;
                            if (r_mc_fspx && r_mc_fspy && r_mc_fspz &&
                                static_cast<int>(r_mc_fspx->GetSize()) > idx &&
                                static_cast<int>(r_mc_fspy->GetSize()) > idx &&
                                static_cast<int>(r_mc_fspz->GetSize()) > idx) {
                                const double hpx = (*r_mc_fspx)[idx];
                                const double hpy = (*r_mc_fspy)[idx];
                                const double hpz = (*r_mc_fspz)[idx];
                                const double hmag = std::sqrt(std::max(0.0, hpx * hpx + hpy * hpy + hpz * hpz));
                                if (hmag > 0.0) {
                                    const double hth = std::acos(std::clamp(hpz / hmag, -1.0, 1.0)) * kRadToDeg;
                                    if (hth >= kBlindMinDeg && hth <= kBlindMaxDeg) continue;
                                }
                            }
                            ++n_p_true;
                        }
                    }
                    const int true_np_bin = std::min(n_p_true, kNMultBins - 1);
                    const int true_cell = true_np_bin * kNPtBins + true_pt_bin;
                    ++response_24x24[reco_cell][true_cell];
                    h_response_24x24.Fill(static_cast<double>(true_cell) + 0.5, static_cast<double>(reco_cell) + 0.5);
                    ++n_response_filled;
                }
            }
        }

        // Reconstructed W_exp (GeV) across Delta / Higher-Resonance / SIS-DIS regimes
        double w_gev = -1.0;
        if (r_w_mad) {
            if (std::isfinite(**r_w_mad) && **r_w_mad > 0.0) {
                w_gev = **r_w_mad * unit_scales.w_to_gev;
            }
        } else if (has_recoil && q2_gev2 >= 0.0) {
            const double w2 = kMNucleonGeV * kMNucleonGeV + 2.0 * kMNucleonGeV * e_had_gev - q2_gev2;
            if (w2 > 0.0) w_gev = std::sqrt(w2);
        }
        if (w_gev > 0.5 && w_gev < 6.0) {
            ++n_w_valid;
            h_w_exp.Fill(w_gev);
            if (w_gev < 1.4)       ++n_w_delta;
            else if (w_gev < 1.8)  ++n_w_highres;
            else                   ++n_w_dis;
        }

        // Detector PID & Michel diagnostics (non-unblinding)
        if (r_pscore1 && std::isfinite(**r_pscore1) && **r_pscore1 >= 0.0 && **r_pscore1 <= 1.0) {
            h_proton_score1.Fill(**r_pscore1);
        }
        if (r_piscore1 && std::isfinite(**r_piscore1) && **r_piscore1 >= 0.0 && **r_piscore1 <= 1.0) {
            h_pion_score1.Fill(**r_piscore1);
        }
        if (r_nmichel && **r_nmichel >= 0) {
            h_nmichel.Fill(**r_nmichel);
            if (**r_nmichel >= 1) ++n_michel_ge1;
        }
    }

    // Record cutflow bins & statistical diagonal covariance matrix in native ROOT6 format
    const std::array<int64_t, 8> cf_vals = {
        n_total, n_z, n_ap, n_minos, n_qp, n_tdead, n_theta, n_pz
    };
    for (int i = 0; i < 8; ++i) {
        h_cutflow.SetBinContent(i + 1, static_cast<double>(cf_vals[i]));
    }

    TMatrixD stat_cov_pt(kNPtBins, kNPtBins);
    stat_cov_pt.Zero();
    for (int b = 0; b < kNPtBins; ++b) {
        stat_cov_pt(b, b) = static_cast<double>(pt_counts[b]);
    }

    out_file.cd();
    h_pt_inclusive.Write();
    h_enu_reco.Write();
    h_enu_true.Write();
    h_enu_migration.Write();
    h_enu_qe.Write();
    h_enu_res.Write();
    h_enu_dis.Write();
    h_enu_coh.Write();
    h_enu_2p2h.Write();
    h_recoil_e.Write();
    h_target_bleedthrough.Write();
    h_vtx_z.Write();
    h_vtx_x.Write();
    h_vtx_y.Write();
    h_muon_pz.Write();
    h_muon_theta.Write();
    h_q2_reco.Write();
    h_q3_reco.Write();
    h_tdead.Write();
    h_detector_region.Write();
    h_w_exp.Write();
    h_proton_score1.Write();
    h_pion_score1.Write();
    h_nmichel.Write();
    h_cutflow.Write();
    h_response_24x24.Write();
    h_truth_eff_denom_24.Write();
    h_reco_24.Write();
    stat_cov_pt.Write("stat_cov_pt_inclusive");
#ifdef HAVE_PLOTUTILS
    mnv_pt_inclusive.Write();
    mnv_enu_reco.Write();
#endif
    out_file.Close();

    // Write structured JSON summary for ACDSO Wiener-SVD (+ A_C) & Gate Runner bridge
    std::ofstream jout(cfg.output_json);
    if (!jout.is_open()) {
        std::cerr << "[ERROR] Cannot write JSON summary: " << cfg.output_json << "\n";
        return 1;
    }
    const bool blinded = (!is_mc) && !(cfg.unblind_req && cfg.gates_ok);
    const int64_t sb_us_all = region_census[static_cast<int>(DetectorRegion::PlasticSideband_US)];
    const int64_t sb_ds_all = region_census[static_cast<int>(DetectorRegion::PlasticSideband_DS)];
    const int64_t sb_us_sel = selected_region_counts[static_cast<int>(DetectorRegion::PlasticSideband_US)];
    const int64_t sb_ds_sel = selected_region_counts[static_cast<int>(DetectorRegion::PlasticSideband_DS)];

    jout << std::setprecision(10)
         << "{\n"
         << "  \"harvester_backend\": \"root6_cpp\",\n"
         << "  \"root_version\": \"" << json_escape(gROOT->GetVersion()) << "\",\n"
#ifdef HAVE_PLOTUTILS
         << "  \"plotutils_mat_enabled\": true,\n"
#else
         << "  \"plotutils_mat_enabled\": false,\n"
#endif
         << "  \"sample_kind\": \"" << (is_mc ? "MC" : "DATA") << "\",\n"
         << "  \"genie_base_mc_present\": " << (genie_base_mc_present ? "true" : "false") << ",\n"
         << "  \"detector_region_mode\": \"" << json_escape(cfg.region_mode) << "\",\n"
         << "  \"blinded\": " << (blinded ? "true" : "false") << ",\n"
         << "  \"tree\": \"" << json_escape(cfg.tree_name) << "\",\n"
         << "  \"n_input_files\": " << cfg.input_files.size() << ",\n"
         << "  \"output_root\": \"" << json_escape(cfg.output_root) << "\",\n"
         << "  \"meta_pot\": {\n"
         << "    \"POT_Used\": " << pot_used << ",\n"
         << "    \"POT_Total\": " << pot_total << "\n"
         << "  },\n"
         << "  \"cutflow\": {\n"
         << "    \"total_events\": " << n_total << ",\n"
         << "    \"after_fiducial_z\": " << n_z << ",\n"
         << "    \"after_hex_apothem\": " << n_ap << ",\n"
         << "    \"after_minos_match\": " << n_minos << ",\n"
         << "    \"after_negative_charge_numu\": " << n_qp << ",\n"
         << "    \"after_deadtime_le_1\": " << n_tdead << ",\n"
         << "    \"after_muon_theta_lt_20deg\": " << n_theta << ",\n"
         << "    \"after_muon_pz_1p5_to_60gev\": " << n_pz << "\n"
         << "  },\n"
         << "  \"detector_region_census\": {\n";
    for (int r = 0; r < kNRegions; ++r) {
        jout << "    \"" << kRegionNames[r] << "\": {\"all_events\": " << region_census[r]
             << ", \"selected_events\": " << selected_region_counts[r] << "},\n";
    }
    jout << "    \"PlasticSideband_US_DS\": {\"all_events\": " << (sb_us_all + sb_ds_all)
         << ", \"selected_events\": " << (sb_us_sel + sb_ds_sel) << "}\n"
         << "  },\n"
         << "  \"inclusive_pt_counts\": {\n"
         << "    \"edges_gev_c\": [0.0, 0.25, 0.4, 0.55, 0.85, 1.25, 2.5],\n"
         << "    \"counts\": ["
         << pt_counts[0] << ", " << pt_counts[1] << ", " << pt_counts[2] << ", "
         << pt_counts[3] << ", " << pt_counts[4] << ", " << pt_counts[5] << "]\n"
         << "  },\n"
         << "  \"enu_spectrum_gev\": {\n"
         << "    \"edges_gev\": [0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0, 20.0, 50.0],\n"
         << "    \"reco_counts\": [";
    for (int b = 0; b < kNEnuBins; ++b) {
        jout << enu_reco_counts[b] << (b + 1 < kNEnuBins ? ", " : "");
    }
    jout << "],\n"
         << "    \"true_counts_mc_only\": [";
    for (int b = 0; b < kNEnuBins; ++b) {
        jout << enu_true_counts[b] << (b + 1 < kNEnuBins ? ", " : "");
    }
    jout << "]\n"
         << "  },\n"
         << "  \"recoil_e_spectrum_gev\": {\n"
         << "    \"edges_gev\": [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 10.0],\n"
         << "    \"n_valid_events\": " << n_recoil_valid << ",\n"
         << "    \"mean_gev\": " << (n_recoil_valid > 0 ? (recoil_e_sum_gev / static_cast<double>(n_recoil_valid)) : 0.0) << ",\n"
         << "    \"counts\": [";
    for (int b = 0; b < kNRecoilBins; ++b) {
        jout << recoil_counts[b] << (b + 1 < kNRecoilBins ? ", " : "");
    }
    jout << "]\n"
         << "  },\n"
         << "  \"target_bleedthrough\": {\n"
         << "    \"region_names\": [";
    for (int r = 0; r < kNRegions; ++r) {
        jout << "\"" << kRegionNames[r] << "\"" << (r + 1 < kNRegions ? ", " : "");
    }
    jout << "],\n"
         << "    \"matrix_reco_x_true\": [\n";
    for (int r = 0; r < kNRegions; ++r) {
        jout << "      [";
        for (int c = 0; c < kNRegions; ++c) {
            jout << bleedthrough_matrix[r][c] << (c + 1 < kNRegions ? ", " : "");
        }
        jout << "]" << (r + 1 < kNRegions ? ",\n" : "\n");
    }
    jout << "    ]\n"
         << "  },\n"
         << "  \"truth_tree_summary\": {\n"
         << "    \"truth_tree_present\": " << (truth_tree_present ? "true" : "false") << ",\n"
         << "    \"n_truth_entries\": " << n_truth_entries_total << ",\n"
         << "    \"n_truth_processed\": " << n_truth_processed << ",\n"
         << "    \"n_truth_signal\": " << n_truth_signal << ",\n"
         << "    \"truth_eff_denom_24\": [";
    for (int c = 0; c < kNCells; ++c) {
        jout << truth_eff_denom_24[c] << (c + 1 < kNCells ? ", " : "");
    }
    jout << "]\n"
         << "  },\n"
         << "  \"response_24x24\": {\n"
         << "    \"n_migration_entries\": " << n_response_filled << ",\n"
         << "    \"matrix_24x24\": [\n";
    for (int r = 0; r < kNCells; ++r) {
        jout << "      [";
        for (int c = 0; c < kNCells; ++c) {
            jout << response_24x24[r][c] << (c + 1 < kNCells ? ", " : "");
        }
        jout << "]" << (r + 1 < kNCells ? ",\n" : "\n");
    }
    jout << "    ]\n"
         << "  },\n"
         << "  \"genie_2_12_truth_channels\": {\n"
         << "    \"QE\": " << n_mc_qe << ",\n"
         << "    \"RES\": " << n_mc_res << ",\n"
         << "    \"DIS\": " << n_mc_dis << ",\n"
         << "    \"COH\": " << n_mc_coh << ",\n"
         << "    \"MEC_2p2h\": " << n_mc_2p2h << ",\n"
         << "    \"Other\": " << n_mc_other << "\n"
         << "  },\n"
         << "  \"mc_target_z_counts\": {\n"
         << "    \"H_Z1\": " << n_z_h << ",\n"
         << "    \"C_Z6\": " << n_z_c << ",\n"
         << "    \"O_Z8\": " << n_z_o << ",\n"
         << "    \"Fe_Z26\": " << n_z_fe << ",\n"
         << "    \"Pb_Z82\": " << n_z_pb << ",\n"
         << "    \"Other\": " << n_z_other << "\n"
         << "  },\n"
         << "  \"w_exp_regions\": {\n"
         << "    \"n_valid_w_events\": " << n_w_valid << ",\n"
         << "    \"delta_region_lt_1p4_gev\": " << n_w_delta << ",\n"
         << "    \"higher_res_region_1p4_to_1p8_gev\": " << n_w_highres << ",\n"
         << "    \"sis_dis_region_ge_1p8_gev\": " << n_w_dis << "\n"
         << "  },\n"
         << "  \"michel_diagnostics\": {\n"
         << "    \"events_with_michel_ge_1\": " << n_michel_ge1 << "\n"
         << "  }\n"
         << "}\n";
    jout.close();

    std::cout << "[ACDSO ROOT6 Harvester] Processed " << n_total << " events ("
              << n_pz << " selected, region=" << cfg.region_mode
              << ", sample=" << (is_mc ? "MC" : "DATA")
              << ", genie_base_mc_present=" << (genie_base_mc_present ? "true" : "false")
              << ", truth_signal=" << n_truth_signal
              << ", response_24x24_entries=" << n_response_filled
              << ", blinded=" << (blinded ? "true" : "false") << ")\n"
              << "  ROOT6 output: " << cfg.output_root << "\n"
              << "  JSON summary: " << cfg.output_json << "\n";
    return 0;
}
