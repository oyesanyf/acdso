// ============================================================================
// ACDSO Native C++17 ROOT6 / MAT-MINERvA Multiplicity, E_nu & Target Harvester
// ============================================================================
// Harvests MINERvA Open Data / Playlist 1A ROOT6 AnaTuples directly using
// compiled ROOT6 C++ libraries (TChain, TTreeReader, TH1D, TH2D, TMatrixD)
// with zero PyROOT dependency. When compiled with -DHAVE_PLOTUTILS=1 against
// the MINERvA Analysis Toolkit (MinervaExpt/MAT & MAT-MINERvA / PlotUtils),
// also books native PlotUtils::MnvH1D / PlotUtils::MnvH2D histograms ready
// for vertical & lateral multi-universe systematic error bands.
//
// Scientific & Physics Provenance Invariants:
//   1. GENIE 2.12 Base-Model Verification:
//      Reconstructs E_nu_reco = E_mu + E_recoil (matching CVUniverse.h) and
//      standard Data/MC cross-check kinematics (vtx x/y/z, p_||, theta_mu,
//      Q^2, q_3, E_recoil, tdead) on both DATA and MC, using chain-level
//      median MeV->GeV auto-scaling synchronized 1:1 with minerva_phase2.py.
//      On MC ONLY (when real truth branches mc_incomingE, mc_intType,
//      mc_targetZ exist), harvests true E_nu, E_nu migration, GENIE 2.12
//      interaction channels (QE=1, RES=2, DIS=3, COH=4, 2p2h=8), mc_targetZ
//      breakdown, Truth-tree efficiency denominator, target bleed-through
//      (reco_region x true_region), and real 24x24 (N_p, p_T) response matrix.
//      Sets "genie_base_mc_present": false on DATA-only files (never fabricates MC).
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
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "TBranch.h"
#include "TChain.h"
#include "TFile.h"
#include "TH1D.h"
#include "TH2D.h"
#include "TLeaf.h"
#include "TMatrixD.h"
#include "TObjArray.h"
#include "TROOT.h"
#include "TTree.h"
#include "TTreeReader.h"
#include "TTreeReaderArray.h"
#include "TTreeReaderValue.h"

#ifdef HAVE_PLOTUTILS
#include "PlotUtils/MnvH1D.h"
#include "PlotUtils/MnvH2D.h"
#endif

#ifdef HAVE_MAT_MINERVA
#include "utilities/PhysicsVariables.h"
#endif

namespace {

// Official MINERvA-101-Cross-Section constants (event/CVUniverse.h & runEventLoop.cpp)
constexpr double kMNucleonGeV     = 0.9389187;
constexpr double kMProtonGeV      = 0.938272013;
constexpr double kMMuonGeV        = 0.1056583755;
constexpr double kProtonMinKeGeV  = 0.150;  // 150 MeV frozen Pass-1 proton KE threshold (synced with minerva_final.py)
constexpr double kProtonScoreCut  = 0.23;   // Frozen Pass-1 MasterAnaDev_proton_score1 cut (synced with minerva_final.py)
constexpr double kMinZmm          = 5980.0;
constexpr double kMaxZmm          = 8422.0;
constexpr double kApothemMm       = 850.0;
constexpr double kSeamBufMm       = 25.0;   // Dead-zone buffer around passive Fe/Pb/C target seams
constexpr double kSeamOffsetMm    = 205.0;  // Target 1/2/5 seam offset along 150/30 deg axis
constexpr double kMaxThetaDeg     = 20.0;
constexpr double kMinPzGeV        = 1.5;
constexpr double kMaxPzGeV        = 60.0;
constexpr double kNumiBeamTiltRad = 0.05887;
constexpr double kBlindMinDeg     = 70.0;
constexpr double kBlindMaxDeg     = 110.0;
constexpr double kPi              = 3.14159265358979323846;
constexpr double kRadToDeg        = 180.0 / kPi;
constexpr double kDegToRad        = kPi / 180.0;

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

// ----------------------------------------------------------------------------
// Type-safe ROOT6 TTreeReader wrappers handling Double_t / Float_t / Int_t / Long64_t / Bool_t
// ----------------------------------------------------------------------------
bool has_branch(TTree* tree, const char* name) {
    return tree != nullptr && tree->GetBranch(name) != nullptr;
}

std::string resolve_first_branch(TTree* tree, const std::vector<const char*>& aliases) {
    if (tree == nullptr) return "";
    for (const char* cand : aliases) {
        if (tree->GetBranch(cand) != nullptr) {
            return std::string(cand);
        }
    }
    return "";
}

std::string branch_leaf_type(TTree* tree, const std::string& bname) {
    if (tree == nullptr || bname.empty()) return "";
    TBranch* br = tree->GetBranch(bname.c_str());
    if (br == nullptr) return "";
    if (TLeaf* lf = br->GetLeaf(bname.c_str())) {
        return lf->GetTypeName() != nullptr ? std::string(lf->GetTypeName()) : "";
    }
    if (TObjArray* leaves = br->GetListOfLeaves()) {
        if (leaves->GetEntries() > 0) {
            if (auto* lf = dynamic_cast<TLeaf*>(leaves->At(0))) {
                return lf->GetTypeName() != nullptr ? std::string(lf->GetTypeName()) : "";
            }
        }
    }
    const char* cls = br->GetClassName();
    return cls != nullptr ? std::string(cls) : "";
}

bool branch_is_array(TTree* tree, const std::string& bname) {
    if (tree == nullptr || bname.empty()) return false;
    TBranch* br = tree->GetBranch(bname.c_str());
    if (br == nullptr) return false;
    const std::string cls = br->GetClassName() != nullptr ? std::string(br->GetClassName()) : "";
    if (cls.find("vector") != std::string::npos) return true;
    if (TLeaf* lf = br->GetLeaf(bname.c_str())) {
        if (lf->GetLeafCount() != nullptr || lf->GetLenStatic() > 1) return true;
    }
    return false;
}

class FlexScalarReader {
public:
    FlexScalarReader() = default;
    FlexScalarReader(TTreeReader& reader, TTree* tree, const std::string& bname) : name_(bname) {
        if (tree == nullptr || bname.empty() || !has_branch(tree, bname.c_str())) return;
        const std::string t = branch_leaf_type(tree, bname);
        if (branch_is_array(tree, bname)) {
            if (t == "Float_t" || t == "float" || t.find("float") != std::string::npos) {
                arr_f_ = std::make_unique<TTreeReaderArray<float>>(reader, bname.c_str());
                kind_ = Kind::kFloatArr;
            } else {
                arr_d_ = std::make_unique<TTreeReaderArray<double>>(reader, bname.c_str());
                kind_ = Kind::kDoubleArr;
            }
            return;
        }
        if (t == "Float_t" || t == "float") {
            val_f_ = std::make_unique<TTreeReaderValue<float>>(reader, bname.c_str());
            kind_ = Kind::kFloat;
        } else if (t == "Int_t" || t == "int") {
            val_i_ = std::make_unique<TTreeReaderValue<int>>(reader, bname.c_str());
            kind_ = Kind::kInt;
        } else if (t == "Long64_t" || t == "long" || t == "long long") {
            val_l_ = std::make_unique<TTreeReaderValue<Long64_t>>(reader, bname.c_str());
            kind_ = Kind::kLong;
        } else if (t == "Bool_t" || t == "bool") {
            val_b_ = std::make_unique<TTreeReaderValue<bool>>(reader, bname.c_str());
            kind_ = Kind::kBool;
        } else {
            val_d_ = std::make_unique<TTreeReaderValue<double>>(reader, bname.c_str());
            kind_ = Kind::kDouble;
        }
    }

    bool bound() const { return kind_ != Kind::kNone; }
    const std::string& name() const { return name_; }

    double get_double() const {
        switch (kind_) {
            case Kind::kDouble:    return **val_d_;
            case Kind::kFloat:     return static_cast<double>(**val_f_);
            case Kind::kInt:       return static_cast<double>(**val_i_);
            case Kind::kLong:      return static_cast<double>(**val_l_);
            case Kind::kBool:      return (**val_b_) ? 1.0 : 0.0;
            case Kind::kDoubleArr: return (arr_d_->GetSize() > 0) ? (*arr_d_)[0] : std::numeric_limits<double>::quiet_NaN();
            case Kind::kFloatArr:  return (arr_f_->GetSize() > 0) ? static_cast<double>((*arr_f_)[0]) : std::numeric_limits<double>::quiet_NaN();
            case Kind::kNone:      return std::numeric_limits<double>::quiet_NaN();
        }
        return std::numeric_limits<double>::quiet_NaN();
    }

    int64_t get_int() const {
        switch (kind_) {
            case Kind::kInt:       return static_cast<int64_t>(**val_i_);
            case Kind::kLong:      return static_cast<int64_t>(**val_l_);
            case Kind::kBool:      return (**val_b_) ? 1 : 0;
            case Kind::kDouble:    return std::isfinite(**val_d_) ? static_cast<int64_t>(std::llround(**val_d_)) : -1;
            case Kind::kFloat:     return std::isfinite(**val_f_) ? static_cast<int64_t>(std::llround(**val_f_)) : -1;
            case Kind::kDoubleArr: return (arr_d_->GetSize() > 0 && std::isfinite((*arr_d_)[0])) ? static_cast<int64_t>(std::llround((*arr_d_)[0])) : -1;
            case Kind::kFloatArr:  return (arr_f_->GetSize() > 0 && std::isfinite((*arr_f_)[0])) ? static_cast<int64_t>(std::llround((*arr_f_)[0])) : -1;
            case Kind::kNone:      return -1;
        }
        return -1;
    }

private:
    enum class Kind { kNone, kDouble, kFloat, kInt, kLong, kBool, kDoubleArr, kFloatArr };
    Kind kind_ = Kind::kNone;
    std::string name_;
    std::unique_ptr<TTreeReaderValue<double>> val_d_;
    std::unique_ptr<TTreeReaderValue<float>> val_f_;
    std::unique_ptr<TTreeReaderValue<int>> val_i_;
    std::unique_ptr<TTreeReaderValue<Long64_t>> val_l_;
    std::unique_ptr<TTreeReaderValue<bool>> val_b_;
    std::unique_ptr<TTreeReaderArray<double>> arr_d_;
    std::unique_ptr<TTreeReaderArray<float>> arr_f_;
};

class FlexDoubleArrayReader {
public:
    FlexDoubleArrayReader() = default;
    FlexDoubleArrayReader(TTreeReader& reader, TTree* tree, const std::string& bname) : name_(bname) {
        if (tree == nullptr || bname.empty() || !has_branch(tree, bname.c_str())) return;
        const std::string t = branch_leaf_type(tree, bname);
        if (t == "Float_t" || t == "float" || t.find("float") != std::string::npos) {
            arr_f_ = std::make_unique<TTreeReaderArray<float>>(reader, bname.c_str());
            kind_ = Kind::kFloat;
        } else {
            arr_d_ = std::make_unique<TTreeReaderArray<double>>(reader, bname.c_str());
            kind_ = Kind::kDouble;
        }
    }

    bool bound() const { return kind_ != Kind::kNone; }
    std::size_t size() const {
        if (kind_ == Kind::kDouble) return arr_d_->GetSize();
        if (kind_ == Kind::kFloat)  return arr_f_->GetSize();
        return 0;
    }
    double at(std::size_t i) const {
        if (kind_ == Kind::kDouble) return (*arr_d_)[i];
        if (kind_ == Kind::kFloat)  return static_cast<double>((*arr_f_)[i]);
        return std::numeric_limits<double>::quiet_NaN();
    }

private:
    enum class Kind { kNone, kDouble, kFloat };
    Kind kind_ = Kind::kNone;
    std::string name_;
    std::unique_ptr<TTreeReaderArray<double>> arr_d_;
    std::unique_ptr<TTreeReaderArray<float>> arr_f_;
};

class FlexIntArrayReader {
public:
    FlexIntArrayReader() = default;
    FlexIntArrayReader(TTreeReader& reader, TTree* tree, const std::string& bname) : name_(bname) {
        if (tree == nullptr || bname.empty() || !has_branch(tree, bname.c_str())) return;
        const std::string t = branch_leaf_type(tree, bname);
        if (t == "Long64_t" || t.find("long") != std::string::npos) {
            arr_l_ = std::make_unique<TTreeReaderArray<Long64_t>>(reader, bname.c_str());
            kind_ = Kind::kLong;
        } else {
            arr_i_ = std::make_unique<TTreeReaderArray<int>>(reader, bname.c_str());
            kind_ = Kind::kInt;
        }
    }

    bool bound() const { return kind_ != Kind::kNone; }
    std::size_t size() const {
        if (kind_ == Kind::kInt)  return arr_i_->GetSize();
        if (kind_ == Kind::kLong) return arr_l_->GetSize();
        return 0;
    }
    int64_t at(std::size_t i) const {
        if (kind_ == Kind::kInt)  return static_cast<int64_t>((*arr_i_)[i]);
        if (kind_ == Kind::kLong) return static_cast<int64_t>((*arr_l_)[i]);
        return 0;
    }

private:
    enum class Kind { kNone, kInt, kLong };
    Kind kind_ = Kind::kNone;
    std::string name_;
    std::unique_ptr<TTreeReaderArray<int>> arr_i_;
    std::unique_ptr<TTreeReaderArray<Long64_t>> arr_l_;
};

// Compute exact median over a small sample vector
double median_of(std::vector<double>& vals) {
    if (vals.empty()) return 0.0;
    const std::size_t mid = vals.size() / 2;
    std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid), vals.end());
    double m = vals[mid];
    if (vals.size() % 2 == 0) {
        const auto max_lo = *std::max_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid));
        m = 0.5 * (m + max_lo);
    }
    return m;
}

struct ChainUnitScales {
    double lepton_e_scale       = 1.0;
    double recoil_e_scale       = 1.0;
    double q2_scale             = 1.0;
    double w_scale              = 1.0;
    double mc_enu_scale         = 1.0;
    double mc_lep_scale         = 1.0;
    double mc_fse_scale         = 1.0;
    double proton_ke_to_mev     = 1.0;
    double sec_proton_ke_to_mev = 1.0;
    bool   theta_is_rad         = true;
    bool   proton_theta_is_rad  = true;
    bool   sec_proton_theta_is_rad = true;
};

ChainUnitScales probe_tree_unit_scales(
    TTree* tree,
    const std::string& b_recoil,
    const std::string& b_q2,
    const std::string& b_w,
    const std::string& b_theta
) {
    ChainUnitScales sc;
    if (tree == nullptr) return sc;
    TTreeReader probe_reader(tree);

    FlexDoubleArrayReader p_lep(probe_reader, tree, "MasterAnaDev_leptonE");
    FlexScalarReader p_rec(probe_reader, tree, b_recoil);
    FlexScalarReader p_q2(probe_reader, tree, b_q2);
    FlexScalarReader p_w(probe_reader, tree, b_w);
    FlexScalarReader p_th(probe_reader, tree, b_theta);
    FlexScalarReader p_mc_enu(probe_reader, tree, "mc_incomingE");
    FlexDoubleArrayReader p_mc_lep(probe_reader, tree, "mc_primFSLepton");
    FlexDoubleArrayReader p_mc_fse(probe_reader, tree, "mc_FSPartE");
    FlexScalarReader p_pke(probe_reader, tree, "MasterAnaDev_proton_T_fromdEdx");
    FlexScalarReader p_pth(probe_reader, tree, "MasterAnaDev_proton_theta_fromdEdx");
    FlexDoubleArrayReader p_sec_pke(probe_reader, tree, "MasterAnaDev_sec_protons_T_fromdEdx");
    FlexDoubleArrayReader p_sec_pth(probe_reader, tree, "MasterAnaDev_sec_protons_theta_fromdEdx");

    std::vector<double> v_lep, v_rec, v_q2, v_w, v_th, v_mc_enu, v_mc_lep, v_mc_fse;
    std::vector<double> v_pke, v_pth, v_sec_pke, v_sec_pth;
    v_lep.reserve(512);
    v_rec.reserve(512);
    v_q2.reserve(512);
    v_w.reserve(512);
    v_th.reserve(512);
    v_mc_enu.reserve(512);
    v_mc_lep.reserve(512);
    v_mc_fse.reserve(512);
    v_pke.reserve(512);
    v_pth.reserve(512);
    v_sec_pke.reserve(512);
    v_sec_pth.reserve(512);

    int sampled = 0;
    while (probe_reader.Next() && sampled < 512) {
        ++sampled;
        if (p_lep.bound() && p_lep.size() >= 4) {
            const double v = std::abs(p_lep.at(3));
            if (std::isfinite(v) && v > 0.0) v_lep.push_back(v);
        }
        if (p_rec.bound()) {
            const double v = std::abs(p_rec.get_double());
            if (std::isfinite(v) && v > 0.0) v_rec.push_back(v);
        }
        if (p_q2.bound()) {
            const double v = p_q2.get_double();
            if (std::isfinite(v) && v > 0.0) v_q2.push_back(v);
        }
        if (p_w.bound()) {
            const double v = p_w.get_double();
            if (std::isfinite(v) && v > 0.0) v_w.push_back(v);
        }
        if (p_th.bound()) {
            const double v = p_th.get_double();
            if (std::isfinite(v) && v >= 0.0) v_th.push_back(v);
        }
        if (p_mc_enu.bound()) {
            const double v = std::abs(p_mc_enu.get_double());
            if (std::isfinite(v) && v > 0.0) v_mc_enu.push_back(v);
        }
        if (p_mc_lep.bound() && p_mc_lep.size() >= 4) {
            const double v = std::abs(p_mc_lep.at(3));
            if (std::isfinite(v) && v > 0.0) v_mc_lep.push_back(v);
        }
        if (p_mc_fse.bound() && p_mc_fse.size() > 0 && v_mc_fse.size() < 512) {
            const double v = std::abs(p_mc_fse.at(0));
            if (std::isfinite(v) && v > 0.0) v_mc_fse.push_back(v);
        }
        if (p_pke.bound()) {
            const double v = p_pke.get_double();
            if (std::isfinite(v) && v > 0.0 && v < 1e6) v_pke.push_back(v);
        }
        if (p_pth.bound()) {
            const double v = p_pth.get_double();
            if (std::isfinite(v) && v >= 0.0 && v < 1000.0) v_pth.push_back(v);
        }
        if (p_sec_pke.bound() && p_sec_pke.size() > 0 && v_sec_pke.size() < 512) {
            for (std::size_t k = 0; k < p_sec_pke.size() && v_sec_pke.size() < 512; ++k) {
                const double v = p_sec_pke.at(k);
                if (std::isfinite(v) && v > 0.0 && v < 1e6) v_sec_pke.push_back(v);
            }
        }
        if (p_sec_pth.bound() && p_sec_pth.size() > 0 && v_sec_pth.size() < 512) {
            for (std::size_t k = 0; k < p_sec_pth.size() && v_sec_pth.size() < 512; ++k) {
                const double v = p_sec_pth.at(k);
                if (std::isfinite(v) && v >= 0.0 && v < 1000.0) v_sec_pth.push_back(v);
            }
        }
    }

    if (!v_lep.empty()     && median_of(v_lep)     > 50.0)  sc.lepton_e_scale       = 1e-3;
    if (!v_rec.empty()     && median_of(v_rec)     > 50.0)  sc.recoil_e_scale       = 1e-3;
    if (!v_q2.empty()      && median_of(v_q2)      > 500.0) sc.q2_scale             = 1e-6;
    if (!v_w.empty()       && median_of(v_w)       > 50.0)  sc.w_scale              = 1e-3;
    if (!v_mc_enu.empty()  && median_of(v_mc_enu)  > 50.0)  sc.mc_enu_scale         = 1e-3;
    if (!v_mc_lep.empty()  && median_of(v_mc_lep)  > 50.0)  sc.mc_lep_scale         = 1e-3;
    if (!v_mc_fse.empty()  && median_of(v_mc_fse)  > 50.0)  sc.mc_fse_scale         = 1e-3;
    if (!v_pke.empty()     && median_of(v_pke)     < 15.0)  sc.proton_ke_to_mev     = 1000.0;
    if (!v_sec_pke.empty() && median_of(v_sec_pke) < 15.0)  sc.sec_proton_ke_to_mev = 1000.0;
    if (!v_th.empty()) {
        sc.theta_is_rad = (b_theta == "muon_theta" || b_theta == "muon_theta_allNodes" ||
                           median_of(v_th) <= kPi + 0.1);
    }
    if (!v_pth.empty()) {
        sc.proton_theta_is_rad = (median_of(v_pth) <= kPi + 0.1);
    }
    if (!v_sec_pth.empty()) {
        sc.sec_proton_theta_is_rad = (median_of(v_sec_pth) <= kPi + 0.1);
    }
    return sc;
}

struct Config {
    std::vector<std::string> input_files;
    std::string playlist_txt;
    std::string tree_name         = "MasterAnaDev";
    std::string region_mode       = "tracker_ch";  // tracker_ch | nuclear_targets | all
    std::string output_root       = "harvested_minerva.root";
    std::string output_json       = "harvest_summary.json";
    int64_t     max_events        = -1;
    double      proton_ke_min_mev = kProtonMinKeGeV * 1000.0;
    double      proton_score_cut  = kProtonScoreCut;
    bool        unblind_req       = false;
    bool        gates_ok          = false;
    bool        enable_mt         = true;
};

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "  --input <file.root>        Input ROOT6 AnaTuple (repeatable)\n"
        << "  --playlist <list.txt>      Text file with one ROOT6 file/URL per line\n"
        << "  --tree <name>              TTree name (default: MasterAnaDev)\n"
        << "  --region <mode>            Detector region: tracker_ch (default) | nuclear_targets | all\n"
        << "  --output-root <file.root>  Output ROOT6 file with TH1D/TH2D/TMatrixD (+ PlotUtils MnvH1D/MnvH2D)\n"
        << "  --output-json <file.json>  Output JSON summary for ACDSO bridge\n"
        << "  --max-events <N>           Cap events processed (-1 = all)\n"
        << "  --proton-ke-min-mev <MeV>  Proton KE threshold in MeV (default: 150.0)\n"
        << "  --proton-score-cut <val>   MasterAnaDev_proton_score1 cut (default: 0.23)\n"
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
        } else if (a == "--proton-ke-min-mev") {
            cfg.proton_ke_min_mev = std::stod(need(a));
        } else if (a == "--proton-score-cut") {
            cfg.proton_score_cut = std::stod(need(a));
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

    // Validate multi-file chain entry count up front via native ROOT6 TChain
    TChain ana_chain(cfg.tree_name.c_str());
    TChain truth_chain("Truth");
    for (const auto& f : cfg.input_files) {
        ana_chain.Add(f.c_str());
    }

    const int64_t total_entries = ana_chain.GetEntries();
    if (total_entries <= 0) {
        std::cerr << "[ERROR] TChain '" << cfg.tree_name << "' contains 0 entries.\n";
        return 1;
    }

    // Track chain-wide provenance across heterogeneous multi-file playlists
    bool is_mc = false;
    bool any_data_file = false;
    bool genie_base_mc_present = false;
    int64_t n_truth_entries_total = 0;
    int64_t files_processed = 0;
    int64_t files_with_truth_tree = 0;
    double pot_used = 0.0;
    double pot_total = 0.0;
    std::string b_recoil_summary;
    std::string b_q2_summary;
    std::string b_w_summary;
    std::string b_theta_summary;
    std::string b_cvwgt_summary;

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
    // Native MAT / MAT-MINERvA PlotUtils::MnvH1D & MnvH2D containers ready for systematic bands
    PlotUtils::MnvH1D mnv_pt_inclusive("mnv_pt_inclusive", "MAT Inclusive Muon p_{T};p_{T,#mu} (GeV/c);Events", kNPtBins, kPtEdges.data());
    PlotUtils::MnvH1D mnv_enu_reco("mnv_enu_reco", "MAT Reconstructed E_{#nu};E_{#nu,reco} (GeV);Events", kNEnuBins, kEnuEdges.data());
    PlotUtils::MnvH1D mnv_recoil_e("mnv_recoil_e", "MAT Recoil Energy E_{recoil};E_{recoil} (GeV);Events", kNRecoilBins, kRecoilEdges.data());
    PlotUtils::MnvH1D mnv_w_exp("mnv_w_exp", "MAT Hadronic Invariant Mass W_{exp};W_{exp} (GeV);Events", 60, 0.6, 3.6);
    PlotUtils::MnvH2D mnv_response_24x24("mnv_response_24x24", "MAT 24x24 Joint (N, p_{T}) Response Matrix;True Cell;Reco Cell", kNCells, 0.0, kNCells, kNCells, 0.0, kNCells);
    PlotUtils::MnvH2D mnv_enu_migration("mnv_enu_migration", "MAT E_{#nu} Migration Matrix;E_{#nu,true} (GeV);E_{#nu,reco} (GeV)", kNEnuBins, kEnuEdges.data(), kNEnuBins, kEnuEdges.data());
    PlotUtils::MnvH2D mnv_target_bleedthrough(
        "mnv_target_bleedthrough",
        "MAT Nuclear Target Reco vs True Region Bleed-Through;True Region;Reco Region",
        kNRegions, 0.5, kNRegions + 0.5,
        kNRegions, 0.5, kNRegions + 0.5
    );
    for (int r = 0; r < kNRegions; ++r) {
        mnv_target_bleedthrough.GetXaxis()->SetBinLabel(r + 1, kRegionNames[r]);
        mnv_target_bleedthrough.GetYaxis()->SetBinLabel(r + 1, kRegionNames[r]);
    }
#endif

    // ------------------------------------------------------------------------
    // Accumulators shared across all input files (heterogeneous multi-file safe)
    // ------------------------------------------------------------------------
    int64_t n_truth_processed = 0;
    int64_t n_truth_signal = 0;
    std::array<int64_t, kNCells> truth_eff_denom_24{};
    std::array<int64_t, kNCells> reco_24_counts{};
    truth_eff_denom_24.fill(0);
    reco_24_counts.fill(0);

    int64_t n_total = 0, n_z = 0, n_ap = 0, n_minos = 0, n_qp = 0, n_tdead = 0, n_theta = 0, n_pz = 0;
    int64_t n_w_valid = 0, n_w_delta = 0, n_w_highres = 0, n_w_dis = 0;
    int64_t n_michel_ge1 = 0;
    int64_t n_mc_qe = 0, n_mc_res = 0, n_mc_dis = 0, n_mc_coh = 0, n_mc_2p2h = 0, n_mc_other = 0;
    int64_t n_z_h = 0, n_z_c = 0, n_z_o = 0, n_z_fe = 0, n_z_pb = 0, n_z_other = 0;
    int64_t n_response_filled = 0;
    double recoil_e_sum_gev = 0.0;
    double cv_weight_sum_selected = 0.0;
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

    // ------------------------------------------------------------------------
    // Per-file streaming loop: resolves branches & unit scales independently
    // per file so heterogeneous playlists (differing optional proton branches
    // or leaf types across subruns) never abort TTreeReader proxy notification.
    // ------------------------------------------------------------------------
    for (const auto& fpath : cfg.input_files) {
        std::unique_ptr<TFile> in_f(TFile::Open(fpath.c_str(), "READ"));
        if (!in_f || in_f->IsZombie()) {
            std::cerr << "[ERROR] Cannot open input ROOT6 file: " << fpath << "\n";
            return 1;
        }
        ++files_processed;

        // Accumulate Meta POT_Used and POT_Total if Meta tree exists in this file
        if (auto* mtree = dynamic_cast<TTree*>(in_f->Get("Meta"))) {
            if (mtree->GetEntries() > 0) {
                TTreeReader meta_reader(mtree);
                FlexScalarReader r_pot_used(meta_reader, mtree, "POT_Used");
                FlexScalarReader r_pot_total(meta_reader, mtree, "POT_Total");
                while (meta_reader.Next()) {
                    if (r_pot_used.bound()) {
                        const double pu = r_pot_used.get_double();
                        if (std::isfinite(pu)) pot_used += pu;
                    }
                    if (r_pot_total.bound()) {
                        const double pt = r_pot_total.get_double();
                        if (std::isfinite(pt)) pot_total += pt;
                    }
                }
            }
        }

        auto* ana_tree = dynamic_cast<TTree*>(in_f->Get(cfg.tree_name.c_str()));
        if (ana_tree == nullptr || ana_tree->GetEntries() <= 0) {
            continue;
        }

        const bool has_mc_incomingE = has_branch(ana_tree, "mc_incomingE");
        const bool has_mc_intType   = has_branch(ana_tree, "mc_intType");
        const bool has_mc_targetZ   = has_branch(ana_tree, "mc_targetZ");
        const bool file_is_mc = has_mc_incomingE ||
                                has_branch(ana_tree, "mc_primFSLepton") ||
                                has_branch(ana_tree, "mc_FSPartPDG");
        const bool file_genie_base = has_mc_incomingE && has_mc_intType && has_mc_targetZ;
        if (file_is_mc) {
            is_mc = true;
        } else {
            any_data_file = true;
        }
        if (file_genie_base) {
            genie_base_mc_present = true;
        }

        // Resolve branch aliases matching MASTERANADEV_BRANCH_ALIASES in minerva_phase2.py 1:1
        const std::string b_minos = resolve_first_branch(ana_tree, {
            "isMinosMatchTrack", "minos_match_track"
        });
        const std::string b_qp = resolve_first_branch(ana_tree, {
            "MasterAnaDev_minos_trk_qp", "minos_trk_qp", "qp"
        });
        const std::string b_tdead = resolve_first_branch(ana_tree, {
            "phys_n_dead_discr_pair_upstream_prim_track_proj", "tdead"
        });
        const std::string b_theta = resolve_first_branch(ana_tree, {
            "muon_theta", "muon_theta_allNodes", "MasterAnaDev_muon_theta", "thetamu_deg"
        });
        const std::string b_recoil = resolve_first_branch(ana_tree, {
            "recoilE_SplineCorrected", "MasterAnaDev_recoil_E", "MasterAnaDev_hadron_recoil_CCInc",
            "MasterAnaDev_hadron_recoil", "recoil_summed_energy", "recoil_E", "Erecoil"
        });
        const std::string b_q2 = resolve_first_branch(ana_tree, {
            "qsquared_recoil", "MasterAnaDev_Q2_Inclusive", "MasterAnaDev_Q2", "Q2_reco", "q2_reco"
        });
        const std::string b_w = resolve_first_branch(ana_tree, {
            "MasterAnaDev_W", "W_exp", "reco_W", "Wexp", "MasterAnaDev_Wexp"
        });
        const std::string b_cvwgt = resolve_first_branch(ana_tree, {
            "mc_cvweight_total", "mc_cvweight_totalFlux", "mc_ppfx1_cvweight"
        });

        if (b_recoil_summary.empty() && !b_recoil.empty()) b_recoil_summary = b_recoil;
        if (b_q2_summary.empty()     && !b_q2.empty())     b_q2_summary     = b_q2;
        if (b_w_summary.empty()      && !b_w.empty())      b_w_summary      = b_w;
        if (b_theta_summary.empty()  && !b_theta.empty())  b_theta_summary  = b_theta;
        if (b_cvwgt_summary.empty()  && !b_cvwgt.empty())  b_cvwgt_summary  = b_cvwgt;

        const ChainUnitScales unit_scales = probe_tree_unit_scales(
            ana_tree, b_recoil, b_q2, b_w, b_theta
        );

        // Step 1 (per-file): Read Truth tree efficiency denominator (if present on MC)
        if (file_is_mc) {
            if (auto* ttree = dynamic_cast<TTree*>(in_f->Get("Truth"))) {
                const int64_t f_truth_entries = ttree->GetEntries();
                if (f_truth_entries > 0) {
                    truth_chain.Add(fpath.c_str());
                    ++files_with_truth_tree;
                    n_truth_entries_total += f_truth_entries;
                    const ChainUnitScales truth_scales = probe_tree_unit_scales(
                        ttree, "", "", "", ""
                    );
                    const double t_lep_scale = (truth_scales.mc_lep_scale != 1.0)
                        ? truth_scales.mc_lep_scale
                        : unit_scales.mc_lep_scale;
                    const double t_fse_scale = (truth_scales.mc_fse_scale != 1.0)
                        ? truth_scales.mc_fse_scale
                        : unit_scales.mc_fse_scale;

                    TTreeReader t_reader(ttree);
                    FlexDoubleArrayReader tr_vtx(t_reader, ttree, "mc_vtx");
                    FlexScalarReader tr_current(t_reader, ttree, "mc_current");
                    FlexScalarReader tr_incoming(t_reader, ttree, "mc_incoming");
                    FlexDoubleArrayReader tr_primlep(t_reader, ttree, "mc_primFSLepton");
                    FlexIntArrayReader tr_fspdg(t_reader, ttree, "mc_FSPartPDG");
                    FlexDoubleArrayReader tr_fse(t_reader, ttree, "mc_FSPartE");
                    FlexDoubleArrayReader tr_fspx(t_reader, ttree, "mc_FSPartPx");
                    FlexDoubleArrayReader tr_fspy(t_reader, ttree, "mc_FSPartPy");
                    FlexDoubleArrayReader tr_fspz(t_reader, ttree, "mc_FSPartPz");

                    while (t_reader.Next()) {
                        if (cfg.max_events >= 0 && n_truth_processed >= cfg.max_events) break;
                        ++n_truth_processed;

                        if (tr_current.bound() && tr_current.get_int() != 1) continue;
                        if (tr_incoming.bound() && tr_incoming.get_int() != 14) continue;
                        if (tr_vtx.bound() && tr_vtx.size() >= 3) {
                            const DetectorRegion t_reg = classify_detector_region(tr_vtx.at(0), tr_vtx.at(1), tr_vtx.at(2));
                            if (!region_passes_mode(t_reg, cfg.region_mode)) continue;
                        }
                        if (!tr_primlep.bound() || tr_primlep.size() < 4) continue;
                        double px = 0.0, py = 0.0, pz = 0.0;
                        rotate_detector_to_beam(tr_primlep.at(0) * t_lep_scale, tr_primlep.at(1) * t_lep_scale, tr_primlep.at(2) * t_lep_scale, px, py, pz);
                        const double pmag = std::sqrt(std::max(0.0, px * px + py * py + pz * pz));
                        const double pt = std::sqrt(std::max(0.0, px * px + py * py));
                        const double theta_deg = (pmag > 0.0) ? (std::acos(std::clamp(pz / pmag, -1.0, 1.0)) * kRadToDeg) : 999.0;
                        if (!std::isfinite(theta_deg) || theta_deg >= kMaxThetaDeg) continue;
                        if (!std::isfinite(pz) || pz <= kMinPzGeV || pz >= kMaxPzGeV) continue;
                        const int pt_bin = find_pt_bin(pt);
                        if (pt_bin < 0) continue;

                        int n_p_true = 0;
                        if (tr_fspdg.bound() && tr_fse.bound()) {
                            const std::size_t n_fs = std::min(tr_fspdg.size(), tr_fse.size());
                            for (std::size_t idx = 0; idx < n_fs; ++idx) {
                                if (tr_fspdg.at(idx) != 2212) continue;
                                const double e_gev = tr_fse.at(idx) * t_fse_scale;
                                const double ke_gev = e_gev - kMProtonGeV;
                                if (!std::isfinite(ke_gev) || ke_gev <= cfg.proton_ke_min_mev * 1e-3) continue;
                                if (tr_fspx.bound() && tr_fspy.bound() && tr_fspz.bound() &&
                                    tr_fspx.size() > idx && tr_fspy.size() > idx && tr_fspz.size() > idx) {
                                    double hpx = 0.0, hpy = 0.0, hpz = 0.0;
                                    rotate_detector_to_beam(tr_fspx.at(idx), tr_fspy.at(idx), tr_fspz.at(idx), hpx, hpy, hpz);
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
            }
        }

        // Step 2 (per-file): Stream MasterAnaDev reconstructed tree
        if (cfg.max_events >= 0 && n_total >= cfg.max_events) {
            continue;
        }
        TTreeReader reader(ana_tree);
        FlexDoubleArrayReader r_vtx(reader, ana_tree, "vtx");
        FlexDoubleArrayReader r_leptonE(reader, ana_tree, "MasterAnaDev_leptonE");
        FlexScalarReader r_minos(reader, ana_tree, b_minos);
        FlexScalarReader r_qp(reader, ana_tree, b_qp);
        FlexScalarReader r_tdead(reader, ana_tree, b_tdead);
        FlexScalarReader r_theta(reader, ana_tree, b_theta);
        FlexScalarReader r_w(reader, ana_tree, b_w);
        FlexScalarReader r_recoilE(reader, ana_tree, b_recoil);
        FlexScalarReader r_q2_recoil(reader, ana_tree, b_q2);
        FlexScalarReader r_cvwgt(reader, ana_tree, b_cvwgt);
        FlexScalarReader r_pscore1(reader, ana_tree, "MasterAnaDev_proton_score1");
        FlexScalarReader r_pT_dedx(reader, ana_tree, "MasterAnaDev_proton_T_fromdEdx");
        FlexScalarReader r_pth_dedx(reader, ana_tree, "MasterAnaDev_proton_theta_fromdEdx");
        FlexScalarReader r_pE_birks(reader, ana_tree, "MasterAnaDev_proton_E_Birks_bias");
        FlexScalarReader r_ps1_birks(reader, ana_tree, "MasterAnaDev_proton_score1_Birks_bias");
        FlexDoubleArrayReader r_sec_pT(reader, ana_tree, "MasterAnaDev_sec_protons_T_fromdEdx");
        FlexDoubleArrayReader r_sec_pth(reader, ana_tree, "MasterAnaDev_sec_protons_theta_fromdEdx");
        FlexDoubleArrayReader r_sec_ps1(reader, ana_tree, "MasterAnaDev_sec_protons_proton_scores1");
        FlexScalarReader r_piscore1(reader, ana_tree, "MasterAnaDev_pion_score1");
        FlexScalarReader r_nmichel(reader, ana_tree, "improved_nmichel");
        FlexScalarReader r_n_short_p(reader, ana_tree, "n_anchored_short_trk_prongs");

        // GENIE 2.12 MC truth branches (strictly bound only when present in MC AnaTuples)
        FlexScalarReader r_mc_enu(reader, ana_tree, "mc_incomingE");
        FlexScalarReader r_mc_intType(reader, ana_tree, "mc_intType");
        FlexScalarReader r_mc_targetZ(reader, ana_tree, "mc_targetZ");
        FlexScalarReader r_mc_current(reader, ana_tree, "mc_current");
        FlexScalarReader r_mc_incoming(reader, ana_tree, "mc_incoming");
        FlexDoubleArrayReader r_mc_vtx(reader, ana_tree, "mc_vtx");
        FlexDoubleArrayReader r_mc_primlep(reader, ana_tree, "mc_primFSLepton");
        FlexIntArrayReader r_mc_fspdg(reader, ana_tree, "mc_FSPartPDG");
        FlexDoubleArrayReader r_mc_fse(reader, ana_tree, "mc_FSPartE");
        FlexDoubleArrayReader r_mc_fspx(reader, ana_tree, "mc_FSPartPx");
        FlexDoubleArrayReader r_mc_fspy(reader, ana_tree, "mc_FSPartPy");
        FlexDoubleArrayReader r_mc_fspz(reader, ana_tree, "mc_FSPartPz");

        while (reader.Next()) {
            if (cfg.max_events >= 0 && n_total >= cfg.max_events) break;
            ++n_total;

        // Classify full MINERvA detector region BEFORE applying the fiducial region filter
        double vx = 0.0, vy = 0.0, vz = 0.0;
        DetectorRegion reg = DetectorRegion::TrackerCH;
        if (r_vtx.bound() && r_vtx.size() >= 3) {
            vx = r_vtx.at(0);
            vy = r_vtx.at(1);
            vz = r_vtx.at(2);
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
        if (r_minos.bound() && r_minos.get_int() != 1) continue;
        ++n_minos;

        // Cut 4: Negative muon charge (nu_mu FHC)
        if (r_qp.bound()) {
            const double qp = r_qp.get_double();
            if (!std::isfinite(qp) || qp >= 0.0) continue;
        }
        ++n_qp;

        // Cut 5: Dead time <= 1
        if (r_tdead.bound()) {
            const double td = r_tdead.get_double();
            if (std::isfinite(td)) h_tdead.Fill(td);
            if (!std::isfinite(td) || td > 1.0) continue;
        }
        ++n_tdead;

        // Muon kinematics (chain-level MeV -> GeV scaling matching minerva_phase2.py 1:1)
        double emu_gev = std::numeric_limits<double>::quiet_NaN();
        double pt_gev = std::numeric_limits<double>::quiet_NaN();
        double pz_gev = std::numeric_limits<double>::quiet_NaN();
        double theta_deg = std::numeric_limits<double>::quiet_NaN();
        if (r_leptonE.bound() && r_leptonE.size() >= 4) {
            const double scale = unit_scales.lepton_e_scale;
            double px = 0.0, py = 0.0, pz = 0.0;
            rotate_detector_to_beam(r_leptonE.at(0) * scale, r_leptonE.at(1) * scale, r_leptonE.at(2) * scale, px, py, pz);
            emu_gev = r_leptonE.at(3) * scale;
            const double pmag = std::sqrt(std::max(0.0, px * px + py * py + pz * pz));
            pt_gev = std::sqrt(std::max(0.0, px * px + py * py));
            pz_gev = pz;
            if (pmag > 0.0) {
                theta_deg = std::acos(std::clamp(pz / pmag, -1.0, 1.0)) * kRadToDeg;
            }
        }
        if (r_theta.bound()) {
            const double th_raw = r_theta.get_double();
            if (std::isfinite(th_raw) && th_raw >= 0.0) {
                const double th_rad = unit_scales.theta_is_rad ? th_raw : (th_raw * kDegToRad);
                theta_deg = th_rad * kRadToDeg;
                if (std::isfinite(emu_gev) && emu_gev > kMMuonGeV) {
                    const double pmu_tot = std::sqrt(std::max(0.0, emu_gev * emu_gev - kMMuonGeV * kMMuonGeV));
                    if (pmu_tot > 0.0) {
                        pt_gev = pmu_tot * std::sin(th_rad);
                        pz_gev = pmu_tot * std::cos(th_rad);
                    }
                }
            }
        }

        // Cut 6a & 6b: theta_mu < 20 deg and 1.5 < p_parallel < 60 GeV/c
        if (!std::isfinite(theta_deg) || theta_deg >= kMaxThetaDeg) continue;
        ++n_theta;
        if (!std::isfinite(pz_gev) || pz_gev <= kMinPzGeV || pz_gev >= kMaxPzGeV) continue;
        ++n_pz;
        ++selected_region_counts[static_cast<int>(reg)];

        double ev_cv_w = 1.0;
        if (file_is_mc && r_cvwgt.bound()) {
            const double w_cand = r_cvwgt.get_double();
            if (std::isfinite(w_cand) && w_cand >= 0.0) ev_cv_w = w_cand;
        }
        cv_weight_sum_selected += ev_cv_w;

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
        double e_had_gev = std::numeric_limits<double>::quiet_NaN();
        bool has_valid_recoil = false;
        if (r_recoilE.bound()) {
            const double raw_rec = r_recoilE.get_double();
            if (std::isfinite(raw_rec)) {
                e_had_gev = std::max(0.0, raw_rec * unit_scales.recoil_e_scale);
                has_valid_recoil = true;
                h_recoil_e.Fill(e_had_gev);
#ifdef HAVE_PLOTUTILS
                mnv_recoil_e.Fill(e_had_gev);
#endif
                recoil_e_sum_gev += e_had_gev;
                ++n_recoil_valid;
                for (int b = 0; b < kNRecoilBins; ++b) {
                    if (e_had_gev >= kRecoilEdges[b] && e_had_gev < kRecoilEdges[b + 1]) {
                        ++recoil_counts[b];
                        break;
                    }
                }
            }
        }

        const double enu_reco_gev = (std::isfinite(emu_gev) && has_valid_recoil)
            ? (emu_gev + e_had_gev)
            : std::numeric_limits<double>::quiet_NaN();
#ifdef HAVE_MAT_MINERVA
        const double q2_kin = (std::isfinite(enu_reco_gev) && std::isfinite(emu_gev))
            ? (PlotUtils::qSquared(enu_reco_gev * 1000.0, emu_gev * 1000.0, theta_deg * kDegToRad, kMMuonGeV * 1000.0) * 1e-6)
            : std::numeric_limits<double>::quiet_NaN();
#else
        const double q2_kin = (std::isfinite(enu_reco_gev) && std::isfinite(emu_gev))
            ? (4.0 * enu_reco_gev * emu_gev * std::pow(std::sin(0.5 * theta_deg * kDegToRad), 2))
            : std::numeric_limits<double>::quiet_NaN();
#endif
        double q2_gev2 = q2_kin;
        if (r_q2_recoil.bound()) {
            const double q2_raw = r_q2_recoil.get_double();
            if (std::isfinite(q2_raw) && q2_raw >= 0.0) {
                q2_gev2 = q2_raw * unit_scales.q2_scale;
            }
        }
        const double q3_gev = (std::isfinite(q2_gev2) && has_valid_recoil)
            ? std::sqrt(std::max(0.0, q2_gev2 + e_had_gev * e_had_gev))
            : std::numeric_limits<double>::quiet_NaN();

        if (std::isfinite(enu_reco_gev) && enu_reco_gev > 0.0) {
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
        // Uses tree-level median unit detection (proton_ke_to_mev, proton_theta_is_rad) to prevent
        // forward degree angles (<= 3.2 deg) from being misclassified into the 70-110 deg blind zone.
        int n_p_reco = 0;
        if (r_pT_dedx.bound()) {
            const double p_ke_mev = r_pT_dedx.get_double() * unit_scales.proton_ke_to_mev;
            const double p_sc = r_pscore1.bound() ? r_pscore1.get_double() : -1.0;
            double p_th_deg = 0.0;
            if (r_pth_dedx.bound()) {
                const double raw_pth = r_pth_dedx.get_double();
                if (std::isfinite(raw_pth) && raw_pth >= 0.0 && raw_pth < 1000.0) {
                    p_th_deg = unit_scales.proton_theta_is_rad ? (raw_pth * kRadToDeg) : raw_pth;
                }
            }
            const bool p_in_blind = (p_th_deg >= kBlindMinDeg && p_th_deg <= kBlindMaxDeg);
            if (std::isfinite(p_ke_mev) && p_ke_mev > cfg.proton_ke_min_mev && !p_in_blind &&
                std::isfinite(p_sc) && p_sc >= cfg.proton_score_cut) {
                ++n_p_reco;
            }
            if (r_sec_pT.bound() && r_sec_ps1.bound()) {
                const std::size_t n_sec = std::min(r_sec_pT.size(), r_sec_ps1.size());
                for (std::size_t s_i = 0; s_i < n_sec; ++s_i) {
                    const double s_ke = r_sec_pT.at(s_i) * unit_scales.sec_proton_ke_to_mev;
                    const double s_sc = r_sec_ps1.at(s_i);
                    double s_th_deg = 0.0;
                    if (r_sec_pth.bound() && s_i < r_sec_pth.size()) {
                        const double raw_sth = r_sec_pth.at(s_i);
                        if (std::isfinite(raw_sth) && raw_sth >= 0.0 && raw_sth < 1000.0) {
                            s_th_deg = unit_scales.sec_proton_theta_is_rad ? (raw_sth * kRadToDeg) : raw_sth;
                        }
                    }
                    const bool s_in_blind = (s_th_deg >= kBlindMinDeg && s_th_deg <= kBlindMaxDeg);
                    if (std::isfinite(s_ke) && s_ke > cfg.proton_ke_min_mev && !s_in_blind &&
                        std::isfinite(s_sc) && s_sc >= cfg.proton_score_cut) {
                        ++n_p_reco;
                    }
                }
            }
        } else if (r_pscore1.bound()) {
            const double p_sc = r_pscore1.get_double();
            if (std::isfinite(p_sc) && p_sc >= 0.5) {
                n_p_reco = 1;
                if (r_n_short_p.bound()) {
                    const int64_t nsp = r_n_short_p.get_int();
                    if (nsp > 1) {
                        n_p_reco = static_cast<int>(std::min<int64_t>(nsp, kNMultBins - 1));
                    }
                }
            }
        }
        (void)r_pE_birks;
        (void)r_ps1_birks;

        const int reco_np_bin = std::min(n_p_reco, kNMultBins - 1);
        const int reco_cell = (reco_pt_bin >= 0) ? (reco_np_bin * kNPtBins + reco_pt_bin) : -1;
        if (reco_cell >= 0 && (file_is_mc || (cfg.unblind_req && cfg.gates_ok))) {
            ++reco_24_counts[reco_cell];
            h_reco_24.Fill(static_cast<double>(reco_cell) + 0.5);
        }

        // GENIE 2.12 base-model truth histograms, target bleed-through, & 24x24 response (STRICTLY MC-ONLY)
        if (file_is_mc) {
            double enu_true_gev = -1.0;
            if (r_mc_enu.bound()) {
                const double raw_te = r_mc_enu.get_double();
                if (std::isfinite(raw_te) && raw_te > 0.0) {
                    enu_true_gev = raw_te * unit_scales.mc_enu_scale;
                    h_enu_true.Fill(enu_true_gev);
                    if (std::isfinite(enu_reco_gev) && enu_reco_gev > 0.0) {
                        h_enu_migration.Fill(enu_true_gev, enu_reco_gev);
#ifdef HAVE_PLOTUTILS
                        mnv_enu_migration.Fill(enu_true_gev, enu_reco_gev);
#endif
                    }
                    for (int b = 0; b < kNEnuBins; ++b) {
                        if (enu_true_gev >= kEnuEdges[b] && enu_true_gev < kEnuEdges[b + 1]) {
                            ++enu_true_counts[b];
                            break;
                        }
                    }
                }
            }
            if (r_mc_intType.bound()) {
                const int64_t it = r_mc_intType.get_int();
                if (it == 1)      { ++n_mc_qe;   if (std::isfinite(enu_reco_gev)) h_enu_qe.Fill(enu_reco_gev); }
                else if (it == 2) { ++n_mc_res;  if (std::isfinite(enu_reco_gev)) h_enu_res.Fill(enu_reco_gev); }
                else if (it == 3) { ++n_mc_dis;  if (std::isfinite(enu_reco_gev)) h_enu_dis.Fill(enu_reco_gev); }
                else if (it == 4) { ++n_mc_coh;  if (std::isfinite(enu_reco_gev)) h_enu_coh.Fill(enu_reco_gev); }
                else if (it == 8) { ++n_mc_2p2h; if (std::isfinite(enu_reco_gev)) h_enu_2p2h.Fill(enu_reco_gev); }
                else              { ++n_mc_other; }
            }
            if (r_mc_targetZ.bound()) {
                const int64_t tz = r_mc_targetZ.get_int();
                if (tz == 1)       ++n_z_h;
                else if (tz == 6)  ++n_z_c;
                else if (tz == 8)  ++n_z_o;
                else if (tz == 26) ++n_z_fe;
                else if (tz == 82) ++n_z_pb;
                else               ++n_z_other;
            }

            // Target bleed-through matrix: reco_region x true_region
            DetectorRegion true_reg = reg;
            if (r_mc_vtx.bound() && r_mc_vtx.size() >= 3) {
                true_reg = classify_detector_region(r_mc_vtx.at(0), r_mc_vtx.at(1), r_mc_vtx.at(2));
            }
            const int r_idx = static_cast<int>(reg);
            const int t_idx = static_cast<int>(true_reg);
            ++bleedthrough_matrix[r_idx][t_idx];
            h_target_bleedthrough.Fill(t_idx + 1, r_idx + 1);
#ifdef HAVE_PLOTUTILS
            mnv_target_bleedthrough.Fill(t_idx + 1, r_idx + 1);
#endif

            // Fill real GEANT4 24x24 response matrix for signal MC events
            const bool is_cc_numu = (!r_mc_current.bound() || r_mc_current.get_int() == 1) &&
                                    (!r_mc_incoming.bound() || r_mc_incoming.get_int() == 14);
            const bool in_true_region = region_passes_mode(true_reg, cfg.region_mode);
            if (is_cc_numu && in_true_region && reco_cell >= 0 && r_mc_primlep.bound() && r_mc_primlep.size() >= 4) {
                const double t_sc = unit_scales.mc_lep_scale;
                double tpx = 0.0, tpy = 0.0, tpz = 0.0;
                rotate_detector_to_beam(r_mc_primlep.at(0) * t_sc, r_mc_primlep.at(1) * t_sc, r_mc_primlep.at(2) * t_sc, tpx, tpy, tpz);
                const double tpmag = std::sqrt(std::max(0.0, tpx * tpx + tpy * tpy + tpz * tpz));
                const double tpt = std::sqrt(std::max(0.0, tpx * tpx + tpy * tpy));
                const double ttheta = (tpmag > 0.0) ? (std::acos(std::clamp(tpz / tpmag, -1.0, 1.0)) * kRadToDeg) : 999.0;
                const int true_pt_bin = find_pt_bin(tpt);
                if (ttheta < kMaxThetaDeg && tpz > kMinPzGeV && tpz < kMaxPzGeV && true_pt_bin >= 0) {
                    int n_p_true = 0;
                    if (r_mc_fspdg.bound() && r_mc_fse.bound()) {
                        const std::size_t n_fs = std::min(r_mc_fspdg.size(), r_mc_fse.size());
                        for (std::size_t idx = 0; idx < n_fs; ++idx) {
                            if (r_mc_fspdg.at(idx) != 2212) continue;
                            const double e_gev = r_mc_fse.at(idx) * unit_scales.mc_fse_scale;
                            const double ke_gev = e_gev - kMProtonGeV;
                            if (!std::isfinite(ke_gev) || ke_gev <= cfg.proton_ke_min_mev * 1e-3) continue;
                            if (r_mc_fspx.bound() && r_mc_fspy.bound() && r_mc_fspz.bound() &&
                                r_mc_fspx.size() > idx && r_mc_fspy.size() > idx && r_mc_fspz.size() > idx) {
                                double hpx = 0.0, hpy = 0.0, hpz = 0.0;
                                rotate_detector_to_beam(r_mc_fspx.at(idx), r_mc_fspy.at(idx), r_mc_fspz.at(idx), hpx, hpy, hpz);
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
#ifdef HAVE_PLOTUTILS
                    mnv_response_24x24.Fill(static_cast<double>(true_cell) + 0.5, static_cast<double>(reco_cell) + 0.5);
#endif
                    ++n_response_filled;
                }
            }
        }

        // Reconstructed W_exp (GeV) across Delta / Higher-Resonance / SIS-DIS regimes
        double w_gev = -1.0;
        if (r_w.bound()) {
            const double w_raw = r_w.get_double();
            if (std::isfinite(w_raw) && w_raw > 0.0) {
                w_gev = w_raw * unit_scales.w_scale;
            }
        } else if (has_valid_recoil && std::isfinite(q2_gev2)) {
#ifdef HAVE_MAT_MINERVA
            const double w_mev = PlotUtils::W(kMNucleonGeV * 1000.0, e_had_gev * 1000.0, q2_gev2 * 1e6);
            if (std::isfinite(w_mev) && w_mev > 0.0) w_gev = w_mev * 1e-3;
#else
            const double w2 = kMNucleonGeV * kMNucleonGeV + 2.0 * kMNucleonGeV * e_had_gev - q2_gev2;
            if (w2 > 0.0) w_gev = std::sqrt(w2);
#endif
        }
        if (std::isfinite(w_gev) && w_gev > 0.5 && w_gev < 6.0) {
            ++n_w_valid;
            h_w_exp.Fill(w_gev);
#ifdef HAVE_PLOTUTILS
            mnv_w_exp.Fill(w_gev);
#endif
            if (w_gev < 1.4)       ++n_w_delta;
            else if (w_gev < 1.8)  ++n_w_highres;
            else                   ++n_w_dis;
        }

        // Detector PID & Michel diagnostics (non-unblinding)
        if (r_pscore1.bound()) {
            const double ps = r_pscore1.get_double();
            if (std::isfinite(ps) && ps >= 0.0 && ps <= 1.0) h_proton_score1.Fill(ps);
        }
        if (r_piscore1.bound()) {
            const double pis = r_piscore1.get_double();
            if (std::isfinite(pis) && pis >= 0.0 && pis <= 1.0) h_pion_score1.Fill(pis);
        }
        if (r_nmichel.bound()) {
            const int64_t nm = r_nmichel.get_int();
            if (nm >= 0) {
                h_nmichel.Fill(static_cast<double>(nm));
                if (nm >= 1) ++n_michel_ge1;
            }
        }
        }  // end while (reader.Next())
    }  // end per-file loop

    const bool truth_tree_present = is_mc && (n_truth_entries_total > 0) && (truth_chain.GetNtrees() > 0);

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
    mnv_recoil_e.Write();
    mnv_w_exp.Write();
    mnv_response_24x24.Write();
    mnv_enu_migration.Write();
    mnv_target_bleedthrough.Write();
#endif
    out_file.Close();

    // Write structured JSON summary for ACDSO Wiener-SVD (+ A_C) & Gate Runner bridge
    std::ofstream jout(cfg.output_json);
    if (!jout.is_open()) {
        std::cerr << "[ERROR] Cannot write JSON summary: " << cfg.output_json << "\n";
        return 1;
    }
    const bool blinded = any_data_file && !(cfg.unblind_req && cfg.gates_ok);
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
         << "  \"mnvh_objects\": [\"mnv_pt_inclusive\", \"mnv_enu_reco\", \"mnv_recoil_e\", \"mnv_w_exp\", \"mnv_response_24x24\", \"mnv_enu_migration\", \"mnv_target_bleedthrough\"],\n"
#else
         << "  \"plotutils_mat_enabled\": false,\n"
         << "  \"mnvh_objects\": [],\n"
#endif
#ifdef HAVE_MAT_MINERVA
         << "  \"mat_minerva_linked\": true,\n"
         << "  \"mat_minerva_physics_variables\": true,\n"
#else
         << "  \"mat_minerva_linked\": false,\n"
         << "  \"mat_minerva_physics_variables\": false,\n"
#endif
         << "  \"resolved_branches\": {\n"
         << "    \"recoil_e\": \"" << json_escape(b_recoil_summary) << "\",\n"
         << "    \"q2_reco\": \"" << json_escape(b_q2_summary) << "\",\n"
         << "    \"w_exp\": \"" << json_escape(b_w_summary) << "\",\n"
         << "    \"muon_theta\": \"" << json_escape(b_theta_summary) << "\",\n"
         << "    \"cv_weight\": \"" << json_escape(b_cvwgt_summary) << "\"\n"
         << "  },\n"
         << "  \"sample_kind\": \"" << (any_data_file ? (is_mc ? "MIXED_DATA_MC" : "DATA") : "MC") << "\",\n"
         << "  \"genie_base_mc_present\": " << (genie_base_mc_present ? "true" : "false") << ",\n"
         << "  \"detector_region_mode\": \"" << json_escape(cfg.region_mode) << "\",\n"
         << "  \"blinded\": " << (blinded ? "true" : "false") << ",\n"
         << "  \"tree\": \"" << json_escape(cfg.tree_name) << "\",\n"
         << "  \"proton_ke_min_mev\": " << cfg.proton_ke_min_mev << ",\n"
         << "  \"proton_score_cut\": " << cfg.proton_score_cut << ",\n"
         << "  \"n_input_files\": " << cfg.input_files.size() << ",\n"
         << "  \"files_processed\": " << files_processed << ",\n"
         << "  \"files_with_truth_tree\": " << files_with_truth_tree << ",\n"
         << "  \"output_root\": \"" << json_escape(cfg.output_root) << "\",\n"
         << "  \"cv_weight_sum_selected\": " << cv_weight_sum_selected << ",\n"
         << "  \"reco_24_counts\": ";
    if (blinded) {
        jout << "null,\n";
    } else {
        jout << "[";
        for (int c = 0; c < kNCells; ++c) {
            jout << reco_24_counts[c] << (c + 1 < kNCells ? ", " : "");
        }
        jout << "],\n";
    }
    jout << "  \"meta_pot\": {\n"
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
