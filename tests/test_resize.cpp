// Restart on a longer time grid (doc 12 §6.5): herm_matrix_hodlr::resize, from_checkpoint_resized, read_output_hdf5,
// from_output_resized; dyson checkpoint constructor with a new nt; function::resize / read_output_hdf5.
//  - Storage level (analytic rows, no solver): the mapping of blocks / direct stores / left edges / window onto a new
//    partition. Refining partitions (nt' = 2^m nt, nlvl' = nlvl + m) are bitwise identical to an uninterrupted fill at
//    nt'; general partitions, re-windowed objects and completed outputs are accurate to O(svdtol).
//  - Solver level (dyson with an analytic bath self-energy, nao 1 and 2, fermions and bosons, both rho versions):
//    checkpoint -> resize -> continue equals the uninterrupted run at the new nt bitwise for a refining geometry; general
//    geometries and completed outputs agree to O(svdtol).
//  - Restart points (SC_gf2 self-energy, nao 2, the loop of SC_example/SC.cpp split into its parts): a checkpoint at
//    every place a user program may take one (before/after update_blocks, after extrapolate, mid-corrector after the
//    Sigma evaluation or after dyson_timestep, mid-bootstrap, G and Sigma in different phases) is resized and resumed
//    by the driver of that case: bitwise on a refining grid, O(svdtol) on a general grid (doc 12 §6.5 table).
//  - Refusals (h_nessi::precondition_error with a message).
#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unistd.h>
#include <hdf5.h>

#include "h_nessi/dyson.hpp"
#include "h_nessi/function.hpp"
#include "h_nessi/herm_matrix_hodlr.hpp"
#include "h_nessi/utils.hpp"
#include "SC_gf2.hpp"
#include "common/test_util.hpp"

using namespace h_nessi;
using report_t = herm_matrix_hodlr::resize_report;

namespace {
const cplx II(0, 1);

std::string fname(const std::string &tag) { return "resize_" + tag + "_" + std::to_string(getpid()) + ".h5"; }

// ------------------------------------------------------------------ full-state snapshot (checkpoint datasets)
typedef std::map<std::string, std::vector<char>> State;
herr_t collect_ds(hid_t, const char *name, const H5O_info2_t *info, void *op) {
  if (info->type == H5O_TYPE_DATASET) ((std::vector<std::string> *)op)->push_back(name);
  return 0;
}
State snapshot(herm_matrix_hodlr &G, const std::string &tag) {
  std::string fn = fname("state_" + tag);
  std::remove(fn.c_str());
  {
    h5e::File out(fn, h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);
    G.write_checkpoint_hdf5(out, "G/");
  }
  State st;
  hid_t f = H5Fopen(fn.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  std::vector<std::string> names;
  H5Ovisit3(f, H5_INDEX_NAME, H5_ITER_INC, collect_ds, &names, H5O_INFO_BASIC);
  for (auto &n : names) {
    hid_t d = H5Dopen2(f, n.c_str(), H5P_DEFAULT), t = H5Dget_type(d), nt = H5Tget_native_type(t, H5T_DIR_ASCEND);
    hid_t sp = H5Dget_space(d);
    std::vector<char> buf(H5Tget_size(nt) * H5Sget_simple_extent_npoints(sp));
    if (!buf.empty()) H5Dread(d, nt, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data());
    st[n] = buf;
    H5Sclose(sp);
    H5Tclose(nt);
    H5Tclose(t);
    H5Dclose(d);
  }
  H5Fclose(f);
  std::remove(fn.c_str());
  return st;
}
// bitwise equality of every checkpoint dataset except the wall-clock timing
void expect_same_state(herm_matrix_hodlr &A, herm_matrix_hodlr &B, const std::string &what) {
  State a = snapshot(A, "a"), b = snapshot(B, "b");
  EXPECT_GT(a.size(), 20u) << what;
  EXPECT_EQ(a.size(), b.size()) << what;
  int ndiff = 0;
  for (auto &kv : a) {
    if (kv.first.find("timing") != std::string::npos) continue;
    auto it = b.find(kv.first);
    ASSERT_TRUE(it != b.end()) << what << ": dataset " << kv.first << " missing";
    if (kv.second != it->second) {
      if (ndiff++ < 10) ADD_FAILURE() << what << ": dataset " << kv.first << " differs";
    }
  }
  EXPECT_EQ(ndiff, 0) << what;
}

// max |A - B| over all computed entries (rows 0..tlast) of R, <, tv and mat; and max |A| for scale
double max_diff(herm_matrix_hodlr &A, herm_matrix_hodlr &B, int tlast, double *scale = nullptr) {
  const int n = A.size1();
  ZMatrix X(n, n), Y(n, n);
  double e = 0, s = 0;
  for (int t = 0; t <= tlast; t++) {
    for (int tp = 0; tp <= t; tp++) {
      A.get_ret(t, tp, X);
      B.get_ret(t, tp, Y);
      e = std::max(e, (X - Y).cwiseAbs().maxCoeff());
      s = std::max(s, X.cwiseAbs().maxCoeff());
      A.get_les(tp, t, X);
      B.get_les(tp, t, Y);
      e = std::max(e, (X - Y).cwiseAbs().maxCoeff());
      s = std::max(s, X.cwiseAbs().maxCoeff());
    }
    for (int m = 0; m < A.r(); m++) {
      A.get_tv(t, m, X);
      B.get_tv(t, m, Y);
      e = std::max(e, (X - Y).cwiseAbs().maxCoeff());
    }
  }
  for (int m = 0; m < A.r() * n * n; m++) e = std::max(e, std::abs(A.mat()[m] - B.mat()[m]));
  if (scale) *scale = s;
  return e;
}

// ------------------------------------------------------------------ storage level: analytic rows
struct Fill {
  int nao = 2, k = 3, r = 3;
  double hs = 0.05;
  cplx fR(int t, int tp, int i, int j) const {
    double d = (t - tp) * hs, g = std::exp(-0.3 * d * d);
    return -II * g * (std::exp(-II * (1.3 + 0.2 * i) * d) * (0.7 + 0.1 * j) +
                      0.3 * std::exp(-II * (0.4 * d + 0.2 * std::sin(t * hs) - 0.2 * std::sin(tp * hs))));
  }
  cplx fL(int t, int tp, int i, int j) const {   // G^<(t,tp), t <= tp
    double d = (t - tp) * hs, g = std::exp(-0.3 * d * d);
    return II * g * (0.4 * std::exp(-II * (0.9 + 0.1 * i) * d) + (0.1 + 0.05 * j) * std::exp(-II * 2.1 * d));
  }
  void row(herm_matrix_hodlr &G, int T) const {
    for (int tp = 0; tp <= std::max(T, k); tp++) {   // t' > T: bootstrap continuation entries of rows T < k
      ZMatrix Y(nao, nao), L(nao, nao);
      for (int i = 0; i < nao; i++)
        for (int j = 0; j < nao; j++) {
          Y(i, j) = fR(T, tp, i, j);
          L(i, j) = fL(tp, T, i, j);
        }
      G.set_ret_curr(T, tp, Y);
      if (tp <= T) G.set_les_curr(tp, T, L);
    }
    for (int m = 0; m < r; m++) {
      ZMatrix X(nao, nao);
      for (int i = 0; i < nao; i++)
        for (int j = 0; j < nao; j++) X(i, j) = cplx(std::cos(0.1 * T + m), 0.1 * (i - j) + 0.01 * T);
      G.set_tv(T, m, X);
    }
  }
  void start(herm_matrix_hodlr &G) const {
    for (int m = 0; m < r; m++) {
      DMatrix M(nao, nao);
      for (int i = 0; i < nao; i++)
        for (int j = 0; j < nao; j++) M(i, j) = 0.1 * m + i + j;
      G.set_mat(m, M);
    }
    for (int T = 0; T <= k; T++) row(G, T);
  }
  void run(herm_matrix_hodlr &G, int T0, int T1) const {   // archive and fill rows T0..T1-1
    Integration::Integrator I(k);
    for (int T = T0; T < T1; T++) {
      G.update_blocks(I);
      row(G, T);
    }
  }
  void finish(herm_matrix_hodlr &G) const {
    Integration::Integrator I(k);
    for (int i = 0; i <= k; i++) G.update_blocks(I);
  }
  double err_exact(herm_matrix_hodlr &G, int tlast) const {
    ZMatrix M(nao, nao);
    double e = 0;
    for (int t = 0; t <= tlast; t++)
      for (int tp = 0; tp <= t; tp++) {
        G.get_ret(t, tp, M);
        for (int i = 0; i < nao; i++)
          for (int j = 0; j < nao; j++) e = std::max(e, std::abs(M(i, j) - fR(t, tp, i, j)));
        G.get_les(tp, t, M);
        for (int i = 0; i < nao; i++)
          for (int j = 0; j < nao; j++) e = std::max(e, std::abs(M(i, j) - fL(tp, t, i, j)));
      }
    return e;
  }
};

// ranks of complete blocks: resized vs uninterrupted (same geometry); returns max |rank difference|
int max_rank_diff(herm_matrix_hodlr &A, herm_matrix_hodlr &B) {
  int d = 0;
  for (int b = 0; b < A.nbox(); b++)
    for (int i = 0; i < A.size1(); i++)
      for (int j = 0; j < A.size2(); j++) {
        d = std::max(d, std::abs(A.ret().data().blocks()[b][i][j].epsrank() - B.ret().data().blocks()[b][i][j].epsrank()));
        d = std::max(d, std::abs(A.les().data().blocks()[b][i][j].epsrank() - B.les().data().blocks()[b][i][j].epsrank()));
      }
  return d;
}

struct GeoCase {
  int nt1, nlvl1, tstop, nt2, nlvl2;
  bool after_update;   // resize after the update_blocks of the next step (can_extrap state)
  double svddelta;
};
std::string geo_name(const GeoCase &c) {
  return std::to_string(c.nt1) + "_" + std::to_string(c.nlvl1) + "_T" + std::to_string(c.tstop) + "_to_" +
         std::to_string(c.nt2) + "_" + std::to_string(c.nlvl2) + (c.after_update ? "_upd" : "") +
         (c.svddelta < 1 ? "_d" : "_d1");
}
}  // namespace

// ------------------------------------------------------------------------------------------------ storage, refining
class ResizeRefine : public ::testing::TestWithParam<GeoCase> {};
TEST_P(ResizeRefine, BitwiseEqualsUninterruptedFill) {
  const GeoCase c = GetParam();
  Fill F;
  const double svdtol = 1e-9;
  herm_matrix_hodlr U(c.nt2, F.r, c.nlvl2, svdtol, F.nao, F.nao, -1, F.k, c.svddelta);
  herm_matrix_hodlr O(c.nt1, F.r, c.nlvl1, svdtol, F.nao, F.nao, -1, F.k, c.svddelta);
  Integration::Integrator I(F.k);
  for (herm_matrix_hodlr *G : {&U, &O}) {
    F.start(*G);
    F.run(*G, F.k + 1, c.tstop + 1);
    if (c.after_update) G->update_blocks(I);
  }
  report_t rep;
  O.resize(c.nt2, c.nlvl2, &rep);
  EXPECT_TRUE(rep.window_kept);
  EXPECT_TRUE(rep.lossless);
  EXPECT_EQ(rep.rebuilt_blocks, 0);
  EXPECT_EQ(O.nt(), c.nt2);
  EXPECT_EQ(O.nlvl(), c.nlvl2);
  EXPECT_EQ(O.can_extrap(), c.after_update);
  expect_same_state(O, U, "right after resize");
  // continue both to the end
  for (herm_matrix_hodlr *G : {&U, &O}) {
    int T0 = c.tstop + 1;
    if (c.after_update) { F.row(*G, T0); T0++; }
    F.run(*G, T0, c.nt2);
    F.finish(*G);
  }
  expect_same_state(O, U, "after continuing to nt2");
}
INSTANTIATE_TEST_SUITE_P(Storage, ResizeRefine,
                         ::testing::Values(GeoCase{64, 3, 63, 128, 4, false, 0.2}, GeoCase{64, 3, 40, 128, 4, false, 0.2},
                                           GeoCase{64, 3, 40, 256, 5, false, 0.2}, GeoCase{60, 2, 33, 120, 3, false, 1.0},
                                           GeoCase{64, 3, 47, 128, 4, true, 0.1}, GeoCase{64, 3, 9, 128, 4, false, 0.2},
                                           GeoCase{64, 3, 3, 128, 4, false, 0.2}),
                         [](const ::testing::TestParamInfo<GeoCase> &i) { return geo_name(i.param); });

// ------------------------------------------------------------------------------------------------ storage, general
class ResizeGeneral : public ::testing::TestWithParam<GeoCase> {};
TEST_P(ResizeGeneral, AccurateToSvdtol) {
  const GeoCase c = GetParam();
  Fill F;
  const double svdtol = 1e-8;
  herm_matrix_hodlr U(c.nt2, F.r, c.nlvl2, svdtol, F.nao, F.nao, -1, F.k, c.svddelta);
  herm_matrix_hodlr O(c.nt1, F.r, c.nlvl1, svdtol, F.nao, F.nao, -1, F.k, c.svddelta);
  F.start(U);
  F.run(U, F.k + 1, c.nt2);
  F.finish(U);
  F.start(O);
  F.run(O, F.k + 1, c.tstop + 1);
  const bool flush = c.tstop == c.nt1 - 1 && c.after_update;   // here: all final update_blocks calls made
  if (flush) F.finish(O);
  report_t rep;
  O.resize(c.nt2, c.nlvl2, &rep);
  EXPECT_FALSE(rep.lossless);
  EXPECT_EQ(rep.window_kept, !flush);
  if (flush) {   // re-windowed: state after time step nt1-1, before update_blocks
    EXPECT_EQ(O.tstpmk(), c.nt1 - 1 - F.k);
    EXPECT_FALSE(O.can_extrap());
    EXPECT_EQ(rep.tlast, c.nt1 - 1);
  } else {
    EXPECT_EQ(O.tstpmk(), c.tstop - F.k);
  }
  const double e0 = F.err_exact(O, c.tstop);
  F.run(O, c.tstop + 1, c.nt2);
  F.finish(O);
  const double e1 = F.err_exact(O, c.nt2 - 1), eu = F.err_exact(U, c.nt2 - 1);
  const int dr = max_rank_diff(O, U);
  std::printf("[resize general %s] err vs exact: after resize %.2e, at the end %.2e (uninterrupted %.2e); copied %d "
              "rebuilt %d blocks; max rank diff %d\n", geo_name(c).c_str(), e0, e1, eu, rep.copied_blocks,
              rep.rebuilt_blocks, dr);
  EXPECT_LT(e0, 10 * svdtol);
  EXPECT_LT(e1, 10 * svdtol);
  EXPECT_LE(dr, 3);
}
INSTANTIATE_TEST_SUITE_P(Storage, ResizeGeneral,
                         ::testing::Values(GeoCase{64, 3, 63, 100, 2, false, 0.2}, GeoCase{64, 3, 40, 90, 3, false, 0.2},
                                           GeoCase{64, 3, 40, 48, 2, false, 0.2}, GeoCase{100, 3, 70, 160, 5, false, 1.0},
                                           GeoCase{64, 3, 63, 130, 4, true, 0.2}, GeoCase{64, 3, 63, 128, 4, true, 0.1},
                                           GeoCase{64, 4, 50, 192, 3, false, 0.2}),
                         [](const ::testing::TestParamInfo<GeoCase> &i) { return geo_name(i.param); });

// ------------------------------------------------------------------------------------------------ output files
TEST(ResizeOutput, ReadOutputMatchesObject) {
  Fill F;
  const double svdtol = 1e-8;
  herm_matrix_hodlr G(64, F.r, 3, svdtol, F.nao, F.nao, -1, F.k);
  F.start(G);
  F.run(G, F.k + 1, 64);
  F.finish(G);
  const std::string fn = fname("out_read");
  {
    h5e::File out(fn, h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);
    G.write_to_hdf5(out, "G/");
  }
  h5e::File in(fn, h5e::File::ReadOnly);
  herm_matrix_hodlr R = herm_matrix_hodlr::read_output_hdf5(in, "G/", -1, svdtol);
  EXPECT_EQ(R.tstpmk(), 64);
  EXPECT_FALSE(R.gmconv_current());
  double s = 0;
  const double e = max_diff(G, R, 63, &s);
  std::printf("[read_output] max |G - read| = %.2e (max |G| %.2e)\n", e, s);
  EXPECT_LT(e, 4 * svdtol);   // blocks, direct, tv, mat exact; strip and edges rebuilt from the blocks
  ZMatrix X(F.nao, F.nao), Y(F.nao, F.nao);
  double ed = 0;   // direct triangles exact
  for (int t = 0; t < 64; t++)
    for (int tp = G.c1_dir(t); tp <= t; tp++) {
      G.get_ret(t, tp, X);
      R.get_ret(t, tp, Y);
      ed = std::max(ed, (X - Y).cwiseAbs().maxCoeff());
      G.get_les(tp, t, X);
      R.get_les(tp, t, Y);
      ed = std::max(ed, (X - Y).cwiseAbs().maxCoeff());
    }
  EXPECT_EQ(ed, 0.0);
  std::remove(fn.c_str());
}

TEST(ResizeOutput, FromOutputContinuesToSvdtol) {
  Fill F;
  const double svdtol = 1e-8;
  for (auto geo : {std::make_pair(128, 4), std::make_pair(100, 2)}) {
    herm_matrix_hodlr G(64, F.r, 3, svdtol, F.nao, F.nao, -1, F.k);
    F.start(G);
    F.run(G, F.k + 1, 64);
    F.finish(G);
    const std::string fn = fname("out_cont");
    {
      h5e::File out(fn, h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);
      G.write_to_hdf5(out, "G/", "g");
    }
    h5e::File in(fn, h5e::File::ReadOnly);
    report_t rep;
    herm_matrix_hodlr R =
        herm_matrix_hodlr::from_output_resized(in, "G/", geo.first, geo.second, -1, svdtol, 0.2, "g", &rep);
    EXPECT_FALSE(rep.window_kept);
    EXPECT_FALSE(rep.lossless);
    EXPECT_EQ(R.tstpmk(), 64 - 1 - F.k);
    EXPECT_FALSE(R.can_extrap());
    const double e0 = F.err_exact(R, 63);
    F.run(R, 64, geo.first);
    F.finish(R);
    const double e1 = F.err_exact(R, geo.first - 1);
    std::printf("[from_output %d/%d] err vs exact after resize %.2e, at the end %.2e\n", geo.first, geo.second, e0, e1);
    EXPECT_LT(e0, 10 * svdtol);
    EXPECT_LT(e1, 10 * svdtol);
    std::remove(fn.c_str());
  }
}

// ------------------------------------------------------------------------------------------------ tolerances
// svdtol / svddelta are inherited by default; an explicit value is an opt-in override: warning, never lossless, the
// old values recorded as svdtol_previous / svddelta_previous (in checkpoints and outputs as well).
TEST(ResizeTolerance, InheritAndOverride) {
  Fill F;
  herm_matrix_hodlr O(64, F.r, 3, 1e-8, F.nao, F.nao, -1, F.k, 0.1);
  F.start(O);
  F.run(O, F.k + 1, 64);
  {   // default: inherited
    herm_matrix_hodlr C(O);
    report_t rep;
    C.resize(128, 4, &rep);
    EXPECT_EQ(C.svdtol(), 1e-8);
    EXPECT_EQ(C.svddelta(), 0.1);
    EXPECT_FALSE(rep.tolerance_changed);
    EXPECT_TRUE(rep.lossless);
    EXPECT_EQ(C.svdtol_previous(), 0.0);
  }
  report_t rep;
  O.resize(128, 4, &rep, 1e-7, 0.2);   // loosen
  EXPECT_TRUE(rep.tolerance_changed);
  EXPECT_FALSE(rep.lossless);
  EXPECT_EQ(O.svdtol(), 1e-7);
  EXPECT_EQ(O.svddelta(), 0.2);
  EXPECT_EQ(O.svdtol_previous(), 1e-8);
  EXPECT_EQ(O.svddelta_previous(), 0.1);
  F.run(O, 64, 128);
  F.finish(O);
  const double e = F.err_exact(O, 127);
  std::printf("[override svdtol 1e-8 -> 1e-7] err vs exact %.2e\n", e);
  EXPECT_LT(e, 10 * 1e-7);
  const std::string fn = fname("tol");
  {
    h5e::File out(fn, h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);
    O.write_checkpoint_hdf5(out, "C/");
    O.write_to_hdf5(out, "G/");
  }
  h5e::File in(fn, h5e::File::ReadOnly);
  EXPECT_EQ(in.getDataSet("G/svdtol_previous").read<double>(), 1e-8);
  herm_matrix_hodlr C(in, "C/");
  EXPECT_EQ(C.svdtol_previous(), 1e-8);
  EXPECT_EQ(C.svddelta_previous(), 0.1);
  herm_matrix_hodlr R = herm_matrix_hodlr::read_output_hdf5(in, "G/", -1);   // tolerances from the file
  EXPECT_EQ(R.svdtol(), 1e-7);
  EXPECT_EQ(R.svddelta(), 0.2);
  EXPECT_EQ(R.svdtol_previous(), 1e-8);
  std::remove(fn.c_str());
}

// ------------------------------------------------------------------------------------------------ refusals
TEST(ResizeChecks, Refusals) {
  hn_test::run_isolated([] {
    Fill F;
    const double svdtol = 1e-8;
    herm_matrix_hodlr G(64, F.r, 3, svdtol, F.nao, F.nao, -1, F.k);
    F.start(G);
    F.run(G, F.k + 1, 41);   // window [37, 40], tstp() = 40
    // new nt must exceed tstp()
    {
      herm_matrix_hodlr C(G);
      EXPECT_THROW(C.resize(40, 3), precondition_error);
      EXPECT_THROW(C.resize(41, 6), precondition_error);   // valid nt, invalid geometry (2^6 > 41)
      EXPECT_EQ(C.nt(), 64);                               // unchanged after a refusal
      EXPECT_NO_THROW(C.resize(41, 2));
    }
    // checkpoint path
    const std::string fc = fname("chk_refuse");
    {
      h5e::File out(fc, h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);
      G.write_checkpoint_hdf5(out, "G/");
    }
    {
      h5e::File in(fc, h5e::File::ReadOnly);
      EXPECT_THROW(herm_matrix_hodlr::from_checkpoint_resized(in, "G/", 40, 3), precondition_error);
      try {
        herm_matrix_hodlr::from_checkpoint_resized(in, "G/", 30, 3);
        ADD_FAILURE() << "no throw";
      } catch (const precondition_error &e) {
        EXPECT_NE(std::string(e.what()).find("tstp()"), std::string::npos) << e.what();
      }
    }
    {   // inconsistent k / size in a checkpoint (dataset sizes no longer match) and a missing dataset
      h5e::File out(fc, h5e::File::ReadWrite);
      out.getDataSet("G/k").write(2);
      h5e::File in(fc, h5e::File::ReadOnly);
      EXPECT_THROW(herm_matrix_hodlr::from_checkpoint_resized(in, "G/", 128, 4), precondition_error);
    }
    {
      h5e::File out(fc, h5e::File::ReadWrite);
      out.getDataSet("G/k").write(F.k);
      out.getDataSet("G/size2").write(1);
      h5e::File in(fc, h5e::File::ReadOnly);
      EXPECT_THROW(herm_matrix_hodlr::from_checkpoint_resized(in, "G/", 128, 4), precondition_error);
    }
    {
      h5e::File out(fc, h5e::File::ReadWrite);
      out.getDataSet("G/size2").write(F.nao);
      out.unlink("G/les_left_edge");
      h5e::File in(fc, h5e::File::ReadOnly);
      EXPECT_THROW(herm_matrix_hodlr::from_checkpoint_resized(in, "G/", 128, 4), precondition_error);
    }
    std::remove(fc.c_str());
    // flush phase: new nt must exceed the old nt
    F.run(G, 41, 64);
    F.finish(G);
    {
      herm_matrix_hodlr C(G);
      EXPECT_THROW(C.resize(64, 3), precondition_error);
      EXPECT_NO_THROW(C.resize(65, 3));
    }
    // output path
    const std::string fo = fname("out_refuse");
    {
      h5e::File out(fo, h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);
      G.write_to_hdf5(out, "G/");
    }
    auto expect_refused = [&](const std::function<void()> &fn, const char *what) {
      try {
        fn();
        ADD_FAILURE() << what << ": no throw";
      } catch (const precondition_error &e) {
        std::printf("[refused: %s] %s\n", what, std::string(e.what()).substr(0, 160).c_str());
      }
    };
    {
      h5e::File in(fo, h5e::File::ReadOnly);
      expect_refused([&] { herm_matrix_hodlr::from_output_resized(in, "G/", 64, 3, -1, svdtol); }, "nt <= old nt");
      expect_refused([&] { herm_matrix_hodlr::from_output_resized(in, "G/", 128, 4, +1, svdtol); }, "xi mismatch");
      expect_refused([&] { herm_matrix_hodlr::from_output_resized(in, "G/", 128, 4, -1, 1e-6); }, "svdtol mismatch");
      expect_refused([&] { herm_matrix_hodlr::from_output_resized(in, "H/", 128, 4, -1, svdtol); }, "wrong label");
    }
    {   // an output written before the resize work (no sig/svdtol/svddelta) reads with the arguments
      h5e::File out(fo, h5e::File::ReadWrite);
      out.unlink("G/sig");
      out.unlink("G/svdtol");
      out.unlink("G/svddelta");
      h5e::File in(fo, h5e::File::ReadOnly);
      EXPECT_NO_THROW(herm_matrix_hodlr::from_output_resized(in, "G/", 128, 4, -1, svdtol));
      expect_refused([&] { herm_matrix_hodlr::from_output_resized(in, "G/", 128, 4, -1); }, "no svdtol in old output");
    }
    {
      h5e::File out(fo, h5e::File::ReadWrite);
      out.getDataSet("G/size2").write(1);
      h5e::File in(fo, h5e::File::ReadOnly);
      expect_refused([&] { herm_matrix_hodlr::read_output_hdf5(in, "G/", -1, svdtol); }, "size1 != size2");
    }
    {
      h5e::File out(fo, h5e::File::ReadWrite);
      out.getDataSet("G/size2").write(F.nao);
      out.getDataSet("G/tstpmk").write(60);
      h5e::File in(fo, h5e::File::ReadOnly);
      expect_refused([&] { herm_matrix_hodlr::read_output_hdf5(in, "G/", -1, svdtol); }, "incomplete output");
    }
    {
      h5e::File out(fo, h5e::File::ReadWrite);
      out.getDataSet("G/tstpmk").write(64);
      out.getDataSet("G/nlvl").write(2);
      h5e::File in(fo, h5e::File::ReadOnly);
      expect_refused([&] { herm_matrix_hodlr::read_output_hdf5(in, "G/", -1, svdtol); }, "nlvl inconsistent");
    }
    {
      h5e::File out(fo, h5e::File::ReadWrite);
      out.getDataSet("G/nlvl").write(3);
      out.unlink("G/les/3_1_0/U");
      h5e::File in(fo, h5e::File::ReadOnly);
      expect_refused([&] { herm_matrix_hodlr::read_output_hdf5(in, "G/", -1, svdtol); }, "missing block dataset");
    }
    {
      h5e::File out(fo, h5e::File::ReadWrite);
      out.unlink("G/les/dir");
      h5e::File in(fo, h5e::File::ReadOnly);
      expect_refused([&] { herm_matrix_hodlr::read_output_hdf5(in, "G/", -1, svdtol); }, "missing les/dir");
    }
    std::remove(fo.c_str());
  });
}

// ------------------------------------------------------------------------------------------------ function, dyson
TEST(ResizeFunction, ResizeAndReadOutput) {
  function f(10, 2, 2);
  for (int t = -1; t < 10; t++) f(t, 0, 1) = cplx(t, 1);
  function g(f);
  g.resize(20);
  EXPECT_EQ(g.nt(), 20);
  for (int t = -1; t < 10; t++) EXPECT_EQ(g(t, 0, 1), cplx(t, 1));
  for (int t = 10; t < 20; t++) EXPECT_EQ(g(t, 0, 1), cplx(0, 0));
  g.resize(5);
  EXPECT_EQ(g(4, 0, 1), cplx(4, 1));
  const std::string fn = fname("fun");
  {
    h5e::File out(fn, h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);
    f.write_to_hdf5(out, "h");
  }
  h5e::File in(fn, h5e::File::ReadOnly);
  function r = function::read_output_hdf5(in, "h");
  EXPECT_EQ(r.nt(), 10);
  for (int t = -1; t < 10; t++) EXPECT_EQ(r(t, 0, 1), cplx(t, 1));
  hn_test::run_isolated([&] { EXPECT_THROW(function::read_output_hdf5(in, "nothere"), precondition_error); });
  std::remove(fn.c_str());
}

// ------------------------------------------------------------------------------------------------ solver level
namespace {
// Free two-level (or one-level) system coupled to a bath level eb: Sigma = V^2 g_bath (exact formulas), h(t) driven
// after t = 0.3 (the model of HodlrAssign.CopyContinuesDysonIdentically). Bosons: mu below the spectrum of h.
struct Bath {
  int NO, xi, k = 3;
  bool rho;
  double beta = 4., mu, h = 0.05, eb = 0.7, V2 = 0.4, fb;
  DMatrix Mv;
  ZMatrix Mz;
  Bath(int no, int x, bool rv) : NO(no), xi(x), rho(rv) {
    mu = xi == 1 ? -1.5 : 0.1;
    Mv = DMatrix(NO, NO);
    if (NO == 1) Mv << 1.0;
    else Mv << 1.0, 0.3, 0.3, 0.5;
    Mz = V2 * Mv.cast<cplx>();
    fb = 1. / (std::exp(beta * eb) - xi);
  }
  ZMatrix SR(int t, int tp) const { return -II * std::exp(-II * eb * double(t - tp) * h) * Mz; }
  ZMatrix SL(int t, int tp) const { return -II * double(xi) * fb * std::exp(-II * eb * double(t - tp) * h) * Mz; }
  ZMatrix Stv(int t, double tau) const {
    return -II * double(xi) * fb * std::exp(-II * eb * double(t) * h) * std::exp(eb * tau) * Mz;
  }
  void fill_H(function &H) const {
    for (int t = -1; t < H.nt(); t++) {
      double tt = t < 0 ? 0. : t * h, drv = tt > 0.3 ? 0.4 * std::sin(2. * (tt - 0.3)) : 0.;
      ZMatrix Ht(NO, NO);
      if (NO == 1) Ht << cplx(0.2 + drv, 0);
      else Ht << cplx(0.2 + drv, 0), cplx(0.5, 0.1 * drv), cplx(0.5, -0.1 * drv), cplx(-0.3, 0);
      H.get_map(t) = Ht;
    }
  }
  void sigma_row(herm_matrix_hodlr &S, int T, dlr_info &dlr) const {
    for (int tp = 0; tp <= T; tp++) {
      S.set_ret_curr(T, tp, SR(T, tp));
      S.set_les_curr(tp, T, SL(tp, T));
    }
    for (int j = 0; j < S.r(); j++) S.set_tv(T, j, Stv(T, dlr.it0B(j)));
  }
  void start(dyson &D, herm_matrix_hodlr &G, herm_matrix_hodlr &S, function &H, dlr_info &dlr) const {
    Integration::Integrator I(k);
    for (int j = 0; j < S.r(); j++) {
      DMatrix sm = -(1. + xi * fb) * std::exp(-eb * dlr.it0B(j)) * V2 * Mv;
      S.set_mat(j, sm);
    }
    for (int T = 0; T <= k; T++) sigma_row(S, T, dlr);
    for (int T = 0; T <= k; T++)
      for (int tp = T + 1; tp <= k; tp++) S.set_ret_curr(T, tp, SR(T, tp));
    D.dyson_mat(G, mu, H, S, false, 1.0);
    G.initGMConvTensor(dlr);
    D.dyson_start(G, mu, H, S, I, h);
  }
  void step(dyson &D, herm_matrix_hodlr &G, herm_matrix_hodlr &S, function &H, dlr_info &dlr, int T) const {
    Integration::Integrator I(k);
    G.update_blocks(I);
    S.update_blocks(I);
    D.extrapolate(G, I);
    sigma_row(S, T, dlr);
    D.dyson_timestep(T, G, mu, H, S, I, h);
  }
  void finish(herm_matrix_hodlr &G, herm_matrix_hodlr &S) const {
    Integration::Integrator I(k);
    for (int i = 0; i <= k; i++) {
      G.update_blocks(I);
      S.update_blocks(I);
    }
  }
};

struct SolverCase {
  int nao, xi;
  bool rho;
};
std::string solver_name(const ::testing::TestParamInfo<SolverCase> &i) {
  return "nao" + std::to_string(i.param.nao) + (i.param.xi == -1 ? "_fermi" : "_bose") +
         (i.param.rho ? "_rhodiag" : "_rhohoriz");
}

// uninterrupted run at (nt, nlvl) to the end (finished)
struct BathRun {
  dlr_info &dlr;
  int nt, nlvl;
  double svdtol;
  const Bath &B;
  int r = 0;
  std::unique_ptr<herm_matrix_hodlr> G, S;
  std::unique_ptr<dyson> D;
  std::unique_ptr<function> H;
  BathRun(dlr_info &d, int n, int l, double tol, const Bath &b) : dlr(d), nt(n), nlvl(l), svdtol(tol), B(b) {
    G = std::make_unique<herm_matrix_hodlr>(nt, dlr.r(), nlvl, svdtol, B.NO, B.NO, B.xi, B.k);
    S = std::make_unique<herm_matrix_hodlr>(nt, dlr.r(), nlvl, svdtol, B.NO, B.NO, B.xi, B.k);
    D = std::make_unique<dyson>(nt, B.NO, B.k, dlr, B.rho, true);
    H = std::make_unique<function>(nt, B.NO, B.NO);
    B.fill_H(*H);
  }
  void start() { B.start(*D, *G, *S, *H, dlr); }
  void steps(int T0, int T1) {
    for (int T = T0; T < T1; T++) B.step(*D, *G, *S, *H, dlr, T);
  }
  void finish() { B.finish(*G, *S); }
  void checkpoint(const std::string &fn) {
    h5e::File out(fn, h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);
    G->write_checkpoint_hdf5(out, "G/");
    S->write_checkpoint_hdf5(out, "S/");
    D->write_checkpoint_hdf5(out, "D/");
    H->write_checkpoint_hdf5(out, "H/");
  }
  // continue a stopped run from its checkpoint on (nt2, nlvl2)
  void restart_resized(const std::string &fn, int nt2, int nlvl2, report_t *rep) {
    h5e::File in(fn, h5e::File::ReadOnly);
    G = std::make_unique<herm_matrix_hodlr>(herm_matrix_hodlr::from_checkpoint_resized(in, "G/", nt2, nlvl2, rep));
    S = std::make_unique<herm_matrix_hodlr>(herm_matrix_hodlr::from_checkpoint_resized(in, "S/", nt2, nlvl2));
    D = std::make_unique<dyson>(in, "D/", dlr, nt2);
    H = std::make_unique<function>(nt2, B.NO, B.NO);   // h(t) is given analytically: rebuild on the new grid
    B.fill_H(*H);
    nt = nt2;
    nlvl = nlvl2;
  }
};
}  // namespace

class ResizeSolver : public ::testing::TestWithParam<SolverCase> {};
// checkpoint after time step N-1 of an nt = N run (the last step, before the final update_blocks: the state SC_example
// writes as its extension seed), resize to 2N with one more level, continue: bitwise equal to the uninterrupted 2N run.
TEST_P(ResizeSolver, CheckpointRefineBitwise) {
  const SolverCase c = GetParam();
  Bath B(c.nao, c.xi, c.rho);
  int r = 0;
  dlr_info dlr(r, 40., 1e-12, B.beta, B.NO, B.xi);
  const double svdtol = 1e-10;
  for (int stop : {63, 37}) {
    BathRun U(dlr, 128, 4, svdtol, B), O(dlr, 64, 3, svdtol, B);
    U.start();
    O.start();
    U.steps(B.k + 1, stop + 1);
    O.steps(B.k + 1, stop + 1);
    const std::string fn = fname("solver_ckpt");
    O.checkpoint(fn);
    report_t rep;
    O.restart_resized(fn, 128, 4, &rep);
    EXPECT_TRUE(rep.lossless) << "stop " << stop;
    expect_same_state(*O.G, *U.G, "G right after the resize, stop " + std::to_string(stop));
    U.steps(stop + 1, 128);
    O.steps(stop + 1, 128);
    U.finish();
    O.finish();
    expect_same_state(*O.G, *U.G, "G at the end, stop " + std::to_string(stop));
    expect_same_state(*O.S, *U.S, "Sigma at the end, stop " + std::to_string(stop));
    std::remove(fn.c_str());
  }
}

// general geometry (64/3 -> 100/2) from a checkpoint and from a completed output (64/3 -> 128/4): O(svdtol)
TEST_P(ResizeSolver, GeneralAndOutputAccurate) {
  const SolverCase c = GetParam();
  Bath B(c.nao, c.xi, c.rho);
  int r = 0;
  dlr_info dlr(r, 40., 1e-12, B.beta, B.NO, B.xi);
  const double svdtol = 1e-8;
  {   // checkpoint, general geometry
    BathRun U(dlr, 100, 2, svdtol, B), O(dlr, 64, 3, svdtol, B);
    U.start();
    O.start();
    U.steps(B.k + 1, 100);
    U.finish();
    O.steps(B.k + 1, 64);
    const std::string fn = fname("solver_gen");
    O.checkpoint(fn);
    report_t rep;
    O.restart_resized(fn, 100, 2, &rep);
    EXPECT_FALSE(rep.lossless);
    EXPECT_TRUE(rep.window_kept);
    O.steps(64, 100);
    O.finish();
    double s;
    const double e = max_diff(*O.G, *U.G, 99, &s);
    std::printf("[solver general %s] max |G_resized - G_uninterrupted| = %.2e (max |G| %.2e), rank diff %d\n",
                solver_name({c, 0}).c_str(), e, s, max_rank_diff(*O.G, *U.G));
    EXPECT_GT(e, 0.0);
    EXPECT_LT(e, 1e3 * svdtol * s);
    EXPECT_LE(max_rank_diff(*O.G, *U.G), 3);
    std::remove(fn.c_str());
  }
  {   // completed output (write_to_hdf5 after the final update_blocks), refining geometry: still not bitwise
    BathRun U(dlr, 128, 4, svdtol, B), O(dlr, 64, 3, svdtol, B);
    U.start();
    O.start();
    U.steps(B.k + 1, 128);
    U.finish();
    O.steps(B.k + 1, 64);
    O.finish();
    const std::string fn = fname("solver_out");
    {
      h5e::File out(fn, h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);
      O.G->write_to_hdf5(out, "G/", "g");
      O.S->write_to_hdf5(out, "S/", "g");
    }
    h5e::File in(fn, h5e::File::ReadOnly);
    report_t rep;
    O.G = std::make_unique<herm_matrix_hodlr>(
        herm_matrix_hodlr::from_output_resized(in, "G/", 128, 4, B.xi, svdtol, 0.2, "g", &rep));
    O.S = std::make_unique<herm_matrix_hodlr>(
        herm_matrix_hodlr::from_output_resized(in, "S/", 128, 4, B.xi, svdtol, 0.2, "g"));
    O.G->initGMConvTensor(dlr);   // not in the output
    O.D = std::make_unique<dyson>(128, B.NO, B.k, dlr, B.rho);
    O.H = std::make_unique<function>(128, B.NO, B.NO);
    B.fill_H(*O.H);
    EXPECT_FALSE(rep.lossless);
    EXPECT_EQ(O.G->tstp(), 63);
    O.steps(64, 128);
    O.finish();
    double s;
    const double e = max_diff(*O.G, *U.G, 127, &s);
    std::printf("[solver from output %s] max |G_resized - G_uninterrupted| = %.2e (max |G| %.2e)\n",
                solver_name({c, 0}).c_str(), e, s);
    EXPECT_GT(e, 0.0);
    EXPECT_LT(e, 1e3 * svdtol * s);
    std::remove(fn.c_str());
  }
}
INSTANTIATE_TEST_SUITE_P(Bath, ResizeSolver,
                         ::testing::Values(SolverCase{1, -1, false}, SolverCase{1, -1, true}, SolverCase{2, -1, false},
                                           SolverCase{2, -1, true}, SolverCase{1, 1, false}, SolverCase{1, 1, true},
                                           SolverCase{2, 1, false}, SolverCase{2, 1, true}),
                         solver_name);

// dyson checkpoint constructor with a new nt keeps the per-step timings of the common rows
TEST(ResizeDyson, CheckpointWithNewNt) {
  Bath B(2, -1, true);
  int r = 0;
  dlr_info dlr(r, 40., 1e-12, B.beta, B.NO, B.xi);
  BathRun O(dlr, 64, 3, 1e-10, B);
  O.start();
  O.steps(B.k + 1, 40);
  const std::string fn = fname("dyson");
  O.checkpoint(fn);
  h5e::File in(fn, h5e::File::ReadOnly);
  dyson D2(in, "D/", dlr, 200);
  const std::string f2 = fname("dyson2");
  {
    h5e::File out(f2, h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);
    O.D->write_timing(out, "a");
    D2.write_timing(out, "b");
  }
  h5e::File t(f2, h5e::File::ReadOnly);
  DMatrix a = t.getDataSet("a/timing").read<DMatrix>(), b = t.getDataSet("b/timing").read<DMatrix>();
  DMatrix la = t.getDataSet("a/timing_level").read<DMatrix>(), lb = t.getDataSet("b/timing_level").read<DMatrix>();
  ASSERT_EQ(b.rows(), 200);
  EXPECT_EQ((a - b.topRows(64)).cwiseAbs().maxCoeff(), 0.0);
  EXPECT_EQ(b.bottomRows(136).cwiseAbs().maxCoeff(), 0.0);
  EXPECT_GT(a.cwiseAbs().maxCoeff(), 0.0);
  ASSERT_EQ(lb.rows(), 200);
  EXPECT_EQ(lb.cols(), 4 * 7);   // floor(log2(200)) = 7
  for (int g = 0; g < 4; g++)
    EXPECT_EQ((la.block(0, g * 6, 64, 6) - lb.block(0, g * 7, 64, 6)).cwiseAbs().maxCoeff(), 0.0);
  std::remove(fn.c_str());
  std::remove(f2.c_str());
}

// ------------------------------------------------------------------------------------------------ SC_example style
namespace {
// The loop of SC_example/SC.cpp (Nambu 2x2, Delta + second-order Sigma via SC_gf2, Hartree-Fock Hmf), small sizes.
struct ScRun {
  dlr_info &dlr;
  int nt, nlvl, k = 5;
  double svdtol = 1e-8, h = 0.03, U = 2., phi0 = 0.2, mu = 0;
  int size = 2, xi = -1;
  std::unique_ptr<herm_matrix_hodlr> G, S;
  std::unique_ptr<dyson> D;
  function Hmf, phi, Uf, t0;
  SC_gf2 sc;
  ScRun(dlr_info &d, int n, int l, double h_ = 0.03) : dlr(d), nt(n), nlvl(l), h(h_), sc(d) {
    G = std::make_unique<herm_matrix_hodlr>(nt, dlr.r(), nlvl, svdtol, size, size, xi, k);
    S = std::make_unique<herm_matrix_hodlr>(nt, dlr.r(), nlvl, svdtol, size, size, xi, k);
    D = std::make_unique<dyson>(nt, size, k, dlr, true, false);
    Hmf = function(nt, size, size);
    make_drive();
  }
  // drive phi(t) (a short pulse) and t0 = diag(e^{i phi}, e^{-i phi}) on the current nt; U constant
  void make_drive() {
    phi = function(nt, 1, 1);
    t0 = function(nt, size, size);
    Uf = function(nt, 1, 1);
    for (int t = 0; t < nt; t++) {
      double tt = t * h;
      // zero for t <= k (the TTI bootstrap), a smooth pulse afterwards
      phi(t, 0, 0) = tt > 0.3 ? phi0 * std::exp(-std::pow((tt - 1.3) / 0.5, 2)) * std::pow(std::sin(2. * (tt - 0.3)), 2) : 0.;
    }
    phi(-1, 0, 0) = phi(0, 0, 0);
    for (int t = -1; t < nt; t++) {
      t0(t, 0, 0) = std::exp(II * phi(t, 0, 0));
      t0(t, 1, 1) = std::exp(-II * phi(t, 0, 0));
    }
    Uf.set_constant(U);
  }
  // ---- the loop of SC_example/SC.cpp, split into its parts so that a test can stop (and checkpoint) anywhere
  double tol = 1e-10;        // MatsubaraMaxErr = BootstrapMaxErr = CorrectorMaxErr
  int corr_iters = 7;        // CorrectorSteps
  void start() {
    matsubara();
    bootstrap_init();
    bootstrap_from(0);
  }
  void matsubara() {
    G->set_tstp_zero(-1);
    S->set_tstp_zero(-1);
    for (int iter = 0; iter < 400; iter++) {
      S->set_tstp_zero(-1);
      sc.solve_Delta(-1, t0, *G, *S);
      sc.solve_Sigma(-1, Uf, *G, *S);
      sc.solve_Sigma_Fock(-1, Uf, *G, Hmf);
      if (iter < 5) {
        Hmf(-1, 0, 1) += 0.0001;
        Hmf(-1, 1, 0) += 0.0001;
      }
      double err = D->dyson_mat(*G, mu, Hmf, *S, false);
      if (err < 1e-10 && iter > 10) break;
    }
    G->initGMConvTensor(dlr);
  }
  // HF start of the bootstrap: h(t) = h(-1) for t <= k (TTI), G(t <= k) from h and rho
  void bootstrap_init() {
    for (int t = 0; t <= k; t++) Hmf.get_map(t) = Hmf.get_map(-1);
    ZMatrix rhoIC(size, size);
    G->density_matrix(-1, dlr, rhoIC);
    D->green_from_H_dm(*G, mu, Hmf.get_map(-1), rhoIC, h, k);
  }
  // bootstrap iteration: Sigma(t <= k) from G, then dyson_start
  void bootstrap_sigma() {
    for (int t = 0; t <= k; t++) {
      S->set_tstp_zero(t);
      sc.solve_Delta(t, t0, *G, *S);
      sc.solve_Sigma(t, Uf, *G, *S);
    }
  }
  double bootstrap_dyson() {
    Integration::Integrator I(k);
    return D->dyson_start(*G, mu, Hmf, *S, I, h);
  }
  void bootstrap_from(int iter0) {
    for (int iter = iter0; iter < 200; iter++) {
      bootstrap_sigma();
      if (bootstrap_dyson() < tol) break;
    }
  }
  // one time step T: update_blocks (G, Sigma) -> extrapolate -> corrector {Sigma(+h) eval, dyson_timestep} -> final eval
  void update_G() { Integration::Integrator I(k); G->update_blocks(I); }
  void update_S() { Integration::Integrator I(k); S->update_blocks(I); }
  void extrapolate() { Integration::Integrator I(k); D->extrapolate(*G, I); }
  void sigma_eval(int T) {   // h(T) (Fock) and Delta + Sigma_2B at row T from the current G
    sc.solve_Sigma_Fock(T, Uf, *G, Hmf);
    S->set_tstp_zero(T);
    sc.solve_Delta(T, t0, *G, *S);
    sc.solve_Sigma(T, Uf, *G, *S);
  }
  double dyson_step(int T) {
    Integration::Integrator I(k);
    return D->dyson_timestep(T, *G, mu, Hmf.ptr(0), *S, I, h);
  }
  void final_eval(int T) {   // Sigma and h consistent with the final G of step T
    S->set_tstp_zero(T);
    sc.solve_Delta(T, t0, *G, *S);
    sc.solve_Sigma(T, Uf, *G, *S);
    sc.solve_Sigma_Fock(T, Uf, *G, Hmf);
  }
  // corrector iterations iter0.. of step T (Picard: Sigma(G) first, then dyson), then the final evaluation
  void corrector_from(int T, int iter0) {
    for (int iter = iter0; iter < corr_iters; iter++) {
      sigma_eval(T);
      if (dyson_step(T) < tol) break;
    }
    final_eval(T);
  }
  void steps(int T0, int T1) {
    for (int T = T0; T < T1; T++) {
      update_G();
      update_S();
      extrapolate();
      corrector_from(T, 0);
    }
  }
  void finish() {
    Integration::Integrator I(k);
    for (int i = 0; i <= k; i++) {
      G->update_blocks(I);
      S->update_blocks(I);
    }
  }
  void checkpoint(const std::string &fn) {
    h5e::File out(fn, h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);
    G->write_checkpoint_hdf5(out, "G/");
    S->write_checkpoint_hdf5(out, "S/");
    D->write_checkpoint_hdf5(out, "dyson/");
    Hmf.write_checkpoint_hdf5(out, "hmf/");
  }
  // the restart of SC_example with a longer final time: G, Sigma resized, dyson with the new nt, Hmf resized (slices
  // > tdone are written by the time steps), drive rebuilt on the new grid
  void restart_resized(const std::string &fn, int nt2, int nlvl2, report_t *rep) {
    h5e::File in(fn, h5e::File::ReadOnly);
    G = std::make_unique<herm_matrix_hodlr>(herm_matrix_hodlr::from_checkpoint_resized(in, "G/", nt2, nlvl2, rep));
    S = std::make_unique<herm_matrix_hodlr>(herm_matrix_hodlr::from_checkpoint_resized(in, "S/", nt2, nlvl2));
    D = std::make_unique<dyson>(in, "dyson/", dlr, nt2);
    Hmf = function(in, "hmf/");
    Hmf.resize(nt2);
    nt = nt2;
    nlvl = nlvl2;
    make_drive();
  }
  // plain restart (same nt, nlvl): the checkpoint constructors
  void restore(const std::string &fn) {
    h5e::File in(fn, h5e::File::ReadOnly);
    G = std::make_unique<herm_matrix_hodlr>(in, "G/");
    S = std::make_unique<herm_matrix_hodlr>(in, "S/");
    D = std::make_unique<dyson>(in, "dyson/", dlr);
    Hmf = function(in, "hmf/");
  }
  void rho(std::vector<ZMatrix> &out) {
    out.clear();
    ZMatrix M(size, size);
    for (int t = 0; t < nt; t++) {
      G->density_matrix(t, dlr, M);
      out.push_back(M);
    }
  }
};
}  // namespace

// ------------------------------------------------------------------------------------------------ restart points
// For every place where a user program may checkpoint inside the SC_example loop, a restart that resizes G and Sigma
// and continues correctly exists (doc 12 §6.5, table "checkpoint location -> next calls"). Model: SC_gf2 (nao 2),
// N = 16 / nlvl 1, h = 0.05 (the pulse starts at step 7), checkpoint inside time step T = 15 (or in the bootstrap),
// continued to
//   nt 32 / nlvl 2 (refining: compared BITWISE with an uninterrupted run, every checkpoint dataset of G and Sigma)
//   nt 24 / nlvl 2 (general: max |dG| <= 1e3 svdtol max|G|, rank difference <= 3).
// Kept small because ctest runs every case in its own process (the uninterrupted references are recomputed per case).
// Each case stops at its point, writes G, Sigma, dyson and h(t) (user-side state, plus the iteration counter / last
// error where noted), resizes with from_checkpoint_resized and resumes with the driver of that case.
class ResizeRestartPoint : public ::testing::Test {
 protected:
  static constexpr int N = 16, L = 1, T = 15;
  static constexpr double H = 0.05;
  struct Target { int nt, nlvl; bool refine; };
  static inline const Target targets[2] = {{32, 2, true}, {24, 2, false}};
  static inline int r_ = 0;
  static inline std::unique_ptr<dlr_info> dlr;
  static inline std::unique_ptr<ScRun> U[2];        // uninterrupted runs at the new grids
  static inline std::string base;                    // checkpoint after time step T-1 (state C)
  static void SetUpTestSuite() {
    dlr = std::make_unique<dlr_info>(r_, 100., 1e-12, 10., 2, -1);
    for (int i = 0; i < 2; i++) {
      U[i] = std::make_unique<ScRun>(*dlr, targets[i].nt, targets[i].nlvl, H);
      U[i]->start();
      U[i]->steps(U[i]->k + 1, targets[i].nt);
      U[i]->finish();
    }
    base = fname("restart_base");
    ScRun O(*dlr, N, L, H);
    O.start();
    O.steps(O.k + 1, T);
    O.checkpoint(base);
  }
  static void TearDownTestSuite() {
    std::remove(base.c_str());
    for (auto &u : U) u.reset();
    dlr.reset();
  }
  // R: the run restored from `base` (step T-1 done), to be advanced to the checkpoint point by the test
  std::unique_ptr<ScRun> from_base() {
    auto R = std::make_unique<ScRun>(*dlr, N, L, H);
    R->restore(base);
    return R;
  }
  // checkpoint R, then for both targets: resize, `resume` (finishes time step T, or the bootstrap), run to the end,
  // compare with the uninterrupted run. `T_next`: first time step of the plain loop after `resume`.
  void check(ScRun &R, const std::string &what, const std::function<void(ScRun &)> &resume, int T_next = T + 1,
             const std::function<void(ScRun &)> &probe = nullptr) {
    const std::string fn = fname("restart_point");
    R.checkpoint(fn);
    for (int i = 0; i < 2; i++) {
      const Target &tg = targets[i];
      ScRun X(*dlr, N, L, H);
      report_t rep;
      X.restart_resized(fn, tg.nt, tg.nlvl, &rep);
      if (probe && tg.refine) probe(X);
      resume(X);
      X.steps(T_next, tg.nt);
      X.finish();
      const std::string tag = what + (tg.refine ? " (refining " : " (general ") + std::to_string(tg.nt) + "/" +
                              std::to_string(tg.nlvl) + ")";
      if (tg.refine) {
        EXPECT_TRUE(rep.lossless) << tag;
        expect_same_state(*X.G, *U[i]->G, tag + " G");
        expect_same_state(*X.S, *U[i]->S, tag + " Sigma");
      } else {
        double sc;
        const double e = max_diff(*X.G, *U[i]->G, tg.nt - 1, &sc);
        std::printf("[restart point %s] max |G - G_uninterrupted| = %.2e (max |G| %.2e; window kept %d, %d blocks "
                    "rebuilt)\n", tag.c_str(), e, sc, (int)rep.window_kept, rep.rebuilt_blocks);
        EXPECT_LT(e, 1e3 * X.svdtol * sc) << tag;
        EXPECT_LE(max_rank_diff(*X.G, *U[i]->G), 3) << tag;
      }
    }
    std::remove(fn.c_str());
  }
};

// 1. step T-1 converged, before update_blocks (state C; SC_example, mpi_example)
//    loaded: tstp() = T-1, can_extrap false.  next: update_blocks (G, Sigma) -> extrapolate -> corrector from iter 0
TEST_F(ResizeRestartPoint, Case1_BeforeUpdateBlocks) {
  auto R = from_base();
  EXPECT_EQ(R->G->tstp(), T - 1);
  EXPECT_FALSE(R->G->can_extrap());
  check(*R, "1 before update_blocks", [](ScRun &X) { X.steps(T, T + 1); });
}

// 2. after update_blocks, before extrapolate. loaded: tstp() = T, can_extrap true. next: extrapolate -> corrector
TEST_F(ResizeRestartPoint, Case2_AfterUpdateBlocks) {
  auto R = from_base();
  R->update_G();
  R->update_S();
  EXPECT_TRUE(R->G->can_extrap());
  check(*R, "2 after update_blocks", [](ScRun &X) {
    EXPECT_TRUE(X.G->can_extrap());
    EXPECT_EQ(X.G->tstp(), T);
    X.extrapolate();
    X.corrector_from(T, 0);
  });
}

// 6. after extrapolate, before the first corrector iteration (predictor in row T of G; Sigma's row T is stale).
//    next: corrector from iteration 0 (it starts with the Sigma evaluation). Bitwise: the predictor is stored exactly.
TEST_F(ResizeRestartPoint, Case6_AfterExtrapolate) {
  auto R = from_base();
  R->update_G();
  R->update_S();
  R->extrapolate();
  check(*R, "6 after extrapolate", [](ScRun &X) { X.corrector_from(T, 0); });
}

// 3. mid-corrector, after the Sigma(+h) evaluation of iteration n = 1 (G_1, Sigma(G_1)): user state = n.
//    next (Sigma first): corrector from iteration n (re-evaluates Sigma(G_1), identical), dyson, ...
TEST_F(ResizeRestartPoint, Case3_AfterSigmaEval) {
  auto R = from_base();
  R->update_G();
  R->update_S();
  R->extrapolate();
  R->sigma_eval(T);
  const double err0 = R->dyson_step(T);
  ASSERT_GE(err0, R->tol);   // iteration 0 did not converge, so the uninterrupted run does iteration 1
  R->sigma_eval(T);          // iteration 1: Sigma(G_1) -> checkpoint here
  check(*R, "3 after Sigma eval", [](ScRun &X) { X.corrector_from(T, 1); });
}

// 4. mid-corrector, after dyson_timestep of iteration n = 0, before the next Sigma evaluation (G_1, Sigma(G_0)):
//    user state = n and err_n. next (Sigma first): err_n < tol ? final evaluation : corrector from iteration n+1.
//    The trap: calling dyson_timestep FIRST solves again with Sigma(G_0) and returns G_1 (G^R bitwise; tv and < to
//    rounding, ~1e-12) with err ~ 1e-12 < CorrectorMaxErr, i.e. a fake convergence (the probe below asserts this).
TEST_F(ResizeRestartPoint, Case4_AfterDysonBeforeSigma) {
  auto R = from_base();
  R->update_G();
  R->update_S();
  R->extrapolate();
  R->sigma_eval(T);
  const double err0 = R->dyson_step(T);
  ASSERT_GE(err0, R->tol);
  auto resume = [err0](ScRun &X) {
    if (err0 < X.tol) X.final_eval(T); else X.corrector_from(T, 1);
  };
  auto trap = [err0](ScRun &X) {
    // dyson first on a copy (the probe must not change X): err == 0 and row T unchanged
    herm_matrix_hodlr G(*X.G), S(*X.S);
    function H(X.Hmf);
    ZMatrix a(2, 2), b(2, 2);
    std::vector<ZMatrix> ret, les, tv;
    for (int tp = 0; tp <= T; tp++) {
      X.G->get_ret(T, tp, a); ret.push_back(a);
      X.G->get_les(tp, T, a); les.push_back(a);
    }
    for (int m = 0; m < X.G->r(); m++) { X.G->get_tv(T, m, a); tv.push_back(a); }
    Integration::Integrator I(X.k);
    dyson D(X.nt, 2, X.k, *dlr, true, false);
    const double err = D.dyson_timestep(T, G, X.mu, H.ptr(0), S, I, X.h);
    double dr = 0, dl = 0, dt = 0;
    for (int tp = 0; tp <= T; tp++) {
      G.get_ret(T, tp, b); dr = std::max(dr, (b - ret[tp]).cwiseAbs().maxCoeff());
      G.get_les(tp, T, b); dl = std::max(dl, (b - les[tp]).cwiseAbs().maxCoeff());
    }
    for (int m = 0; m < X.G->r(); m++) { G.get_tv(T, m, b); dt = std::max(dt, (b - tv[m]).cwiseAbs().maxCoeff()); }
    // the correct (Sigma-first) iteration 1 on another copy, for its error
    herm_matrix_hodlr G2(*X.G), S2(*X.S);
    function H2(X.Hmf);
    std::swap(G2, *X.G); std::swap(S2, *X.S); std::swap(H2, X.Hmf);
    X.sigma_eval(T);
    const double err1 = D.dyson_timestep(T, *X.G, X.mu, X.Hmf.ptr(0), *X.S, I, X.h);
    std::swap(G2, *X.G); std::swap(S2, *X.S); std::swap(H2, X.Hmf);
    std::printf("[restart point 4, trap] err of iteration 0 = %.3g; dyson_timestep first: err = %.3g, row T changes by "
                "ret %.2g, tv %.2g, les %.2g; Sigma first (correct iteration 1): err = %.3g\n", err0, err, dr, dt, dl,
                err1);
    // dyson first re-solves with Sigma(G_0): G^R and G^tv of row T come back bitwise, only G^< moves a little, and the
    // reported error is far below the true residual of the Picard iteration (fake convergence)
    EXPECT_EQ(dr, 0.0);
    EXPECT_EQ(dt, 0.0);
    EXPECT_LT(err, 1e-2 * err1);
  };
  check(*R, "4 after dyson", resume, T + 1, trap);
}

// 10. G and Sigma checkpointed in different phases: G after its update_blocks, Sigma before its own (state C).
//     Each object is resized with its own state; next: Sigma.update_blocks -> extrapolate -> corrector.
TEST_F(ResizeRestartPoint, Case10_GAndSigmaInDifferentPhases) {
  auto R = from_base();
  R->update_G();
  EXPECT_EQ(R->G->tstp(), T);
  EXPECT_EQ(R->S->tstp(), T - 1);
  check(*R, "10 G after / Sigma before update_blocks", [](ScRun &X) {
    EXPECT_EQ(X.G->tstp(), T);
    EXPECT_EQ(X.S->tstp(), T - 1);
    X.update_S();
    X.extrapolate();
    X.corrector_from(T, 0);
  });
}

// 7. during the bootstrap (t <= k): after dyson_start of bootstrap iteration n = 1 (user state: n, err_n, h(t <= k)).
//    loaded: tstpmk = 0, tstp() = k. next (Sigma first): err_n < tol ? done : bootstrap from iteration n+1, then the
//    time steps from k+1. Nothing is archived yet, so this is bitwise on BOTH grids.
TEST_F(ResizeRestartPoint, Case7_MidBootstrap) {
  ScRun R(*dlr, N, L, H);
  R.matsubara();
  R.bootstrap_init();
  R.bootstrap_sigma();
  R.bootstrap_dyson();
  R.bootstrap_sigma();
  const double err1 = R.bootstrap_dyson();
  ASSERT_GE(err1, R.tol);
  EXPECT_EQ(R.G->tstpmk(), 0);
  check(R, "7 mid-bootstrap", [](ScRun &X) { X.bootstrap_from(2); }, R.k + 1);
}
