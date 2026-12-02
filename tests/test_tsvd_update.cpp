// WP-H: incremental TSVD of the HODLR blocks (doc 12 §4.3): the safety factor svddelta (working threshold
// svddelta*svdtol while a block is built, truncation to svdtol when it is complete), the accumulated truncation error
// estimate, checkpoint I/O of both, and the reference implementation of the original algorithm (svddelta = 1;
// bitwise at WP-H step 1, roundoff since step 2).
#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <unistd.h>

#include "h_nessi/herm_matrix_hodlr.hpp"
#include "h_nessi/blocks_keldysh.hpp"
#include "h_nessi/integration.hpp"
#include "h_nessi/read_inputfile.hpp"
#include "h_nessi/utils.hpp"
#include "common/test_util.hpp"

using namespace h_nessi;
namespace {
const cplx II(0, 1);
}

namespace h_nessi {
struct herm_matrix_hodlr_test_access {
  static void updatetsvd(herm_matrix_hodlr &G, block &B, const ZRowVector &row, int row_cur) {
    G.updatetsvd(B, row, row_cur);
  }
};
}  // namespace h_nessi
using TA = h_nessi::herm_matrix_hodlr_test_access;

namespace {
// ---------------------------------------------------------------- reference: the original algorithm (d9bd0a5)
// mgs and updatetsvd of src/herm_matrix_hodlr_update.cpp at d9bd0a5 without the timers (one threshold svdtol).
double ref_mgs(const ZMatrix &V, const ZRowVector &b, ZRowVector &x, ZRowVector &Vb) {
  int rank = V.cols();
  x = b;
  double initial_norm = x.norm();
  for (int i = 0; i < rank; i++) {
    std::complex<double> dot_val = V.col(i).dot(x);
    Vb(i) = dot_val;
    x -= Vb(i) * V.col(i);
  }
  double nrm = x.norm();
  if (nrm < 0.5 * initial_norm) {
    for (int i = 0; i < rank; i++) {
      std::complex<double> correction = V.col(i).dot(x);
      Vb(i) += correction;
      x -= correction * V.col(i);
    }
    nrm = x.norm();
  }
  if (nrm > 1e-15) {
    x = x / nrm;
  } else {
    nrm = 0.0;
    x.setZero();
  }
  return nrm;
}

struct RefBlock {
  ZMatrix U, V;
  DColVector S;
  int rank = 0;
};

void ref_init(RefBlock &B, const ZRowVector &y) {
  B.U = ZMatrix::Ones(1, 1);
  if (y.norm() > 1e-15) {
    B.S = y.norm() * DMatrix::Ones(1, 1);
    B.V = y.adjoint() / y.norm();
  } else {
    B.S = 0. * DMatrix::Ones(1, 1);
    B.V = ZMatrix::Zero(y.size(), 1);
  }
  B.rank = 1;
}

void ref_update(RefBlock &B, const ZRowVector &row, int row_cur, double svdtol) {
  int cols = B.V.rows();
  int rank = B.rank;
  double nrm;
  ZRowVector Vrow(rank);
  DColVector su(rank + 1);
  ZMatrix uout(row_cur, rank + 1), vout(cols, rank + 1);
  ZRowVector q(cols);
  ZRowVector b = row.adjoint();
  nrm = ref_mgs(B.V, b, q, Vrow);
  const ZRowVector Klast = Vrow.conjugate();
  ZMatrix unew, vnew;
  arrow_svd(B.S, Klast, nrm, unew, vnew, su);
  ZMatrix ufin(row_cur + 1, rank + 1);
  uout = B.U.block(0, 0, row_cur, rank) * unew.block(0, 0, rank, rank + 1);
  ufin.block(0, 0, row_cur, rank + 1) = uout.block(0, 0, row_cur, rank + 1);
  ufin.block(row_cur, 0, 1, rank + 1) = unew.block(rank, 0, 1, rank + 1);
  vout.block(0, 0, cols, rank) = B.V.block(0, 0, cols, rank);
  vout.block(0, rank, cols, 1) = q.transpose();
  vout = vout * vnew.block(0, 0, rank + 1, rank + 1);
  if (su(rank) < svdtol) {
    B.U = ufin.block(0, 0, row_cur + 1, rank);
    B.V = vout.block(0, 0, cols, rank);
    B.S = su.head(rank);
  } else {
    B.rank = rank + 1;
    B.U = ufin;
    B.V = vout;
    B.S = su;
  }
}

// ---------------------------------------------------------------- synthetic block
// m x n block with a slowly decaying spectrum: sum_p sigma_p x_p y_p^H with sigma_p = s0 * 10^(-p/dec), random complex
// x_p, y_p (orthonormalised), so that about one singular value per row update falls below a threshold.
ZMatrix synthetic_block(int m, int n, int np, double s0, double dec, unsigned seed) {
  std::srand(seed);
  ZMatrix X = ZMatrix::Random(m, np), Y = ZMatrix::Random(n, np);
  Eigen::HouseholderQR<Eigen::MatrixXcd> qx(X), qy(Y);
  Eigen::MatrixXcd Qx = qx.householderQ() * Eigen::MatrixXcd::Identity(m, np);
  Eigen::MatrixXcd Qy = qy.householderQ() * Eigen::MatrixXcd::Identity(n, np);
  ZMatrix B = ZMatrix::Zero(m, n);
  for (int p = 0; p < np; p++) B += s0 * std::pow(10.0, -p / dec) * (Qx.col(p) * Qy.col(p).adjoint());
  return B;
}

// rows of B through the library's updatetsvd (G supplies svdtol/svddelta); the first row as update_blocks does it
void library_build(herm_matrix_hodlr &G, block &b, const ZMatrix &B) {
  ZRowVector y = B.row(0);
  b.set_U(ZMatrix::Ones(1, 1));
  b.S() = y.norm() * DMatrix::Ones(1, 1);
  b.set_V(y.adjoint() / y.norm());
  b.set_rank(1);
  for (int a = 1; a < B.rows(); a++) TA::updatetsvd(G, b, B.row(a), a);
  b.materialize();   // as update_blocks does for a complete block (WP-H step 3)
}

double rec_err(const ZMatrix &B, block &b) {
  return (B - b.U() * b.S().asDiagonal() * b.V().adjoint()).norm();
}
}  // namespace

// svddelta = 1 (explicit; the library default is 0.2): the library update is the original algorithm (d9bd0a5).
// Since WP-H step 2 the products are evaluated without temporaries, which rounds differently: ranks are equal, the
// singular values and the block U S V^H agree to roundoff (singular vectors themselves may rotate within nearly
// degenerate subspaces, so they are not compared).
TEST(TsvdDelta, DeltaOneReproducesOriginalAlgorithm) {
  const int m = 120, n = 90;
  const double svdtol = 1e-7;
  ZMatrix B = synthetic_block(m, n, 60, 1.0, 6.0, 7);
  RefBlock R;
  ref_init(R, B.row(0));
  for (int a = 1; a < m; a++) ref_update(R, B.row(a), a, svdtol);
  const ZMatrix BR = R.U * R.S.asDiagonal() * R.V.adjoint();
  for (int variant = 0; variant < 2; variant++) {
    herm_matrix_hodlr G = variant == 0 ? herm_matrix_hodlr(64, 1, 2, svdtol, 1, 1, -1, 5, 1.0)
                                       : herm_matrix_hodlr(64, 1, 2, svdtol, 1, 1, -1, 5, 1);
    EXPECT_EQ(G.svddelta(), 1.0);
    block b(m, n, 1, svdtol);
    library_build(G, b, B);
    ASSERT_EQ(b.epsrank(), R.rank);
    ASSERT_EQ(b.U().rows(), m);
    const double dS = (b.S() - R.S).cwiseAbs().maxCoeff();
    const double dB = (b.U() * b.S().asDiagonal() * b.V().adjoint() - BR).norm();
    EXPECT_LE(dS, 1e-13 * R.S(0)) << "variant " << variant;
    EXPECT_LE(dB, 1e-13 * BR.norm()) << "variant " << variant;
    std::printf("variant %d: rank %d, max|dS| %.2e, |dB|_F %.2e (|B|_F %.2e)\n", variant, b.epsrank(), dS, dB, BR.norm());
  }
}

// svddelta < 1: after the completion truncation the block is close to a one-shot TSVD of the exact block (rank and
// error), much closer than the original algorithm; trunc_err() estimates the actual Frobenius error.
TEST(TsvdDelta, CompletionTruncationApproachesGlobalTsvd) {
  const int m = 400, n = 300;
  const double svdtol = 1e-6;
  ZMatrix B = synthetic_block(m, n, 80, 1.0, 8.0, 11);
  ZMatrix Ug, Vg;
  DColVector Sg;
  ZMatrix Bc = B;
  const int rglob = tsvd(Bc, Ug, Vg, Sg, svdtol);
  DColVector Sall;
  {
    ZMatrix B2 = B;
    svd(B2, Sall);
  }
  // Eckart-Young: the smallest Frobenius error of a rank-r approximation
  auto eopt = [&](int r) {
    double e = 0;
    for (int i = r; i < Sall.size(); i++) e += Sall(i) * Sall(i);
    return std::sqrt(e);
  };
  const double eglob = eopt(rglob);
  double err[3];
  int rank[3];
  const double deltas[3] = {1.0, 0.1, 0.01};
  for (int d = 0; d < 3; d++) {
    herm_matrix_hodlr G(64, 1, 2, svdtol, 1, 1, -1, 5, deltas[d]);
    block b(m, n, 1, svdtol);
    library_build(G, b, B);
    const int rwork = b.epsrank();
    if (deltas[d] < 1) b.truncate(svdtol);   // what update_blocks does when the block is complete
    rank[d] = b.epsrank();
    err[d] = rec_err(B, b);
    EXPECT_GE(rwork, rank[d]);
    for (int i = 0; i < rank[d]; i++) EXPECT_GE(b.S()(i), deltas[d] < 1 ? svdtol : 0.0);
    // the estimate sqrt(sum of discarded sigma^2) is the actual error up to roundoff (doc 12 §4.3)
    EXPECT_NEAR(b.trunc_err(), err[d], 0.02 * err[d]) << "delta " << deltas[d];
    std::printf("delta %5.2f: working rank %d final rank %d (global %d), error %.3f svdtol (global %.3f)\n", deltas[d],
                rwork, rank[d], rglob, err[d] / svdtol, eglob / svdtol);
  }
  // the original algorithm under-ranks and accumulates many discarded values
  EXPECT_LT(rank[0], rglob);
  EXPECT_GT(err[0], 4 * svdtol);
  // delta = 0.01: the rank of the global TSVD (+-1: a singular value at the threshold may land on either side) and
  // the optimal error at that rank up to a small fraction of svdtol; delta = 0.1: within ~1 svdtol of the optimum
  EXPECT_LE(std::abs(rank[2] - rglob), 1);
  EXPECT_LT(err[2], eopt(rank[2]) + 0.1 * svdtol);
  EXPECT_LE(std::abs(rank[1] - rglob), 1);
  EXPECT_LT(err[1], eopt(rank[1]) + 1.0 * svdtol);
  EXPECT_LT(err[1], 3 * svdtol);
  EXPECT_LT(err[1], err[0]);
}

// block::truncate: keeps S >= tol (at least min_rank), accumulates the removed values; nothing to do is a no-op.
TEST(TsvdDelta, BlockTruncate) {
  block b(5, 4, 3, 1e-3);
  b.set_U(ZMatrix::Random(5, 3));
  b.set_V(ZMatrix::Random(4, 3));
  b.S() = DColVector(3);
  b.S() << 1.0, 2e-3, 5e-4;
  ZMatrix U0 = b.U(), V0 = b.V();
  EXPECT_EQ(b.truncate(1e-3), 2);
  EXPECT_EQ(b.epsrank(), 2);
  EXPECT_EQ(b.U().cols(), 2);
  EXPECT_EQ(b.V().cols(), 2);
  EXPECT_EQ(b.S().size(), 2);
  EXPECT_EQ((b.U() - U0.leftCols(2)).norm(), 0.0);
  EXPECT_EQ((b.V() - V0.leftCols(2)).norm(), 0.0);
  EXPECT_DOUBLE_EQ(b.trunc_err2(), 5e-4 * 5e-4);
  EXPECT_EQ(b.truncate(1e-3), 2);   // no-op
  EXPECT_DOUBLE_EQ(b.trunc_err2(), 5e-4 * 5e-4);
  EXPECT_EQ(b.truncate(10.0), 1);   // min_rank 1
  EXPECT_DOUBLE_EQ(b.trunc_err2(), 5e-4 * 5e-4 + 2e-3 * 2e-3);
  block z(3, 3, 1, 1e-3);   // all-zero block: rank 1 with S = 0 stays rank 1
  z.set_U(ZMatrix::Ones(1, 1));
  z.set_V(ZMatrix::Zero(3, 1));
  z.S() = DColVector::Zero(1);
  EXPECT_EQ(z.truncate(1e-3), 1);
}

TEST(TsvdDelta, ConstructorChecksDelta) {
  EXPECT_THROW(herm_matrix_hodlr(64, 1, 2, 1e-7, 1, 1, -1, 5, 0.0), precondition_error);
  EXPECT_THROW(herm_matrix_hodlr(64, 1, 2, 1e-7, 1, 1, -1, 5, -0.1), precondition_error);
  EXPECT_THROW(herm_matrix_hodlr(64, 1, 2, 1e-7, 1, 1, -1, 5, 1.5), precondition_error);
  EXPECT_THROW(herm_matrix_hodlr(64, 1, 2, 1e-7, 1, 1, -1, 5, std::nan("")), precondition_error);
  herm_matrix_hodlr G(64, 1, 2, 1e-7, 1, 1, -1, 5, 0.25);
  EXPECT_EQ(G.svddelta(), 0.25);
  EXPECT_EQ(G.svdtol(), 1e-7);
  EXPECT_EQ(herm_matrix_hodlr::default_svddelta, 0.2);
  EXPECT_EQ(herm_matrix_hodlr(64, 1, 2, 1e-7, 1, 1, -1, 5).svddelta(), 0.2);
}

// ---------------------------------------------------------------- through update_blocks
namespace {
// nao = 2 few-pole data with Gaussian damping (numerically, not exactly, low rank); fills rows as a propagation does
struct Prop {
  int nt, nlvl, k, nao = 2;
  double hs = 0.05;
  cplx fR(int t, int tp, int i, int j) const {
    double d = (t - tp) * hs, g = std::exp(-0.3 * d * d);
    return -II * g * (std::exp(-II * (1.3 + 0.2 * i) * d) * (0.7 + 0.1 * j) + 0.3 * std::exp(-II * (0.4 * d + 0.2 * std::sin(t * hs) - 0.2 * std::sin(tp * hs))));
  }
  cplx fL(int t, int tp, int i, int j) const {   // G^<(t,tp), t <= tp
    double d = (t - tp) * hs, g = std::exp(-0.3 * d * d);
    return II * g * (0.4 * std::exp(-II * (0.9 + 0.1 * i) * d) + (0.1 + 0.05 * j) * std::exp(-II * 2.1 * d));
  }
  void fill(herm_matrix_hodlr &G, int T) const {
    for (int tp = 0; tp <= T; tp++) {
      ZMatrix Y(nao, nao), L(nao, nao);
      for (int i = 0; i < nao; i++)
        for (int j = 0; j < nao; j++) {
          Y(i, j) = fR(T, tp, i, j);
          L(i, j) = fL(tp, T, i, j);
        }
      G.set_ret_curr(T, tp, Y);
      G.set_les_curr(tp, T, L);
    }
  }
  void run(herm_matrix_hodlr &G, int T0, int T1) const {   // archive and fill rows T0..T1-1 (T0 >= k+1)
    Integration::Integrator I(k);
    for (int T = T0; T < T1; T++) {
      G.update_blocks(I);
      fill(G, T);
    }
  }
  void start(herm_matrix_hodlr &G) const {
    for (int T = 0; T <= k; T++) fill(G, T);
  }
  void finish(herm_matrix_hodlr &G) const {
    Integration::Integrator I(k);
    for (int i = 0; i <= k; i++) G.update_blocks(I);
  }
};
}  // namespace

// Complete blocks hold only singular values >= svdtol; an incomplete block keeps the working directions down to
// svddelta*svdtol; the values read back through get_ret/get_les are within a few svdtol of the data.
TEST(TsvdDelta, UpdateBlocksTruncatesCompleteBlocks) {
  Prop P{160, 4, 3};
  const double svdtol = 1e-8, delta = 0.1;
  herm_matrix_hodlr G(P.nt, 2, P.nlvl, svdtol, P.nao, P.nao, -1, P.k, delta);
  P.start(G);
  int incomplete_below_tol = 0;
  for (int T = P.k + 1; T < P.nt; T++) {
    P.run(G, T, T + 1);
    for (int b = 0; b < G.built_blocks(); b++) {
      const bool complete = G.blklen(b) == G.blkr2(b) - G.blkr1(b) + 1;
      for (int i = 0; i < P.nao; i++)
        for (int j = 0; j < P.nao; j++)
          for (block *B : {&G.ret().data().blocks()[b][i][j], &G.les().data().blocks()[b][i][j]}) {
            const double smin = B->S()(B->epsrank() - 1);
            if (complete && B->epsrank() > 1) EXPECT_GE(smin, svdtol) << "b " << b;
            if (!complete) {
              EXPECT_GE(smin, delta * svdtol) << "b " << b;
              if (smin < svdtol) incomplete_below_tol++;
            }
          }
    }
  }
  EXPECT_GT(incomplete_below_tol, 0) << "test setup: an incomplete block must hold working directions below svdtol";
  P.finish(G);
  double eR = 0, eL = 0;
  ZMatrix M(P.nao, P.nao);
  for (int t = 0; t < P.nt; t++)
    for (int tp = 0; tp <= t; tp++) {
      G.get_ret(t, tp, M);
      for (int i = 0; i < P.nao; i++)
        for (int j = 0; j < P.nao; j++) eR = std::max(eR, std::abs(M(i, j) - P.fR(t, tp, i, j)));
      G.get_les(tp, t, M);
      for (int i = 0; i < P.nao; i++)
        for (int j = 0; j < P.nao; j++) eL = std::max(eL, std::abs(M(i, j) - P.fL(tp, t, i, j)));
    }
  EXPECT_LT(eR, 4 * svdtol);
  EXPECT_LT(eL, 4 * svdtol);
  for (int b = 0; b < G.nbox(); b++)
    for (int i = 0; i < P.nao; i++)
      for (int j = 0; j < P.nao; j++) {
        block &R = G.ret().data().blocks()[b][i][j];
        if (R.epsrank() > 1) EXPECT_GE(R.S()(R.epsrank() - 1), svdtol);
      }
}

// Checkpoint in the middle of a propagation with svddelta < 1: svddelta and the error estimates are restored, and the
// restored object continues bitwise like the original (incomplete blocks keep their working directions).
TEST(TsvdDelta, CheckpointRoundTripWithDelta) {
  Prop P{120, 3, 3};
  herm_matrix_hodlr G(P.nt, 2, P.nlvl, 1e-8, P.nao, P.nao, -1, P.k, 0.05);
  P.start(G);
  P.run(G, P.k + 1, 70);
  const std::string fn = "tsvd_delta_ckpt_" + std::to_string(getpid()) + ".h5";
  std::remove(fn.c_str());
  {
    h5e::File out(fn, h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);
    G.write_checkpoint_hdf5(out, "G/");
  }
  h5e::File in(fn, h5e::File::ReadOnly);
  herm_matrix_hodlr G2(in, "G/");
  EXPECT_EQ(G2.svddelta(), 0.05);
  EXPECT_EQ(G2.svdtol(), 1e-8);
  for (int b = 0; b < G.nbox(); b++)
    for (int i = 0; i < P.nao; i++)
      for (int j = 0; j < P.nao; j++) {
        EXPECT_EQ(G2.ret().data().blocks()[b][i][j].trunc_err2(), G.ret().data().blocks()[b][i][j].trunc_err2());
        EXPECT_EQ(G2.les().data().blocks()[b][i][j].trunc_err2(), G.les().data().blocks()[b][i][j].trunc_err2());
      }
  // continue both to the end
  P.run(G, 70, P.nt);
  P.run(G2, 70, P.nt);
  P.finish(G);
  P.finish(G2);
  double e = 0;
  for (int b = 0; b < G.nbox(); b++)
    for (int i = 0; i < P.nao; i++)
      for (int j = 0; j < P.nao; j++)
        for (int c = 0; c < 2; c++) {
          block &A = c == 0 ? G.ret().data().blocks()[b][i][j] : G.les().data().blocks()[b][i][j];
          block &B = c == 0 ? G2.ret().data().blocks()[b][i][j] : G2.les().data().blocks()[b][i][j];
          ASSERT_EQ(A.epsrank(), B.epsrank());
          e = std::max(e, (A.U() - B.U()).cwiseAbs().maxCoeff());
          e = std::max(e, (A.V() - B.V()).cwiseAbs().maxCoeff());
          e = std::max(e, (A.S() - B.S()).cwiseAbs().maxCoeff());
          EXPECT_EQ(A.trunc_err2(), B.trunc_err2());
        }
  EXPECT_EQ(e, 0.0);
  std::remove(fn.c_str());
}

// A checkpoint written before WP-H (no svddelta / *_trunc_err2 datasets, format_version 3) reads as svddelta = 1
// with zero error estimates.
TEST(TsvdDelta, PreWphCheckpointReadsAsDeltaOne) {
  Prop P{64, 3, 2};
  herm_matrix_hodlr G(P.nt, 2, P.nlvl, 1e-8, P.nao, P.nao, -1, P.k, 0.1);
  P.start(G);
  P.run(G, P.k + 1, 40);
  const std::string fn = "tsvd_delta_old_" + std::to_string(getpid()) + ".h5";
  std::remove(fn.c_str());
  {
    h5e::File out(fn, h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);
    G.write_checkpoint_hdf5(out, "G/");
    out.unlink("G/svddelta");
    out.unlink("G/ret_trunc_err2");
    out.unlink("G/les_trunc_err2");
    EXPECT_EQ(out.getDataSet("G/format_version").read<int>(), 3);
  }
  h5e::File in(fn, h5e::File::ReadOnly);
  herm_matrix_hodlr G2(in, "G/");
  EXPECT_EQ(G2.svddelta(), 1.0);
  for (int b = 0; b < G2.nbox(); b++) EXPECT_EQ(G2.ret().data().blocks()[b][0][0].trunc_err2(), 0.0);
  std::remove(fn.c_str());
}

// find_param_optional: present -> read (errors as find_param), absent -> default kept.
TEST(TsvdDelta, FindParamOptional) {
  const std::string fn = "tsvd_delta_input_" + std::to_string(getpid()) + ".inp";
  {
    std::ofstream f(fn);
    f << "__svdtol=  1e-7\n__svddelta=  0.1\n__bad=  x\n";
  }
  std::vector<char> name(fn.begin(), fn.end());
  name.push_back(0);
  double d = 1.0;
  EXPECT_TRUE(find_param_optional(name.data(), "__svddelta=", d));
  EXPECT_EQ(d, 0.1);
  double e = 0.5;
  EXPECT_FALSE(find_param_optional(name.data(), "__nothere=", e));
  EXPECT_EQ(e, 0.5);
  EXPECT_THROW(find_param_optional(name.data(), "__bad=", e), std::runtime_error);
  std::remove(fn.c_str());
}

// ---------------------------------------------------------------- WP-H step 3: deferred rotations
// A block in the middle of its build (deferred form) gives the same contractions as its explicit copy; U()/V() are
// refused in the deferred form; materialize() gives the explicit form; a long build (several flushes) agrees with
// the reference implementation and keeps U, V orthonormal.
TEST(TsvdDeferred, ContractionsMatchExplicitForm) {
  const int m = 200, n = 150, k = 3;
  const double svdtol = 1e-8;
  ZMatrix B = synthetic_block(m, n, 70, 1.0, 7.0, 5);
  herm_matrix_hodlr G(64, 1, 2, svdtol, 1, 1, -1, 5, 1.0);   // delta = 1: one-threshold rank rule
  block b(m, n, 1, svdtol);
  ZRowVector y = B.row(0);
  b.set_U(ZMatrix::Ones(1, 1));
  b.S() = y.norm() * DMatrix::Ones(1, 1);
  b.set_V(y.adjoint() / y.norm());
  b.set_rank(1);
  const int mrows = 137;   // not a multiple of the flush interval: Qu holds appended rows
  for (int a = 1; a < mrows; a++) TA::updatetsvd(G, b, B.row(a), a);
  ASSERT_TRUE(b.deferred());
  EXPECT_THROW(b.U(), state_error);
  EXPECT_THROW(b.V(), state_error);
  EXPECT_THROW(b.Udata(), state_error);
  const int r = b.epsrank();
  EXPECT_EQ(b.urows(), mrows);
  const ZMatrix U = b.U_explicit(), V = b.V_explicit();
  ASSERT_EQ(U.rows(), mrows);
  ASSERT_EQ(V.rows(), n);
  ZMatrix X = ZMatrix::Random(mrows, k), Xc = ZMatrix::Random(n, k), T = ZMatrix::Random(r, k);
  ZMatrix t1(r, k), t2(r, k), Y1 = ZMatrix::Random(mrows, k), Y2 = Y1, W1 = ZMatrix::Random(n, k), W2 = W1;
  b.Ut_mul(zv(X), zmv(t1));
  t2 = U.transpose() * X;
  EXPECT_LT((t1 - t2).norm(), 1e-13 * t2.norm());
  b.Vh_mul(zv(Xc), zmv(t1));
  t2 = V.adjoint() * Xc;
  EXPECT_LT((t1 - t2).norm(), 1e-13 * t2.norm());
  b.Vt_mul(zv(Xc), zmv(t1));
  t2 = V.transpose() * Xc;
  EXPECT_LT((t1 - t2).norm(), 1e-13 * t2.norm());
  b.U_add(zv(T), zmv(Y1));
  Y2 += U * T;
  EXPECT_LT((Y1 - Y2).norm(), 1e-13 * Y2.norm());
  b.Uc_sub(zv(T), zmv(Y1));
  Y2 -= U.conjugate() * T;
  EXPECT_LT((Y1 - Y2).norm(), 1e-13 * Y2.norm());
  b.Vc_add(zv(T), zmv(W1));
  W2 += V.conjugate() * T;
  EXPECT_LT((W1 - W2).norm(), 1e-13 * W2.norm());
  EXPECT_LT((b.V_row(17) - V.row(17)).norm(), 1e-14);
  // conjugated and strided views (as the solvers pass them)
  ZMatrix X2 = ZMatrix::Random(mrows, 2 * k);
  Eigen::Map<ZMatrix, 0, Eigen::InnerStride<>> Xs(X2.data() + 1, mrows, k, Eigen::InnerStride<>(2));
  b.Ut_mul(zv(Xs, true), zmv(t1));
  t2 = U.transpose() * ZMatrix(Xs).conjugate();
  EXPECT_LT((t1 - t2).norm(), 1e-13 * t2.norm());
  // a large product (Eigen GEMM path)
  ZMatrix XL = ZMatrix::Random(mrows, 40), tl1(r, 40), tl2 = U.transpose() * XL;
  b.Ut_mul(zv(XL), zmv(tl1));
  EXPECT_LT((tl1 - tl2).norm(), 1e-13 * tl2.norm());
  cplx v = 0;
  for (int q = 0; q < r; q++) v += U(91, q) * b.S()(q) * std::conj(V(40, q));
  EXPECT_LT(std::abs(b.value(91, 40) - v), 1e-14);
  b.materialize();
  EXPECT_FALSE(b.deferred());
  EXPECT_LT((ZMatrix(b.U()) - U).norm(), 1e-15 * U.norm() + 1e-300);
  EXPECT_LT((ZMatrix(b.V()) - V).norm(), 1e-15 * V.norm() + 1e-300);
  // continuing the build after materialize() is allowed (it re-enters the deferred form)
  for (int a = mrows; a < m; a++) TA::updatetsvd(G, b, B.row(a), a);
  b.materialize();
  EXPECT_LT(rec_err(B, b), 5e-7);
}

TEST(TsvdDeferred, LongBuildMatchesReferenceAndStaysOrthonormal) {
  const int m = 700, n = 500;
  const double svdtol = 1e-9;
  ZMatrix B = synthetic_block(m, n, 120, 1.0, 9.0, 13);
  RefBlock R;
  ref_init(R, B.row(0));
  for (int a = 1; a < m; a++) ref_update(R, B.row(a), a, svdtol);
  herm_matrix_hodlr G(64, 1, 2, svdtol, 1, 1, -1, 5, 1.0);   // delta = 1: one-threshold rank rule
  block b(m, n, 1, svdtol);
  library_build(G, b, B);
  ASSERT_EQ(b.epsrank(), R.rank);
  const ZMatrix BR = R.U * R.S.asDiagonal() * R.V.adjoint();
  EXPECT_LT((ZMatrix(b.U()) * b.S().asDiagonal() * ZMatrix(b.V()).adjoint() - BR).norm(), 1e-13 * BR.norm());
  EXPECT_LT((b.S() - R.S).cwiseAbs().maxCoeff(), 1e-13 * R.S(0));
  auto orth = [](const ZMatrix &Q) { return (Q.adjoint() * Q - ZMatrix::Identity(Q.cols(), Q.cols())).norm(); };
  const double oR = std::max(orth(R.U), orth(R.V)), oD = std::max(orth(ZMatrix(b.U())), orth(ZMatrix(b.V())));
  std::printf("rank %d, orthogonality reference %.2e, deferred %.2e\n", b.epsrank(), oR, oD);
  // the reference itself loses ~4e-11 over 700 rows with JacobiSVD for the small SVD (no_bdcsvd, B38; ~5e-12 with the
  // former BDCSVD for n >= 40): JacobiSVD's U_A, V_A are orthonormal to ~1e-14 at n ~ 74, BDCSVD's to ~3e-15
  EXPECT_LT(oD, 1e-10);
  EXPECT_LT(oD, 10 * oR + 1e-13);
}

// ---------------------------------------------------------------- WP-H step 4: packed complete blocks
namespace {
// dense block (b, i, j) of a component from the element factors
ZMatrix dense_elem(block &B) { return ZMatrix(B.U()) * B.S().asDiagonal() * ZMatrix(B.V()).adjoint(); }
}  // namespace

// apply_packed reproduces the per-element products of every solver pattern (nao = 3, so that the groups differ from
// the elements), and the packed views equal the factors before packing.
TEST(TsvdPacked, ApplyPackedMatchesPerElement) {
  Prop P{96, 3, 3, 3};
  herm_matrix_hodlr G(P.nt, 2, P.nlvl, 1e-9, P.nao, P.nao, -1, P.k, 0.3);
  P.start(G);
  P.run(G, P.k + 1, P.nt);
  P.finish(G);
  const int no = P.nao, kc = 2;   // kc: number of columns of the operands (nao in the solvers)
  for (int b = 0; b < G.nbox(); b++) {
    ASSERT_TRUE(G.ret().data().packed(b));
    ASSERT_TRUE(G.les().data().packed(b));
    const int m = G.blklen(b), n = G.blkc2(b) - G.blkc1(b) + 1;
    for (int comp = 0; comp < 2; comp++) {
      blocks_list &L = comp == 0 ? G.ret().data() : G.les().data();
      const bool u_first = comp == 0;
      std::vector<ZMatrix> Xs(no), Ys(no), Yref(no);
      ZColVector scratch;
      // pattern A (c3 / les_it_int step 3): Y_h += alpha sum_g op2(F2) S op1(F1)^T X_g with F1 = U (op T), F2 = V (conj)
      // pattern B (lesadv / step 4): F1 = V (op H or T), F2 = U (as is or conj), mode += or -=
      struct Pat { bool f1U; int op1, op2, mode; cplx alpha; };
      for (Pat pt : {Pat{true, 1, 2, 1, 1.0}, Pat{false, 3, 0, 1, cplx(0.3, -0.2)}, Pat{false, 1, 2, 2, 1.0},
                     Pat{true, 1, 2, 1, -0.05}}) {
        const int m1 = pt.f1U ? m : n, m2 = pt.f1U ? n : m;
        const bool f1_first = (pt.f1U == u_first);
        for (int g = 0; g < no; g++) Xs[g] = ZMatrix::Random(m1, kc);
        for (int h = 0; h < no; h++) { Ys[h] = ZMatrix::Random(m2, kc); Yref[h] = Ys[h]; }
        L.apply_packed(b, pt.f1U, pt.op1, pt.op2, pt.alpha, pt.mode, 0, m2, [&](int g) { return zv(Xs[g]); },
                       [&](int h) { return zmv(Ys[h]); }, scratch);
        for (int g = 0; g < no; g++)
          for (int h = 0; h < no; h++) {
            const int i = f1_first ? g : h, j = f1_first ? h : g;
            block &B = L.blocks()[b][i][j];
            ZMatrix F1 = pt.f1U ? ZMatrix(B.U()) : ZMatrix(B.V()), F2 = pt.f1U ? ZMatrix(B.V()) : ZMatrix(B.U());
            ZMatrix T = (pt.op1 == 1 ? ZMatrix(F1.transpose()) : ZMatrix(F1.adjoint())) * Xs[g];
            T = pt.alpha * (B.S().asDiagonal() * T);
            ZMatrix C = (pt.op2 == 0 ? F2 : ZMatrix(F2.conjugate())) * T;
            if (pt.mode == 1) Yref[h] += C; else Yref[h] -= C;
          }
        for (int h = 0; h < no; h++) EXPECT_LT((Ys[h] - Yref[h]).norm(), 1e-12 * (1 + Yref[h].norm())) << "b " << b;
      }
      // row-restricted F2 (les int3: V row 0 only, 1 x kc output)
      for (int g = 0; g < no; g++) Xs[g] = ZMatrix::Random(m, kc);
      std::vector<ZMatrix> Y1(no, ZMatrix::Zero(1, kc)), Y1r(no, ZMatrix::Zero(1, kc));
      L.apply_packed(b, true, 1, 2, cplx(-0.1, 0), 1, 0, 1, [&](int g) { return zv(Xs[g], true); },
                     [&](int h) { return zmv(Y1[h]); }, scratch);
      for (int g = 0; g < no; g++)
        for (int h = 0; h < no; h++) {
          const int i = (true == u_first) ? g : h, j = (true == u_first) ? h : g;
          block &B = L.blocks()[b][i][j];
          ZMatrix T = -0.1 * (B.S().asDiagonal() * (ZMatrix(B.U()).transpose() * Xs[g].conjugate()));
          Y1r[h] += ZMatrix(B.V()).row(0).conjugate() * T;
        }
      for (int h = 0; h < no; h++) EXPECT_LT((Y1[h] - Y1r[h]).norm(), 1e-12 * (1 + Y1r[h].norm()));
    }
  }
}

// Copies of an object with packed blocks own their packed storage; the element views of the copy point into it.
TEST(TsvdPacked, CopyRepointsPackedViews) {
  Prop P{64, 3, 2, 2};
  herm_matrix_hodlr *G = new herm_matrix_hodlr(P.nt, 2, P.nlvl, 1e-9, P.nao, P.nao, -1, P.k);
  P.start(*G);
  P.run(*G, P.k + 1, P.nt);
  P.finish(*G);
  ZMatrix ref = dense_elem(G->ret().data().blocks()[2][1][0]);
  herm_matrix_hodlr C(*G), A;
  A = *G;
  EXPECT_NE(C.ret().data().blocks()[2][1][0].Udata(), G->ret().data().blocks()[2][1][0].Udata());
  EXPECT_NE(A.les().data().blocks()[2][1][0].Vdata(), G->les().data().blocks()[2][1][0].Vdata());
  delete G;   // the copies must not reference G's storage
  EXPECT_EQ((dense_elem(C.ret().data().blocks()[2][1][0]) - ref).norm(), 0.0);
  EXPECT_EQ((dense_elem(A.ret().data().blocks()[2][1][0]) - ref).norm(), 0.0);
  ZMatrix M(P.nao, P.nao), M2(P.nao, P.nao);
  C.get_ret(40, 3, M);
  A.get_ret(40, 3, M2);
  EXPECT_EQ((M - M2).norm(), 0.0);
  // packed blocks are read-only
  EXPECT_THROW(C.ret().data().blocks()[2][1][0].set_U(ZMatrix::Ones(1, 1)), state_error);
}
