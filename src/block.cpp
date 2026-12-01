#include <iostream>
#include "h_nessi/block.hpp"
#include "h_nessi/utils.hpp"
#include "h_nessi/checks.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cstring>
#include <vector>


namespace h_nessi {

block::block(){
    rows_=0;
    cols_=0;
    epsrank_=0;
    svdtol_=0;
    S_=DColVector::Zero(epsrank_);
    urows_ = ucols_ = 0;      // U: 0 x 0
    vrows_ = cols_;           // V: cols x 0
    vcols_ = 0;
}

block::block(int rows,int cols,int epsrank,double svdtol) {
    // BK-1 (tier 1)
    HNESSI_ASSERT(rows >= 0 && cols >= 0 && epsrank >= 0 && svdtol >= 0, "block::block", HNESSI_KV(rows),
                  HNESSI_KV(cols), HNESSI_KV(epsrank), HNESSI_KV(svdtol));
    rows_=rows;
    cols_=cols;
    epsrank_=epsrank;
    svdtol_=svdtol;
    S_=DColVector::Zero(epsrank_);
    // U: epsrank x epsrank and V: cols x epsrank, zero (as before WP-H; always constructed with epsrank = 0)
    urows_ = ucols_ = epsrank_;
    vrows_ = cols_;
    vcols_ = epsrank_;
    U_ = ZColVector::Zero((Eigen::Index)urows_ * ucols_);
    V_ = ZColVector::Zero((Eigen::Index)vrows_ * vcols_);
}

// set_U / set_V leave the deferred form (WP-H step 3): the other factor must be explicit as well, so a deferred block
// is materialised first.
void block::set_U(const ZMatrix &U) {
    require_unpacked_("block::set_U");
    materialize();
    cplx *p = reshape_U_(U.rows(), U.cols(), U.rows(), U.cols());
    if(U.size() > 0) std::memcpy(p, U.data(), sizeof(cplx) * U.size());
}

void block::set_V(const ZMatrix &V) {
    require_unpacked_("block::set_V");
    materialize();
    cplx *p = reshape_V_(V.rows(), V.cols(), V.rows(), V.cols());
    if(V.size() > 0) std::memcpy(p, V.data(), sizeof(cplx) * V.size());
}

void block::materialize(void) {
    if(!deferred_) return;
    const int rf = ucols_, mf = urows_, p = qur_ - rf, r = quc_, n = vrows_;
    // U = [Uf Qu_top; Qu_bot] (RowMajor, packed)
    ZMatrix Ut(mf + p, r);
    Ut.topRows(mf).noalias() = Uf_() * Qu().topRows(rf);
    Ut.bottomRows(p) = Qu().bottomRows(p);
    // V = V0 Qv, back to RowMajor packed
    ZMatrix Vt(n, r);
    Vt.noalias() = V0_() * Qv();
    deferred_ = false;
    Qu_.resize(0); Qv_.resize(0);
    qur_ = quc_ = qvr_ = qvc_ = 0;
    std::memcpy(reshape_U_(mf + p, r, mf + p, r), Ut.data(), sizeof(cplx) * Ut.size());
    std::memcpy(reshape_V_(n, r, n, r), Vt.data(), sizeof(cplx) * Vt.size());
}

// ---------------------------------------------------------------------------------------- contractions (WP-H step 3)
namespace {
using SMapC = Eigen::Map<const ZMatrix, 0, Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>>;
using SMap = Eigen::Map<ZMatrix, 0, Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>>;
using Strd = Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>;

// C (mode 0: =, 1: +=, 2: -=) opA(A) * B, opA: 0 = A, 1 = A^T, 2 = conj(A), 3 = A^H; B conjugated if B.conj.
// opA(A) is C.rows x K, B is K x C.cols. Tiny products (M N K <= 256) use plain loops (the inlining of Eigen's
// coefficient-based kernels varies between translation units, up to 3x in time), skinny ones (N <= 8) the streaming
// kernels below, all others Eigen's GEMM.
template <bool cA, bool cB>
void small_mm(const cplx *Ap, long ars, long acs, const zview &B, const zmview &C, int M, int N, int K, int mode) {
  // real arithmetic (std::complex operator* checks for NaN/Inf and may call __muldc3)
  const double sa = cA ? -1.0 : 1.0, sb = cB ? -1.0 : 1.0;
  for(int i = 0; i < M; i++) {
    for(int j = 0; j < N; j++) {
      double re = 0, im = 0;
      const cplx *a = Ap + i*ars, *b = B.p + j*B.cs;
      for(int k = 0; k < K; k++) {
        const double xr = a[k*acs].real(), xi = sa * a[k*acs].imag();
        const double yr = b[k*B.rs].real(), yi = sb * b[k*B.rs].imag();
        re += xr*yr - xi*yi;
        im += xr*yi + xi*yr;
      }
      cplx &c = C.p[i*C.rs + j*C.cs];
      if(mode == 0) c = cplx(re, im); else if(mode == 1) c += cplx(re, im); else c -= cplx(re, im);
    }
  }
}

using OS = Eigen::OuterStride<>;
using ZMatrixCMj = Eigen::Matrix<cplx, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
// call f with a typed Eigen map of a view: unit column stride -> RowMajor map with outer stride, unit row stride ->
// ColMajor map with outer stride (both usable directly by GEMM), otherwise a fully strided map
template <class F> void with_map(const zview &X, F &&f) {
  if(X.cs == 1) f(Eigen::Map<ZMatrix, 0, OS>(const_cast<cplx*>(X.p), X.rows, X.cols, OS(X.rs)));
  else if(X.rs == 1) f(Eigen::Map<ZMatrixCMj, 0, OS>(const_cast<cplx*>(X.p), X.rows, X.cols, OS(X.cs)));
  else f(SMap(const_cast<cplx*>(X.p), X.rows, X.cols, Strd(X.rs, X.cs)));
}

// ---- skinny products (N = number of columns of B and C small, e.g. nao in the solvers): the factor A is streamed
// once along its contiguous direction, without the packing of a GEMM (measured 1.4-2x faster than Eigen's GEMM for
// N = 2, 16 <= M or K <= 4096). Real arithmetic; small work arrays on the stack, larger ones on the heap.
constexpr int SKINNY_N = 8;
struct work_ {
  double st[2048];
  std::vector<double> heap;
  double *get(std::size_t n) { if(n <= 2048) return st; heap.resize(n); return heap.data(); }
};
template <bool cB> inline void load_b(const zview &B, int k, int j, double &br, double &bi) {
  const cplx &b = B.p[k*B.rs + j*B.cs];
  br = b.real(); bi = cB ? -b.imag() : b.imag();
}
inline void store_c(const zmview &C, int i, int j, double re, double im, int mode) {
  cplx &c = C.p[i*C.rs + j*C.cs];
  if(mode == 0) c = cplx(re, im); else if(mode == 1) c += cplx(re, im); else c -= cplx(re, im);
}
// op(A)(i,k) = A[i + k*acs] (contiguous in i): C(:, j) (mode) sum_k op(A)(:, k) B(k, j)
template <bool cA, bool cB>
void skinny_axpy(const cplx *A, long acs, int M, int K, const zview &B, const zmview &C, int mode) {
  const int N = C.cols;
  work_ w;
  double *acc = w.get(2 * (std::size_t)N * M);
  for(std::size_t t = 0; t < 2 * (std::size_t)N * M; t++) acc[t] = 0;
  const double sa = cA ? -1.0 : 1.0;
  for(int k = 0; k < K; k++) {
    const double *a = reinterpret_cast<const double*>(A + k*acs);
    for(int j = 0; j < N; j++) {
      double br, bi;
      load_b<cB>(B, k, j, br, bi);
      double *t = acc + 2 * (std::size_t)j * M;
#pragma omp simd
      for(int i = 0; i < M; i++) {
        const double ar = a[2*i], ai = sa * a[2*i+1];
        t[2*i] += ar*br - ai*bi;
        t[2*i+1] += ar*bi + ai*br;
      }
    }
  }
  for(int i = 0; i < M; i++)
    for(int j = 0; j < N; j++) store_c(C, i, j, acc[2*((std::size_t)j*M + i)], acc[2*((std::size_t)j*M + i)+1], mode);
}
// op(A)(i,k) = A[i*ars + k] (contiguous in k): C(i, j) (mode) sum_k op(A)(i, k) B(k, j)
template <bool cA, bool cB>
void skinny_dot(const cplx *A, long ars, int M, int K, const zview &B, const zmview &C, int mode) {
  const int N = C.cols;
  work_ w;
  double *bt = w.get(2 * (std::size_t)N * K);   // B^T: bt[j][k], conjugated if cB
  for(int k = 0; k < K; k++)
    for(int j = 0; j < N; j++) load_b<cB>(B, k, j, bt[2*((std::size_t)j*K + k)], bt[2*((std::size_t)j*K + k)+1]);
  const double sa = cA ? -1.0 : 1.0;
  for(int i = 0; i < M; i++) {
    const double *a = reinterpret_cast<const double*>(A + i*ars);
    if(K <= 8) {   // short reduction: one pass over k with N accumulators
      double re[SKINNY_N] = {0}, im[SKINNY_N] = {0};
      for(int k = 0; k < K; k++) {
        const double ar = a[2*k], ai = sa * a[2*k+1];
        for(int j = 0; j < N; j++) {
          const double br = bt[2*((std::size_t)j*K + k)], bi = bt[2*((std::size_t)j*K + k)+1];
          re[j] += ar*br - ai*bi;
          im[j] += ar*bi + ai*br;
        }
      }
      for(int j = 0; j < N; j++) store_c(C, i, j, re[j], im[j], mode);
    } else {
      for(int j = 0; j < N; j++) {
        const double *b = bt + 2 * (std::size_t)j * K;
        double re = 0, im = 0;
#pragma omp simd reduction(+:re,im)
        for(int k = 0; k < K; k++) {
          const double ar = a[2*k], ai = sa * a[2*k+1];
          re += ar*b[2*k] - ai*b[2*k+1];
          im += ar*b[2*k+1] + ai*b[2*k];
        }
        store_c(C, i, j, re, im, mode);
      }
    }
  }
}

void zmm(const zview &A, int opA, const zview &B, const zmview &C, int mode) {
  const int M = C.rows, N = C.cols, K = (opA == 0 || opA == 2) ? A.cols : A.rows;
  HNESSI_ASSERT(B.rows == K && B.cols == N && ((opA == 0 || opA == 2) ? A.rows : A.cols) == M, "block::zmm",
                HNESSI_KV(M), HNESSI_KV(N), HNESSI_KV(K), HNESSI_KV(B.rows), HNESSI_KV(B.cols), HNESSI_KV(opA));
  const bool tA = opA == 1 || opA == 3, cA = opA >= 2;
  if(N <= SKINNY_N && M > 0 && K > 0 && (long)M * N * K > 256) {
    const long ars = tA ? A.cs : A.rs, acs = tA ? A.rs : A.cs;   // op(A)(i,k) = A.p[i*ars + k*acs]
    if(ars == 1 || (M == 1 && acs != 1)) {
      if(cA) { if(B.conj) skinny_axpy<true, true>(A.p, acs, M, K, B, C, mode); else skinny_axpy<true, false>(A.p, acs, M, K, B, C, mode); }
      else   { if(B.conj) skinny_axpy<false, true>(A.p, acs, M, K, B, C, mode); else skinny_axpy<false, false>(A.p, acs, M, K, B, C, mode); }
      return;
    }
    if(acs == 1) {
      if(cA) { if(B.conj) skinny_dot<true, true>(A.p, ars, M, K, B, C, mode); else skinny_dot<true, false>(A.p, ars, M, K, B, C, mode); }
      else   { if(B.conj) skinny_dot<false, true>(A.p, ars, M, K, B, C, mode); else skinny_dot<false, false>(A.p, ars, M, K, B, C, mode); }
      return;
    }
  }
  if((long)M * N * K <= 512) {
    const long ars = tA ? A.cs : A.rs, acs = tA ? A.rs : A.cs;   // a(i,k) = A.p[i*ars + k*acs]
    if(cA) { if(B.conj) small_mm<true, true>(A.p, ars, acs, B, C, M, N, K, mode); else small_mm<true, false>(A.p, ars, acs, B, C, M, N, K, mode); }
    else   { if(B.conj) small_mm<false, true>(A.p, ars, acs, B, C, M, N, K, mode); else small_mm<false, false>(A.p, ars, acs, B, C, M, N, K, mode); }
    return;
  }
  const zview Cv{C.p, C.rows, C.cols, C.rs, C.cs, false};
  with_map(A, [&](auto Am) {
    with_map(B, [&](auto Bm) {
      with_map(Cv, [&](auto Cm) {
        auto run = [&](const auto &Ax, const auto &Bx) {
          if(mode == 0) Cm.noalias() = Ax * Bx; else if(mode == 1) Cm.noalias() += Ax * Bx; else Cm.noalias() -= Ax * Bx;
        };
        auto withB = [&](const auto &Ax) { if(B.conj) run(Ax, Bm.conjugate()); else run(Ax, Bm); };
        switch(opA) {
          case 0: withB(Am); break;
          case 1: withB(Am.transpose()); break;
          case 2: withB(Am.conjugate()); break;
          default: withB(Am.adjoint()); break;
        }
      });
    });
  });
}
inline zview zvp(const cplx *p, int rows, int cols, long rs, long cs) { return zview{p, rows, cols, rs, cs, false}; }
// rows [r0, r0+n) of a view
inline zview rows_of(const zview &X, int r0, int n) { return zview{X.p + r0*X.rs, n, X.cols, X.rs, X.cs, X.conj}; }
inline zmview rows_of(const zmview &X, int r0, int n) { return zmview{X.p + r0*X.rs, n, X.cols, X.rs, X.cs}; }
}  // namespace

void zgemm_view(const zview &A, int opA, const zview &B, const zmview &C, int mode) { zmm(A, opA, B, C, mode); }

// explicit form: U is urows_ x ucols_ RowMajor (leading dimension ldu_()); deferred: U = [Uf Qu_top; Qu_bot], V = V0 Qv
// (V0 ColMajor)
void block::Ut_mul(const zview &X, const zmview &tmp) const {
  if(!deferred_) { zmm(zvp(up_(), urows_, ucols_, ldu_(), 1), 1, X, tmp, 0); return; }
  const int rf = ucols_, mf = urows_, p = qur_ - rf, k = X.cols;
  ZMatrix Z(rf, k);
  zmm(zvp(U_.data(), mf, rf, rf, 1), 1, rows_of(X, 0, mf), zmv(Z), 0);            // Uf^T X_top
  zmm(zvp(Qu_.data(), rf, quc_, quc_, 1), 1, zv(Z), tmp, 0);                        // Qu_top^T (...)
  if(p > 0) zmm(zvp(Qu_.data() + (long)rf*quc_, p, quc_, quc_, 1), 1, rows_of(X, mf, p), tmp, 1);
}
void block::U_add(const zview &T, const zmview &Y) const {
  if(!deferred_) { zmm(zvp(up_(), urows_, ucols_, ldu_(), 1), 0, T, Y, 1); return; }
  const int rf = ucols_, mf = urows_, p = qur_ - rf, k = T.cols;
  ZMatrix Z(rf, k);
  zmm(zvp(Qu_.data(), rf, quc_, quc_, 1), 0, T, zmv(Z), 0);
  zmm(zvp(U_.data(), mf, rf, rf, 1), 0, zv(Z), rows_of(Y, 0, mf), 1);
  if(p > 0) zmm(zvp(Qu_.data() + (long)rf*quc_, p, quc_, quc_, 1), 0, T, rows_of(Y, mf, p), 1);
}
void block::Uc_sub(const zview &T, const zmview &Y) const {
  if(!deferred_) { zmm(zvp(up_(), urows_, ucols_, ldu_(), 1), 2, T, Y, 2); return; }
  const int rf = ucols_, mf = urows_, p = qur_ - rf, k = T.cols;
  ZMatrix Z(rf, k);
  zmm(zvp(Qu_.data(), rf, quc_, quc_, 1), 2, T, zmv(Z), 0);
  zmm(zvp(U_.data(), mf, rf, rf, 1), 2, zv(Z), rows_of(Y, 0, mf), 2);
  if(p > 0) zmm(zvp(Qu_.data() + (long)rf*quc_, p, quc_, quc_, 1), 2, T, rows_of(Y, mf, p), 2);
}
void block::Vh_mul(const zview &X, const zmview &tmp) const {
  if(!deferred_) { zmm(zvp(vp_(), vrows_, vcols_, ldv_(), 1), 3, X, tmp, 0); return; }
  ZMatrix Z(vcols_, X.cols);
  zmm(zvp(V_.data(), vrows_, vcols_, 1, vrows_), 3, X, zmv(Z), 0);                  // V0^H X (V0 ColMajor)
  zmm(zvp(Qv_.data(), qvr_, qvc_, qvc_, 1), 3, zv(Z), tmp, 0);
}
void block::Vt_mul(const zview &X, const zmview &tmp) const {
  if(!deferred_) { zmm(zvp(vp_(), vrows_, vcols_, ldv_(), 1), 1, X, tmp, 0); return; }
  ZMatrix Z(vcols_, X.cols);
  zmm(zvp(V_.data(), vrows_, vcols_, 1, vrows_), 1, X, zmv(Z), 0);
  zmm(zvp(Qv_.data(), qvr_, qvc_, qvc_, 1), 1, zv(Z), tmp, 0);
}
void block::Vc_add(const zview &T, const zmview &Y) const {
  if(!deferred_) { zmm(zvp(vp_(), vrows_, vcols_, ldv_(), 1), 2, T, Y, 1); return; }
  ZMatrix Z(qvr_, T.cols);
  zmm(zvp(Qv_.data(), qvr_, qvc_, qvc_, 1), 2, T, zmv(Z), 0);
  zmm(zvp(V_.data(), vrows_, vcols_, 1, vrows_), 2, zv(Z), Y, 1);
}

ZMatrix block::U_explicit(void) const {
    if(!deferred_) return ZMatrixCMap(up_(), urows_, ucols_, Eigen::OuterStride<>(ldu_()));
    const int rf = ucols_, mf = urows_, p = qur_ - rf;
    ZMatrix Ut(mf + p, quc_);
    Ut.topRows(mf).noalias() = Uf_() * Qu().topRows(rf);
    Ut.bottomRows(p) = Qu().bottomRows(p);
    return Ut;
}

ZMatrix block::V_explicit(void) const {
    if(!deferred_) return ZMatrixCMap(vp_(), vrows_, vcols_, Eigen::OuterStride<>(ldv_()));
    ZMatrix Vt(vrows_, qvc_);
    Vt.noalias() = V0_() * Qv();
    return Vt;
}

void block::set_deferred_(const ZMatrix &Uf, const ZMatrix &Qu, const ZMatrix &V0, const ZMatrix &Qv) {
    HNESSI_ASSERT(Qu.rows() >= Uf.cols() && Uf.cols() >= 0 && Qu.cols() == Qv.cols() && Qv.rows() == V0.cols() &&
                  Qu.cols() == epsrank_, "block::set_deferred_", HNESSI_KV(Uf.cols()), HNESSI_KV(Qu.rows()),
                  HNESSI_KV(Qu.cols()), HNESSI_KV(Qv.rows()), HNESSI_KV(V0.cols()), HNESSI_KV(epsrank_));
    deferred_ = false;
    set_U(Uf);
    reshape_V_(V0.rows(), V0.cols(), V0.rows(), V0.cols());
    Eigen::Map<ZMatrixCM>(V_.data(), V0.rows(), V0.cols()) = V0;   // V0 is stored column-major
    Qu_ = Eigen::Map<const ZColVector>(Qu.data(), Qu.size());     // RowMajor packed
    qur_ = Qu.rows(); quc_ = Qu.cols();
    Qv_ = Eigen::Map<const ZColVector>(Qv.data(), Qv.size());
    qvr_ = Qv.rows(); qvc_ = Qv.cols();
    deferred_ = true;
}

ZRowVector block::V_row(int c) const {
    if(!deferred_) return Eigen::Map<const ZRowVector>(vp_() + (std::size_t)c * ldv_(), vcols_);
    return V0_().row(c) * Qv();
}

cplx block::value(int a, int c) const {
    if(!deferred_) {
        // the expression of blocks_list::get_compress before WP-H (bitwise)
        Eigen::Map<const DColVector> S(S_.data(), epsrank_);
        Eigen::Map<const ZColVector> Ua(up_() + (std::size_t)a * ldu_(), epsrank_);
        Eigen::Map<const ZColVector> Vc(vp_() + (std::size_t)c * ldv_(), epsrank_);
        return Vc.dot(Ua.cwiseProduct(S));
    }
    const int rf = ucols_, mf = urows_;
    ZRowVector ua = a < mf ? ZRowVector(Uf_().row(a) * Qu().topRows(rf)) : ZRowVector(Qu().row(rf + a - mf));
    ZColVector u = ua.transpose(), v = V_row(c).transpose();
    return v.dot(u.cwiseProduct(S_.head(epsrank_)));
}

namespace {
// make buf hold at least rows*cols elements; if it must grow, allocate max(rows*cols, row_cap*col_cap) exactly
cplx *reshape_buffer(ZColVector &buf, int rows, int cols, int row_cap, int col_cap) {
    const Eigen::Index need = (Eigen::Index)rows * cols;
    if(buf.size() < need) {
        const Eigen::Index cap = std::max(need, (Eigen::Index)std::max(row_cap, 0) * std::max(col_cap, 0));
        buf.resize(cap);   // exact (aligned) allocation, counted by allocated_elements(); contents not preserved
    }
    return buf.data();
}
}  // namespace

cplx *block::reshape_U_(int rows, int cols, int row_cap, int col_cap) {
    HNESSI_ASSERT(rows >= 0 && cols >= 0, "block::reshape_U_", HNESSI_KV(rows), HNESSI_KV(cols));
    cplx *p = reshape_buffer(U_, rows, cols, row_cap, col_cap);
    urows_ = rows;
    ucols_ = cols;
    return p;
}

cplx *block::reshape_V_(int rows, int cols, int row_cap, int col_cap) {
    HNESSI_ASSERT(rows >= 0 && cols >= 0, "block::reshape_V_", HNESSI_KV(rows), HNESSI_KV(cols));
    cplx *p = reshape_buffer(V_, rows, cols, row_cap, col_cap);
    vrows_ = rows;
    vcols_ = cols;
    return p;
}

void block::shrink_to_fit(void) {
    HNESSI_ASSERT(!deferred_, "block::shrink_to_fit", HNESSI_KV(deferred_));
    if(eu_) return;   // packed: no own buffers
    if(U_.size() != (Eigen::Index)urows_ * ucols_) {
        ZColVector nb = U_.head((Eigen::Index)urows_ * ucols_);
        U_.swap(nb);
    }
    if(V_.size() != (Eigen::Index)vrows_ * vcols_) {
        ZColVector nb = V_.head((Eigen::Index)vrows_ * vcols_);
        V_.swap(nb);
    }
}

int block::truncate(double tol, int min_rank){
    require_unpacked_("block::truncate");
    materialize();
    HNESSI_ASSERT(tol >= 0 && min_rank >= 0 && S_.size() == epsrank_ && ucols_ == epsrank_ && vcols_ == epsrank_,
                  "block::truncate", HNESSI_KV(tol), HNESSI_KV(min_rank), HNESSI_KV(S_.size()), HNESSI_KV(epsrank_));
    int r = 0;
    while(r < epsrank_ && S_(r) >= tol) r++;
    r = std::max(r, std::min(min_rank, epsrank_));
    if(r == epsrank_) return r;
    for(int i = r; i < epsrank_; i++) trunc_err2_ += S_(i)*S_(i);
    // keep the first r columns: repack in place (row a moves from a*epsrank to a*r <= a*epsrank, so a forward copy is
    // safe), then release the spare capacity
    for(int a = 0; a < urows_; a++)
        std::memmove(U_.data() + (std::size_t)a * r, U_.data() + (std::size_t)a * ucols_, sizeof(cplx) * r);
    for(int c = 0; c < vrows_; c++)
        std::memmove(V_.data() + (std::size_t)c * r, V_.data() + (std::size_t)c * vcols_, sizeof(cplx) * r);
    ucols_ = vcols_ = r;
    DColVector S = S_.head(r);
    S_.swap(S);
    epsrank_ = r;
    shrink_to_fit();
    return r;
}

void block::set_rank(int epsrank){
        HNESSI_ASSERT(epsrank >= 0, "block::set_rank", HNESSI_KV(epsrank));   // BK-2 (tier 1)
        epsrank_=epsrank;
}

} // namespace
