#pragma once
#include <algorithm>
#include <cstdint>

#include "block.hpp"
#include "blocks_keldysh.hpp"
#include <hdf5.h>
#include <chrono>
#include <fstream>
#include "integration.hpp"
#include "dlr.hpp"
#include "checks.hpp"

#ifdef INCLUDE_NESSI
// NESSi interoperability (BUGS B8, WP-N). Only the class template is needed for the declarations below; code that
// calls them includes "cntr/cntr.hpp" itself. The INCLUDE_NESSI macro is defined by the CMake option of the same name.
namespace cntr {
template <typename T> class herm_matrix;
}
#endif


extern "C"
{
  #include "dlr_c/dlr_c.h"
}

namespace h_nessi {

/**
 * @file herm_matrix_hodlr.hpp
 * @brief HODLR-backed storage for Hermitian two-time contour objects C(t,t').
 *
 * This header declares the class `herm_matrix_hodlr` which stores bosonic
 * (sig = +1) or fermionic (sig = -1) two-time contour functions C(t,t') in a
 * Hierarchical Off-Diagonal Low-Rank (HODLR) representation with additional
 * symmetry and direct-storage optimizations for near-diagonal blocks.
 *
 * The class supports matrix-valued contour functions (square matrices fully
 * supported). It exposes getters and setters for the different contour
 * components (retarded/lesser/tv/matsubara), I/O helpers for HDF5, and
 * utilities used by the time-stepping Dyson solver (SVD updates, direct
 * storage accessors, and convolution tensor initialization).
 */

/**
 * @class herm_matrix_hodlr
 * @brief HODLR container for Hermitian two-time Green's functions C(t,t').
 *
 * Purpose
 * -------
 * The `herm_matrix_hodlr` class encapsulates the geometry and numerical data
 * required to represent two-time contour objects using a HODLR layout. The
 * representation stores:
 * - Hierarchical low-rank blocks for off-diagonal regions (SVD compressed).
 * - Directly stored blocks near the diagonal for accuracy (triangular direct regions).
 * - Special storage for the last `k` timesteps used by the time-stepping
 *   algorithms (current-timestep buffers for retarded and lesser components).
 *
 * Key responsibilities
 * - Provide read/write accessors for the various contour components (ret/les/tv)
 * - Support SVD updates (incremental/thresholded) used during time stepping
 * - Provide geometry bookkeeping utilities (block indexing / direct storage)
 * - Support HDF5 checkpointing and small helper utilities used by Dyson
 *   time-stepping routines.
 */
class herm_matrix_hodlr{
  public:

    /* construction, destruction */
  /** Default constructor. Leaves the object in an empty/uninitialized state. */
  herm_matrix_hodlr();

  /**
   * Construct and initialize a HODLR hermitian matrix container.
   * @param nt Maximum number of time steps
   * @param r Number of DLR grid points on Matsubara axis
   * @param nlvl Number of hierarchical levels in the HODLR partitioning
   * @param svdtol Absolute threshold for the SVD truncation of the compressed blocks: singular values >= svdtol
   *        are kept (doc 12 §4.3)
   * @param size1 Column dimension of the contained orbital matrices
   * @param size2 Row dimension of the contained orbital matrices
   * @param sig +1 for bosonic, -1 for fermionic contour objects
   * @param k Integration order (number of previous timesteps retained)
   * @param svddelta Safety factor of the incremental TSVD (WP-H), 0 < svddelta <= 1: while a block is being built,
   *        directions with singular values down to svddelta*svdtol are kept; when the last row of the block has been
   *        added, the block is truncated to the singular values >= svdtol. Default 0.2 (maintainer decision);
   *        svddelta = 1 is the original one-threshold algorithm (bitwise). Smaller values bring the final ranks and errors close to a one-shot TSVD of the
   *        block at the cost of larger working ranks while the block is built (doc 12 §4.3, measured behaviour;
   *        no per-block accuracy guarantee).
   */
  herm_matrix_hodlr(int nt,int r,int nlvl,double svdtol,int size1,int size2,int sig,int k,
                    double svddelta = default_svddelta);

  /** WP-H: library default of the svddelta constructor argument. */
  static constexpr double default_svddelta = 0.2;

  /**
   * Copy constructor and copy assignment: deep copy of the complete state.
   * Every member is a value type (std::vector, Eigen matrix, ret_/les_/tv_blocks,
   * which hold only std::vector and Eigen members, and scalars); there are no raw
   * pointers or references, so the memberwise copy is an independent deep copy:
   * geometry, compressed blocks and their ranks, all direct stores, the current-
   * timestep window (tstpmk, circular buffers), mat, tv, GMConvTensMatrix,
   * timing and can_extrap. The copy can continue time stepping (update_blocks,
   * dyson_*) exactly like the original. Assignment replaces the target completely,
   * so the geometries of the two objects need not match beforehand.
   */
  herm_matrix_hodlr(const herm_matrix_hodlr &g) = default;
  herm_matrix_hodlr &operator=(const herm_matrix_hodlr &g) = default;
  /** Move constructor and move assignment (memberwise; added with resize, which builds the resized object next to the
   * old one and moves it in, and the from_*_resized factories, which return by value). The packed factors of complete
   * blocks live in heap buffers of the blocks_list that move with it, so the moved-to object is complete and
   * independent; the moved-from object is left empty (valid only for destruction or assignment). */
  herm_matrix_hodlr(herm_matrix_hodlr &&g) = default;
  herm_matrix_hodlr &operator=(herm_matrix_hodlr &&g) = default;

  /**
   * Construct from an HDF5 checkpoint file. Reads metadata and data stored
   * under `label` in the provided `h5e::File`.
   */
  herm_matrix_hodlr(h5e::File &in, std::string label);

  /** Map a time pair (t1,t2) into an index for directly stored column layout.
   * Precondition (tier 1): 0 <= t1 < nt and c1_dir(t1) <= t2 <= t1 (the pair lies in the yellow direct triangle).
   * @param t1 first time argument
   * @param t2 second time argument
   */
  int time2direct_col(int t1,int t2);

  /** Map a time pair (t1,t2) into a HODLR block index.
   * Precondition: 0 <= t1 < nt and 0 <= t2 < c1_dir(t1) (tier 1); a pair outside every compressed block throws
   * h_nessi::precondition_error (always on: it is only evaluated on the failure path).
   * @param t1 first time argument
   * @param t2 second time argument
   */
  int time2block(int t1,int t2);

  int nlvl(void) const {return nlvl_;};
  int nt(void) const {return nt_;};
  int ntau(void) const {return ntau_;};
  int r(void) const {return r_;};
  int size(void) const {return size1_;};
  int size1(void) const {return size1_;};
  int size2(void) const {return size2_;};
  int sig(void) const {return sig_;};
  int nbox(void) const {return nbox_;};
  int ndir(void) const {return ndir_;};
  int tstpmk(void) const {return tstpmk_;};
  int tstp(void) const {return tstpmk_ + k_;};
  int maxdir(void) const {return maxdir_;};
  /** Absolute SVD truncation threshold of the compressed blocks. */
  double svdtol(void) const {return svdtol_;};
  /** WP-H: safety factor of the incremental TSVD (working threshold svddelta*svdtol while a block is built). */
  double svddelta(void) const {return svddelta_;};
  /** resize with an explicit svdtol override (doc 12 §6.5): the svdtol the archived history was compressed with before
   * the (last) change; 0 if svdtol was never overridden. Written to checkpoints and outputs as `svdtol_previous`. */
  double svdtol_previous(void) const {return svdtol_previous_;};
  /** likewise for svddelta (`svddelta_previous`; 0 = never overridden) */
  double svddelta_previous(void) const {return svddelta_previous_;};
  /** Set the window start tstpmk (bootstrap reset to 0, restart). Tier 2: 0 <= tstpmk <= nt (HM-C14). */
  void set_tstpmk(int tstpmk) {
    HNESSI_REQUIRE(0 <= tstpmk && tstpmk <= nt_, "herm_matrix_hodlr::set_tstpmk", HNESSI_KV(tstpmk), HNESSI_KV(nt_));
    tstpmk_=tstpmk;
  };
  int k(void) const {return k_;};
  /** true between update_blocks and the first write into row tstp() (extrapolate, solver calls, setters of row tstp(),
   * Bubble1/2 and mpi_comm sets clear it; ST-6). map_* or raw-pointer writes do not (clear it yourself) */
  bool &can_extrap(void) {return can_extrap_;};


  ret_blocks &ret(void) {return ret_;};
  les_blocks &les(void)  {return les_;};
  tv_blocks &tv(void)  {return tv_;};
  double *mat(void) {return mat_.data();};
  double *GMConvTens(void) {return GMConvTensMatrix_.data();};
  DMatrix &GMConvTensMatrix(void) {return GMConvTensMatrix_;};
    
  /** Update all blocks that depend on the current state. The Integrator
   * `I` provides quadrature/weight tables potentially needed during
   * updates (e.g., when building direct-to-lowrank interfaces).
   * Tier 2: I.k() == k() (HM-U2, precondition_error) and 0 <= tstpmk() < nt() (HM-U1, state_error: at most
   * nt-k-1 time steps plus the final k+1 flush calls). */
  void update_blocks(Integration::Integrator &I);

  // Geometry accessors
  /** Number of blocks that have been built/initialized. */
  int built_blocks(void) const {return built_blocks_;};
  // Index preconditions of the geometry getters are tier 1 (HNESSI_ASSERT, HM-C15..C18).
  /** first row index of block blk (-1 <= blk < nbox; blk == -1 gives 0). */
  int blkr1(int blk) {
    HNESSI_ASSERT(-1 <= blk && blk < nbox_, "herm_matrix_hodlr::blkr1", HNESSI_KV(blk), HNESSI_KV(nbox_));
    if(blk==-1) return 0; else return blkr1_[blk];
  };
  /** last row index of block blk. */
  int blkr2(int blk) {check_blk_("herm_matrix_hodlr::blkr2", blk); return blkr2_[blk];};
  /** first column index of block blk. */
  int blkc1(int blk) {check_blk_("herm_matrix_hodlr::blkc1", blk); return blkc1_[blk];};
  /** last column index of block blk. */
  int blkc2(int blk) {check_blk_("herm_matrix_hodlr::blkc2", blk); return blkc2_[blk];};
  /** code level of block blk (1 = smallest blocks next to the diagonal, nlvl = the one big block; doc 11 §2) */
  int blklevel(int blk) const {check_blk_("herm_matrix_hodlr::blklevel", blk); return blklevel_[blk];};
  /** height of the direct square at the top of block blk (0 <= blk <= nbox; blk == nbox is the last square). */
  int blkdirheight(int blk)  {
    HNESSI_ASSERT(0 <= blk && blk <= nbox_, "herm_matrix_hodlr::blkdirheight", HNESSI_KV(blk), HNESSI_KV(nbox_));
    return blkdirheight_[blk];
  };
  /** column index of first directly stored element in row tstp */
  int c1_dir(int tstp) {check_t_("herm_matrix_hodlr::c1_dir", tstp); return c1_dir_[tstp];};
  /** row index of last directly stored element in column tstp */
  int r2_dir(int tstp) {check_t_("herm_matrix_hodlr::r2_dir", tstp); return r2_dir_[tstp];};
  /** number of directly stored elements in each row */
  int ntri(int tstp) {check_t_("herm_matrix_hodlr::ntri", tstp); return ntri_[tstp];};
  /** the current timestep minus k (integration order) */
  int tstpmk(void) {return tstpmk_;};
  /** number of built rows in each blocks */
  int blklen(int blkindex) {check_blk_("herm_matrix_hodlr::blklen", blkindex); return blklen_[blkindex];};
  /** number of directly stored lesser component elements */
  int len_les_dir_square() { return len_les_dir_square_; }
  /** index of triangluar direct region at row t */
  int t_to_dirlvl(int t) { check_t_("herm_matrix_hodlr::t_to_dirlvl", t); return t_to_dirlvl_[t]; }
  /** first index in les_dir_square_ for level lvl - data is stored as (i,j,t1,t2), row-major for time indices*/
  int les_dir_square_first_index(int lvl) {
    HNESSI_ASSERT(0 <= lvl && lvl <= nbox_, "herm_matrix_hodlr::les_dir_square_first_index", HNESSI_KV(lvl),
                  HNESSI_KV(nbox_));
    return les_dir_square_first_index_[lvl];
  }

    
  // Accessors (Get)
  // Preconditions (doc 61 §2.2-2.5). Single-element accessors and raw pointers are hot paths: their index checks are
  // tier 1 (HNESSI_ASSERT, Debug/RelWithAsserts only). last = min(tstp(), nt()-1) is the last row that is both
  // computed and allocated.
  //  - get_ret/get_les(t1,t2): 0 <= t1,t2 <= last; *_curr(t1,t2): max(t1,t2) in the window [tstpmk, tstpmk+k],
  //    min(t1,t2) >= 0; map_ret_curr/set_ret_curr(t1,t2): t1 in the window, 0 <= t2 <= max(t1,k) (t2 > t1 only for the
  //    bootstrap continuation entries t2 <= k); map_les_curr/set_les_curr(t1,t2): t2 in the window, 0 <= t1 <= max(t2,k); get_tv/set_tv/tvptr(t,tau): 0 <= t < nt, 0 <= tau < r; matptr/get_mat/set_mat(i): 0 <= i < r;
  //    Eigen-matrix arguments of get_mat/set_* must already have size1 x size2 (they are not resized).
  //  - The DLR evaluators (get_mat_tau*, get_tv_tau*, get_*_reversed, get_vt, density_matrix) check once per call
  //    (tier 2, precondition_error): dlr has r() and the orbital size of this object, 0 <= tau <= beta, the row
  //    tstp is computed (0 <= tstp <= last; density_matrix: -1 <= tstp <= last), Eigen outputs are large enough.
  /**
   * Evaluate the Matsubara/mixed component at DLR time `tau` and write the
   * real-valued matrix into `M`.
   */
  void get_mat_tau(double tau,                     dlr_info &dlr, DMatrix &M);
  /** Variant writing into a raw double buffer (row-major [i][j]) sized
   * size1_*size2_. */
  void get_mat_tau(double tau,                     dlr_info &dlr, double *M);
  /** Variant writing into a complex Eigen matrix. */
  void get_mat_tau(double tau,                     dlr_info &dlr, ZMatrix &M);
  /** Variant writing into a raw complex buffer. */
  void get_mat_tau(double tau,                     dlr_info &dlr, cplx *M);
  /** Evaluate tv component for timestep `tstp` at DLR time `tau`. */
  void get_tv_tau(int tstp, double tau,            dlr_info &dlr, ZMatrix &M);
  /** Variant writing into a complex Eigen matrix. */
  void get_tv_tau(int tstp, double tau,            dlr_info &dlr, cplx *M);
  /** Evaluate Matsubara/mixed component at a vector of DLR times. */
  void get_mat_tau_array(DColVector taus,          dlr_info &dlr, DMatrix &M);
  void get_mat_tau_array(DColVector taus,          dlr_info &dlr, double *M);
  void get_mat_tau_array(DColVector taus,          dlr_info &dlr, ZMatrix &M);
  void get_mat_tau_array(DColVector taus,          dlr_info &dlr, cplx *M);
  void get_tv_tau_array(int tstp, DColVector taus, dlr_info &dlr, ZMatrix &M);
  void get_tv_tau_array(int tstp, DColVector taus, dlr_info &dlr, cplx *M);
  /** Retrieve stored matsubara matrix at dlr index `i`. */
  void get_mat(int i,DMatrix &M);
  DMatrixMap map_mat(int i);
  /** Get matsubara component evaluated at points \beta-dlr(i) for i=0...r.  
   * dest is assumed to be a row-major double buffer [n][i][j] of size r_*size1_*size2_.
   */
  void get_mat_reversed(dlr_info &dlr, double *dest);
  void get_mat_reversed(dlr_info &dlr, std::complex<double> *dest);
  void get_mat_reversed(dlr_info &dlr, DMatrix &dest);
  void get_mat_reversed(dlr_info &dlr, DMatrix &dest, int i, int j);
  /** Retrieve the tv component for tstp t1 and dlr index t2 into `M`. */
  void get_tv(int t1,int t2,ZMatrix &M);
  void get_tv(int t1,int t2,cplx *M);
  ZMatrixMap map_tv(int t1,int t2);
  // (get_tv_trans, map_tv_trans and tvptr_trans were removed in WP6c, ISSUES H27: there is no orbital-transposed
  //  copy of tv any more. Writes through map_tv/tvptr are seen by every reader, e.g. get_vt, Bubble1, les_it_int.)
  /** Get mixed component evaluated at points \beta-dlr(i) for i=0...r.  
   * dest is assumed to be a row-major complex buffer [n][i][j] of size r_*size1_*size2_.
   */
  void get_tv_reversed(int tstp, dlr_info &dlr, cplx *dest);
  void get_tv_reversed(int tstp, dlr_info &dlr, ZMatrix &dest);
  void get_tv_reversed(int tstp, dlr_info &dlr, ZMatrix &dest, int i, int j);
  /** Retrieve vt (mixed component with switched contour arguments) for a given timestep. 
   * dest is assumed to be a row-major complex buffer [n][i][j] of size r_*size1_*size2_.
  */
  void get_vt(int tstp, dlr_info &dlr, cplx *dest);
  void get_vt(int tstp, dlr_info &dlr, ZMatrix &dest);
  void get_vt(int tstp, dlr_info &dlr, ZMatrix &dest, int i, int j);
  /** Retrieve the retarded component for times (t1,t2). */
  void get_ret(int t1,int t2,ZMatrix &M);
  void get_ret(int t1,int t2,cplx *M);
  /** Retrieve the lesser component for times (t1,t2). */
  void get_les(int t1,int t2,ZMatrix &M);
  void get_les(int t1,int t2,cplx *M);
  /** Retrieve retarded values from the current timestep circular buffer. */
  void get_ret_curr(int t,int tp,ZMatrix &M);
  void get_ret_curr(int t,int tp,cplx *M);
  ZMatrixMap map_ret_curr(int t,int tp);
  /** Retrieve retarded values from the 'correction' storage region
   * information directly below the direct region. stored in ret_corr_below_tri.
   */
  void get_ret_corr(int t,int tp,ZMatrix &M);
  void get_ret_corr(int t,int tp,cplx *M);
  /** Retrieve lesser values from the current timestep circular buffer. */
  void get_les_curr(int t,int tp,ZMatrix &M);
  void get_les_curr(int t,int tp,cplx *M);
  ZMatrixMap map_les_curr(int t,int tp);
  /** Compute or extract the density matrix for timestep `tstp`.
   * The result is written into `M` or into the raw buffer `res`. */
  void density_matrix(int tstp, dlr_info &dlr, DMatrix &M);
  void density_matrix(int tstp, dlr_info &dlr, ZMatrix &M);

  std::vector<cplx> &les_dir_square() { return les_dir_square_; }
  std::vector<cplx> &les_left_edge() { return les_left_edge_; }
  std::vector<cplx> &ret_left_edge() { return ret_left_edge_; } 

  // Mutators (Set)
  /** Store matsubara matrix at dlr index i from an Eigen matrix. */
  void set_mat(int i, const DMatrix &M);
  void set_mat(int i, const double *M);
  template <typename Derived>
  void set_mat(int i, const Eigen::MatrixBase<Derived>& expr) {
    HNESSI_ASSERT(expr.rows() == size1_ && expr.cols() == size2_, "herm_matrix_hodlr::set_mat", HNESSI_KV(expr.rows()),
                  HNESSI_KV(expr.cols()), HNESSI_KV(size1_));
    double* raw_dest_ptr = matptr(i);
    Eigen::Map<DMatrix> dest_map(raw_dest_ptr, size1_, size2_);
    dest_map = expr;
  }
  /** Store tv component (t1,t2) from an Eigen complex matrix. */
  void set_tv(int t1, int t2, const ZMatrix &M);
  void set_tv(int t1, int t2, const cplx* M);
  template <typename Derived>
  void set_tv(int t1, int t2, const Eigen::MatrixBase<Derived>& expr) {
    HNESSI_ASSERT(expr.rows() == size1_ && expr.cols() == size2_, "herm_matrix_hodlr::set_tv", HNESSI_KV(expr.rows()),
                  HNESSI_KV(expr.cols()), HNESSI_KV(size1_));
    if(t1 == tstpmk_+k_) can_extrap_ = false;   // ST-6
    cplx* raw_dest_ptr = tvptr(t1, t2);
    Eigen::Map<ZMatrix> dest_map(raw_dest_ptr, size1_, size2_);
    dest_map = expr;
  }
  /** Store retarded current-timestep buffer entry (t1,t2). */
  void set_ret_curr(int t1, int t2, const ZMatrix &M);
  void set_ret_curr(int t1, int t2, const cplx* M);
  template <typename Derived>
  void set_ret_curr(int t1, int t2, const Eigen::MatrixBase<Derived>& expr) {
    HNESSI_ASSERT(expr.rows() == size1_ && expr.cols() == size2_, "herm_matrix_hodlr::set_ret_curr",
                  HNESSI_KV(expr.rows()), HNESSI_KV(expr.cols()), HNESSI_KV(size1_));
    check_ret_curr_("herm_matrix_hodlr::set_ret_curr", t1, t2);
    if(t1 == tstpmk_+k_) can_extrap_ = false;   // ST-6
    cplx* raw_dest_ptr = curr_timestep_ret_ptr(t1, t2);
    Eigen::Map<ZMatrix> dest_map(raw_dest_ptr, size1_, size2_);
    dest_map = expr;
  }
  /** Store lesser current-timestep buffer entry (t1,t2). */
  void set_les_curr(int t1, int t2, const ZMatrix &M);
  void set_les_curr(int t1, int t2, const cplx* M);
  template <typename Derived>
  void set_les_curr(int t1, int t2, const Eigen::MatrixBase<Derived>& expr) {
    HNESSI_ASSERT(expr.rows() == size1_ && expr.cols() == size2_, "herm_matrix_hodlr::set_les_curr",
                  HNESSI_KV(expr.rows()), HNESSI_KV(expr.cols()), HNESSI_KV(size1_));
    check_les_curr_("herm_matrix_hodlr::set_les_curr", t1, t2);
    if(t2 == tstpmk_+k_) can_extrap_ = false;   // ST-6
    cplx* raw_dest_ptr = curr_timestep_les_ptr(t1, t2);
    Eigen::Map<ZMatrix> dest_map(raw_dest_ptr, size1_, size2_);
    dest_map = expr;
  }

  // Get/set for current timesteps
  // get_* copies FROM *this INTO G, set_* copies FROM G INTO *this; neither modifies its source.
  // Both objects must have the same nt, nlvl, r, size1, size2, sig and k (tier 2, h_nessi::precondition_error).
  /** Copy timestep `tstp` of *this into `G` (*this is not modified).
   * tstp == -1: copy the Matsubara component (mat); no window requirement.
   * tstp >= 0: copy row tstp of the retarded buffer, column tstp of the lesser
   * buffer (entries 0..nt) and the tv row; tstp must lie in the current
   * window [tstpmk, tstpmk+k] of both *this and G (tier 2, precondition_error). */
  void get_timestep_curr(int tstp,herm_matrix_hodlr &G);
  /** Copy the whole current window of *this into `G` (*this is not modified):
   * sets G.tstpmk = this->tstpmk and copies the k+1 timesteps tstpmk..tstpmk+k
   * (as above, without mat). Only the window is copied, not the archived
   * history (blocks, direct stores, left edges, mat, GMConvTens): G continues
   * time stepping consistently only if its archive already holds rows
   * 0..tstpmk-1 of the same function. Use operator= for a full copy.
   * G.can_extrap() is set to this->can_extrap() (the window includes slot T, which extrapolate reads). */
  void get_timestep_curr(herm_matrix_hodlr &G);
  /** Copy timestep `tstp` of `G` into *this (G is not modified); same pieces
   * and preconditions as get_timestep_curr(tstp,G). */
  void set_timestep_curr(int tstp,herm_matrix_hodlr &G);
  /** Copy the whole current window of `G` into *this (G is not modified):
   * sets this->tstpmk = G.tstpmk and copies timesteps tstpmk..tstpmk+k; this->can_extrap() = G.can_extrap(). */
  void set_timestep_curr(herm_matrix_hodlr &G);

  /** Raw pointer to matsubara matrix `i` storage (double buffer). */
  double *matptr(int i);

  /** Pointer to tv buffer for timestep `t` and DLR index `tau`. */
  cplx *tvptr(int t, int tau);

  /** Pointer to current les timestep buffer */
  cplx *curr_timestep_les_ptr(int t, int tp);

  /** Pointer to current ret timestep buffer */
  cplx *curr_timestep_ret_ptr(int t, int tp);

  /** Compute internal linear offset for tv storage. */
  int tv_offset(int t, int tau) {
    check_tv_("herm_matrix_hodlr::tv_offset", t, tau);
    return t*r_*size1_*size2_ + tau*size1_*size2_;
  }

  /** Pointer to directly stored retarded data in column-major order. */
  std::complex<double>* retptr_col(int t, int t1); // Directly stored data in col order

  /** Pointer to directly stored retarded correlated region (up to k+1 below diagonal). */
  std::complex<double>* retptr_corr(int t, int t1); // Directly stored data up to k+1 below diagonal

  // Algebraic operations on timesteps
  /** Increment the current timestep buffer for `tstp` by `alpha * G`. Tier 2 (HM-T5): G has the geometry of *this;
   * tstp == -1 (Matsubara) or tstp lies in the windows of both *this and G (G's slot is read). */
  void incr_timestep_curr(int tstp,herm_matrix_hodlr &G,cplx alpha);

  /** Scale stored current-timestep data for `tstp` by `alpha` (tstp == -1 or in the window; tier 1). */
  void smul_curr(int tstp,cplx alpha);

  /** Set the circular buffer corresponding to timestep `tstp` to zero. */
  void set_tstp_zero(int tstp);

  /** Zero all stored matsubara matrices. */
  void set_mat_zero(void);

  /** Zero tv entries for timestep `tstp`. */
  void set_tv_tstp_zero(int tstp);

  /** Zero retarded entries for timestep `tstp`. */
  void set_ret_tstp_zero(int tstp);

  /** Zero lesser entries for timestep `tstp`. */
  void set_les_tstp_zero(int tstp);

  // Mixed (Matsubara/real-time) convolution helpers
  /** Initialize the mixed-component convolution tensor using DLR info in `dlr`.
   * This allocates and fills the internal GMConvTensMatrix_. `dlr` must have the same xi, r and size as this object
   * (tier 2, h_nessi::precondition_error). It must be called after the last change of G^M (after the last
   * dyson_mat): the solvers check (ST-2) that the tensor belongs to the current G^M and throw h_nessi::state_error
   * otherwise. */
  void initGMConvTensor(dlr_info &dlr);
  /** 64-bit hash (FNV-1a over the bit patterns) of the G^M data; O(r*size1*size2). */
  std::uint64_t mat_hash() const;
  /** ST-2: true if the convolution tensor was built by initGMConvTensor from the current G^M. */
  bool gmconv_current() const;
  /** ST-2: throws h_nessi::state_error unless gmconv_current(); `where` names the calling routine. */
  void require_gmconv_current(const char *where, bool check_hash = true) const;

  // I/O and diagnostics
  /** Version written as `label/format_version` by write_checkpoint_hdf5.
   * 2: GMConvTensMatrix carries the xi factor (bosonic sign fix). Missing = 1.
   * 3: the orbital-transposed copy `tv_trans` is no longer written (WP6c, ISSUES H27).
   * The reader accepts 1..3 and ignores a `tv_trans` dataset in older files. */
  static constexpr int checkpoint_format_version = 3;

  /** Write a lightweight checkpoint containing the current runtime buffers. */
  void write_checkpoint_hdf5(h5e::File &out, std::string label);

  /** Write the full object to HDF5 under `label`. Prints a warning (h_nessi::detail::warn) if the k+1 final
   * update_blocks calls have not been made (tstpmk() < nt(): rows >= tstpmk are not in the archive written here).
   * If `geometry/<geometry_label>` already exists it must describe the same geometry (tier 2). */
  void write_to_hdf5(h5e::File &out, std::string label, std::string geometry_label = "");

  /** Write the density matrix (rho) to HDF5 using `dlr` for Matsubara transforms (all rows must be computed:
   * tstp() >= nt()-1, tier 2). */
  void write_rho_to_hdf5(h5e::File &out, std::string label, dlr_info &dlr);

  /** Write per-block ranks to HDF5 for diagnostics. */
  void write_rank_to_hdf5(h5e::File &out, std::string label);

  /** Write matsubara matrices to HDF5. */
  void write_mat_to_hdf5(h5e::File &out, std::string label);

  /** Write the current circular buffers to HDF5. */
  void write_curr_to_hdf5(h5e::File &out, std::string label);

  /** Write GL0 (left boundary) helper data to HDF5 (all rows must be computed: tstp() >= nt()-1, tier 2). */
  void write_GL0_to_hdf5(h5e::File &out, std::string label);

  /** Write GR0 (right boundary) helper data to HDF5 (all rows must be computed: tstp() >= nt()-1, tier 2). */
  void write_GR0_to_hdf5(h5e::File &out, std::string label);

  /**
   * @name Restart on a longer time grid (resize; doc 12 §6.5)
   * A run that has stopped (checkpoint, or completed output file) is continued to a later final time: the data of the
   * computed rows are mapped onto the HODLR partition of a new number of time steps `nt` and levels `nlvl`, and the
   * object is left in a state from which time stepping continues with the usual loop (update_blocks, extrapolate,
   * corrector iterations). r, svdtol, svddelta, size1, size2, sig and k are kept.
   *
   * Mapping (all cases): every block of the new partition whose first row, first and last column agree with a block
   * of the old partition, and that has archived exactly as many rows as the old block, takes over the old TSVD state
   * (U, S, V, the deferred rotations of a block being built, the truncation-error estimate); a new block that is
   * complete after these rows is completed as in update_blocks (truncation svddelta*svdtol -> svdtol, packing). All
   * other new blocks are rebuilt by appending the archived rows one by one (the incremental TSVD of update_blocks;
   * a block that is only partly covered is left as an in-progress block with the right number of rows, in the
   * deferred form, ready for further rows). The rows are read from the old storage: exactly from the direct
   * triangles, the correction strip, the left edges and the circular window, from the U S V^H of the old blocks
   * elsewhere (error ~ the truncation error of the old block, i.e. O(svdtol)). The direct stores, left edges and tv
   * are filled for the new geometry; values of the old left edges are copied where both geometries keep them.
   *
   * Which restarts are bitwise identical to an uninterrupted run at the new nt (report.lossless): a source in the
   * time-stepping phase (tstpmk()+k() <= nt()-1, e.g. a checkpoint written after a time step, as mpi_example and
   * SC_example do) whose rows are all copied exactly, i.e. when the new partition refines the old one on the computed
   * rows: nt' = 2^m nt with nlvl' = nlvl + m (the first nt rows of the new partition are then the old partition), or
   * any (nt', nlvl') whose blocks and direct triangles coincide with the old ones on rows < tstpmk(). Every other
   * combination (other partitions, completed outputs, checkpoints taken after the final update_blocks calls) is
   * accurate to O(svdtol) relative to the block norms (tests: tests/test_resize.cpp).
   *
   * Where the caller may checkpoint, and how it must resume (loop at step T: update_blocks -> extrapolate ->
   * corrector {Sigma(G) (+ h) evaluation, dyson_timestep} -> final Sigma evaluation; the corrector is a fixed-point
   * (Picard) iteration). G and Sigma keep their own loop state through resize (mode W), so a restart resumes with the
   * call that would have come next; each is bitwise on a refining grid, O(svdtol) otherwise (tests
   * ResizeRestartPoint.*). The program must save its own state too: h(t) (and any other function it computes per
   * step), the corrector / bootstrap iteration counter and its last error, mixing history.
   * | checkpoint taken                                  | after loading            | next call(s)                      |
   * |---------------------------------------------------|--------------------------|-----------------------------------|
   * | step T-1 done, before update_blocks (examples)    | tstp()=T-1, no extrap    | update_blocks, extrapolate, corr. |
   * | after update_blocks                               | tstp()=T, can_extrap     | extrapolate, corrector            |
   * | after extrapolate                                 | tstp()=T, no extrap      | corrector from iteration 0        |
   * | mid-corrector, after Sigma eval of iteration n    | tstp()=T, no extrap      | corrector from n (Sigma first)    |
   * | mid-corrector, after dyson_timestep of iter. n    | tstp()=T, no extrap      | err_n < tol ? final eval :        |
   * |                                                   |                          | corrector from n+1 (Sigma first)  |
   * | G and Sigma at different phases                   | each its own             | each object's own next call       |
   * | mid-bootstrap (tstpmk()=0)                        | tstp()=k                 | bootstrap from iteration n+1      |
   * | after the final flush / completed output (mode R) | tstp()=nt_old-1, no extr | update_blocks, extrapolate, corr. |
   * Two traps: (1) after a checkpoint taken after dyson_timestep, calling dyson_timestep first solves again with the
   * old Sigma: G^R, G^tv of row T come back bitwise and the returned error is ~1e-11 (fake convergence; the row would
   * be archived unconverged). Always evaluate Sigma(G) first. (2) Running the "step done" resume (update_blocks first)
   * on a mid-step checkpoint skips the rest of step T: row T stays unconverged, the window advances to T+1 and row T
   * is archived k steps later. Nothing detects this.
   */
  ///@{
  /** What resize did (optional output of resize and the from_*_resized factories). */
  struct resize_report {
    bool window_kept = false;   ///< true: the window, tstpmk and can_extrap of the source were kept (time-stepping
                                ///< phase); false: re-windowed to the state after time step tlast (see resize)
    int tlast = -1;             ///< last computed row (time step) of the source
    int copied_blocks = 0;      ///< new blocks (with archived rows) that took over an old TSVD state
    int rebuilt_blocks = 0;     ///< new blocks (with archived rows) rebuilt by appending rows
    bool lossless = false;      ///< every archived value and block state was copied exactly and the window kept:
                                ///< the continuation is bitwise identical to an uninterrupted run at the new nt
    bool tolerance_changed = false;   ///< svdtol or svddelta was overridden (then lossless is false)
  };

  /**
   * Rebuild this object in place on a new time grid with `nt` time steps and `nlvl` HODLR levels (doc 12 §6.5).
   * The rest of the program must follow the new nt: the dyson solver must be built for it (every dyson call requires
   * G.nt() <= the dyson object's nt, precondition_error otherwise): dyson(in, label, dlr, nt) from its checkpoint, or
   * a fresh dyson(nt, ...); functions such as h(t) are extended with function::resize, and the drive must cover the
   * new time steps.
   * Two cases, by the state of the object:
   *  - time-stepping phase, tstpmk()+k() <= nt()-1 (any state of the loop: after a time step, after update_blocks,
   *    after extrapolate, ...): tstpmk(), the window rows and can_extrap() are kept unchanged (window_kept), so the
   *    calling program continues with exactly the call it would have made next without the resize. Requires
   *    nt > tstp() (= tstpmk()+k(), the row the window ends at).
   *  - after one or more of the final k+1 update_blocks calls (tstpmk()+k() >= nt(); all rows 0..nt()-1 computed):
   *    the object is put into the state after time step tlast = nt()-1 and before the next update_blocks:
   *    tstpmk() = tlast-k, the window holds rows tlast-k..tlast (rebuilt from the archive), can_extrap() == false.
   *    This is the state in which mpi_example and SC_example write their checkpoints; the next calls are
   *    update_blocks, extrapolate, corrector iterations of time step tlast+1. Requires nt > nt() (old).
   * Throws h_nessi::precondition_error (nothing changed) if the requirement on nt is violated or (nt, nlvl) is not
   * a valid geometry (constructor checks). The G^M convolution tensor and its validity are kept. Peak memory: the old
   * and the new object. `report` (optional) receives what was done.
   *
   * Tolerances: by default (svdtol, svddelta < 0) the object keeps its svdtol and svddelta; this is required for a
   * bitwise continuation. A value > 0 overrides it (opt-in, a warning is printed, report.tolerance_changed, never
   * lossless): new rows and the blocks built from now on use the new value, the old one is recorded in
   * svdtol_previous() / svddelta_previous() (and so in later checkpoints and outputs). Tightening cannot recover
   * accuracy already lost in the stored history (its error floor is the old svdtol, and it enters the new rows through
   * the memory integrals); loosening is legitimate but degrades all later rows, and blocks in progress then mix both
   * thresholds (rows compressed with the old working threshold, completion truncation with the new one).
   */
  void resize(int nt, int nlvl, resize_report *report = nullptr, double svdtol = -1, double svddelta = -1);

  /**
   * Read a checkpoint written by write_checkpoint_hdf5 (group `label`) and resize it to (nt, nlvl): the checkpoint
   * constructor followed by resize(nt, nlvl) (see there for the state of the result and the requirement on nt:
   * nt > the checkpoint's tstp() for a checkpoint written during time stepping, nt > its nt otherwise).
   * The checkpoint is verified as by the checkpoint constructor (precondition_error for a corrupt file or a missing
   * dataset). Bitwise continuation for a refining geometry (see the group description).
   */
  static herm_matrix_hodlr from_checkpoint_resized(h5e::File &in, const std::string &label, int nt, int nlvl,
                                                   resize_report *report = nullptr, double svdtol = -1,
                                                   double svddelta = -1);

  /**
   * Read the object `label` of a completed-run output file written by write_to_hdf5 (all k+1 final update_blocks
   * calls made: tstpmk == nt in the file) as an object of the file's geometry. The output does not contain sig, svdtol
   * and svddelta (files written before the resize work) or the G^M convolution tensor, the correction strip and the
   * left edges: sig is an argument (checked against the file if it stores it, which write_to_hdf5 does since the
   * resize work); svdtol, svddelta < 0 (default) are taken from the file (written since the resize work; an older file
   * needs svdtol as an argument, and its svddelta defaults to default_svddelta with a warning), a value > 0 must
   * agree with the file if it stores one (it describes the file; to change the tolerance use the override arguments
   * of from_output_resized / resize). The strip and the edges are rebuilt from the blocks (the strip and the
   * retarded edge to the block accuracy instead of exactly; the bootstrap continuation entries G^R(t,t'), t < t' <= k,
   * of rows t < k are not in the output and are set to zero: they are not read after the bootstrap), and the
   * convolution tensor is marked invalid: call initGMConvTensor(dlr) before the solvers use the object (they throw
   * h_nessi::state_error otherwise). geometry_label: the one passed to write_to_hdf5 (its geometry group is compared
   * with the file's nt/nlvl when present). All rows are archived (tstpmk() == nt()); every getter works for rows
   * 0..nt-1. Throws precondition_error for an incomplete output (tstpmk < nt), a missing dataset or inconsistent
   * sizes (size1 != size2, shapes not matching nt/nlvl/r/k, sig/svdtol/svddelta differing from the file).
   */
  static herm_matrix_hodlr read_output_hdf5(h5e::File &in, const std::string &label, int sig, double svdtol = -1,
                                            double svddelta = -1, const std::string &geometry_label = "");

  /**
   * read_output_hdf5 followed by resize(nt, nlvl): continue a completed run (old nt) to nt > old nt. The result is in
   * the state after time step old nt - 1 (window rows old nt-1-k .. old nt-1 rebuilt from the archive, can_extrap()
   * false; next calls update_blocks, extrapolate, ...). Never bitwise (the output holds the blocks truncated to
   * svdtol, not the in-progress TSVD states of the uninterrupted run): accurate to O(svdtol). Call
   * initGMConvTensor(dlr) on the result before time stepping (see read_output_hdf5). svdtol, svddelta: those of the
   * file (as for read_output_hdf5; < 0 = from the file); new_svdtol, new_svddelta > 0: opt-in override (see resize).
   */
  static herm_matrix_hodlr from_output_resized(h5e::File &in, const std::string &label, int nt, int nlvl, int sig,
                                               double svdtol = -1, double svddelta = -1,
                                               const std::string &geometry_label = "",
                                               resize_report *report = nullptr, double new_svdtol = -1,
                                               double new_svddelta = -1);
  ///@}

  /** Print a small report on memory usage (compressed and full) to stdout. 
  *   Returns total memory usage in GB.
  */
  double get_memory_usage(bool print_memory_usage=true);


  private:
  // Tests reach the private numerical kernels (mgs, updatetsvd) through this struct (defined in the test sources).
  friend struct herm_matrix_hodlr_test_access;

  // geometry helpers (private, doc 61 Q-12)
  /** Compute and store information about block levels and row/column indices of directly stored regions.
   * @return maxdir - maximum number of directly-stored entries in a row
   */
  int getbkl_indices(void);

  /** Initialize internal geometry arrays for nt_ = nt and nlvl_ = nlvl (k_, size1_, size2_ must be set). */
  void init_shape(int nt,int nlvl);

  /// @private update_blocks and the row replay of resize: archive row tstpmk_ from its slot; blocks b with
  /// (*preset)[b] != 0 hold copied TSVD states and only advance their row count
  void archive_row_(Integration::Integrator &I, const std::vector<char> *preset);
  /// @private completion of block b (materialize, truncate to svdtol, shrink, pack), as at the last row in update_blocks
  void complete_block_(int b);
  /// @private resize: fill this freshly constructed object (new geometry) from `old` (doc 12 §6.5)
  void rebuild_from_(herm_matrix_hodlr &old, bool keep_window, int tlast, resize_report &rep);
  /// @private resize: write / read svdtol_previous, svddelta_previous (only written when set)
  void write_tol_history_(h5e::File &out, const std::string &label) const;
  void read_tol_history_(h5e::File &in, const std::string &label);
  /// @private resize: copy the TSVD state (explicit or deferred factors, S, rank, error estimate) of src into dst
  static void copy_block_state_(const block &src, block &dst);

  /** Modified Gram-Schmidt used by low-rank updates. Returns
   * pre-normalization norm of vector x
   * @param V Matrix to orthogonalize against (columns are basis vectors)
   * @param b Vector to orthogonalize
   * @param x  output normalized vector
   * @param Vb output vector
   */
  double mgs(const Eigen::Ref<const ZMatrix> &V,const ZRowVector &b,const ZRowVector &x_,const ZRowVector &Vb_);

  /**
   * Update an existing block `B` by adding the information contained in
   * `row` (complex row vector). `row_cur` is the current row index in the
   * global time/orbital layout. This routine may trigger an SVD update and
   * rank truncation based on the instance's svdtol_.
   */
  void updatetsvd(block &B,const ZRowVector &row,int row_cur);

  /// @private last row that is computed and allocated: min(tstp(), nt-1)
  int last_row_() const { return std::min(tstpmk_ + k_, nt_ - 1); }
  /// @private tier-1 index checks shared by the inline accessors
  void check_blk_(const char *where, int b) const {
    HNESSI_ASSERT(0 <= b && b < nbox_, where, HNESSI_KV(b), HNESSI_KV(nbox_));
  }
  void check_t_(const char *where, int t) const {
    HNESSI_ASSERT(0 <= t && t < nt_, where, HNESSI_KV(t), HNESSI_KV(nt_));
  }
  void check_tv_(const char *where, int t, int tau) const {
    HNESSI_ASSERT(0 <= t && t < nt_ && 0 <= tau && tau < r_, where, HNESSI_KV(t), HNESSI_KV(tau), HNESSI_KV(nt_),
                  HNESSI_KV(r_));
  }
  // R: row t1 in the window, 0 <= t2 <= max(t1, k) (the entries t1 < t2 <= k of the bootstrap rows hold the
  // continuation G^R(t1,t2) used by the non-TTI bootstrap and archived into ret_left_edge, doc 22); < likewise.
  void check_ret_curr_(const char *where, int t1, int t2) const {
    HNESSI_ASSERT(tstpmk_ <= t1 && t1 <= tstpmk_ + k_ && 0 <= t2 && t2 <= std::max(t1, k_), where, HNESSI_KV(t1),
                  HNESSI_KV(t2), HNESSI_KV(tstpmk_), HNESSI_KV(k_));
  }
  void check_les_curr_(const char *where, int t1, int t2) const {
    HNESSI_ASSERT(tstpmk_ <= t2 && t2 <= tstpmk_ + k_ && 0 <= t1 && t1 <= std::max(t2, k_), where, HNESSI_KV(t1),
                  HNESSI_KV(t2), HNESSI_KV(tstpmk_), HNESSI_KV(k_));
  }
  /// @private tier-2 checks of the DLR evaluators (getit)
  void check_tau_(const char *where, double tau, const dlr_info &dlr) const;
  void check_row_(const char *where, int tstp) const;
  /// @private HM-T1..T5 (tier 2): G has the geometry of *this
  void check_same_geometry_(const char *where, herm_matrix_hodlr &G) const;

  DMatrix timing;
// ######################### GEOMETRY ################################
    /// @private
    /** \brief <b> index of directly stored triangle at row tstp </b> */
    std::vector<int> t_to_dirlvl_; 
    /// @private
    /** \brief <b> First rows in blocks. [Jason blki1] </b> */
    std::vector<int> blkr1_; 
    /// @private
    /** \brief <b> Last rows in blocks [Jason blki2] </b> */
    std::vector<int> blkr2_; 
    /// @private
    /** \brief <b> First columns in blocks [Jason blkj1] </b> */
    std::vector<int> blkc1_; 
    /// @private
    /** \brief <b> Last columns in blocks [Jason blkj2] </b> */
    std::vector<int> blkc2_; 
    /// @private
    /** \brief <b> Levels of blocks </b> */
    std::vector<int> blklevel_; 
    /// @private
    /** \brief <b> Height of directly stored values at the of the block </b> */
    std::vector<int> blkdirheight_; 
    /// @private
    /** \brief <b> Levels of blocks </b> */
    std::vector<int> blkndirstart_;
    // /// @private
    // /** \brief <b> Column index of first directly-stored entry in each row. Jason's j1dir  </b> */
    std::vector<int> c1_dir_;
    // /// @private
    // /** \brief <b> Row index of last directly-stored entry in each column   </b> */
    std::vector<int> r2_dir_;


    // /// @private
    // /** \brief <b>  Number of directly stored indices in row  </b> */
    std::vector<int> ntri_;
    // /// @private
    // /** \brief <b>  rows in each block  </b> */
    std::vector<int> blklen_;
    // /// @private
    // /** \brief <b>  rows in each block  </b> */
    std::vector<int> les_dir_square_first_index_;
    int len_les_dir_square_;
    std::vector<int> ret_corr_index_t_;
// ######################### GEOMETRY ################################

// #########################   DATA   ################################
    /// @private
    /** \brief <b> Retarded blocks  </b> */
    ret_blocks ret_;
    /// @private
    /** \brief <b> Lesser blocks   </b> */
    les_blocks les_;
    /// @private
    /** \brief <b> tv blocks   </b> */
    tv_blocks tv_;
    /// @private
    /** \brief <b> mat blocks   </b> */
    std::vector<double> mat_;

    /// @private
    /** \brief <b> Convolution tensor for mixed component </b> */
    DMatrix GMConvTensMatrix_;

    /** \brief <b> ret directly stored slice of the last k timesteps   </b> */
    std::vector<cplx> curr_timestep_ret_;
    /** \brief <b> les directly stored slice of the last k timesteps   </b> */
    std::vector<cplx> curr_timestep_les_;

    std::vector<cplx> ret_corr_below_tri_;
    /// @private
    /** \brief <b> lesser component in squares along diagonal </b> */
    std::vector<cplx> les_dir_square_;
    /// @private
    /** \brief <b> Stores les gf along left edge <\b> */
    std::vector<cplx> les_left_edge_;
    std::vector<cplx> ret_left_edge_;
    /// @private WP-H steps 2-3: scratch of updatetsvd (grown on demand to the largest block, released after the last
    /// row): flush products Uf*Qu_top (upd_u_), V0*Qv (upd_v2_), the RowMajor->ColMajor copy of V (upd_v1_), the new
    /// rotations (upd_q1_, upd_q2_), and the vectors of the projection (residual q, p = V^H y, two temporaries)
    ZColVector upd_u_, upd_v1_, upd_v2_, upd_q1_, upd_q2_;
    ZColVector upd_qc_, upd_pc_, upd_w_, upd_c_;
    /// @private WP-H step 3: minimum number of appended rows (resp. extra V0 columns) before the deferred rotations of a
    /// block are multiplied out; the actual threshold is tsvd_flush_(rank) = max(tsvd_flush_min_, rank)
    static constexpr int tsvd_flush_min_ = 8;
    static int tsvd_flush_(int r);
    /// @private WP-H step 3: bring a block into the deferred form (doc 12 §4.3)
    void enter_deferred_(block &B);
    /// @private WP-H step 3: checkpoint I/O of the deferred form of a block that is being built
    static std::size_t write_deferred_(h5e::File &out, const std::string &prelabel, const block &B);
    static void read_deferred_(h5e::File &in, const std::string &prelabel, block &B, const char *where);
// #########################   DATA   ################################


//  ################### SCALARS #####################################
    /** \brief <b> integration order </b> */
    int k_;
    /** \brief <b> counts the number of blocks that have been initialized </b> */
    int built_blocks_;
    /** \brief <b> current timestepk</b> */
    // int tstp_;
    /** \brief <b> current timestep minus k</b> */
    int tstpmk_;
    /// @private
    /** \brief <b> Maximum number of directly-stored entries in a row.</b> */
    int maxdir_;
    /// @private
    /** \brief <b> Number of levels in partitioning.</b> */
    int nlvl_; 
    /// @private
    /** \brief <b> Number of boxes.</b> */
    int nbox_; 
    // /// @private
    /** \brief <b> SVD tolerance.</b> */
    double svdtol_; 
    /// @private WP-H: safety factor of the incremental TSVD, 0 < svddelta_ <= 1 (working threshold svddelta_*svdtol_)
    double svddelta_ = default_svddelta;
    /// @private resize with a tolerance override: previous svdtol / svddelta (0 = never overridden)
    double svdtol_previous_ = 0, svddelta_previous_ = 0;
    /// @private
    /** \brief <b> Maximum number of time steps.</b> */
    int nt_; 
    /// @private
    /** \brief <b> Number of initially proposed time points on the Matsubara axis.</b> */
    int ntau_;
    /// @private
    /** \brief <b> Number of the DLR time grids on the Matsubara axis.</b> */
    int r_;
    // /// @private
    // /** \brief <b> Number of directly stored enties.</b> */
    int ndir_;
    /// @private
    /** \brief <b> Compressed memory usage ret</b> */
    double cr_;
    /// @private
    /** \brief <b> full memory usage ret</b> */
    double fr_;
    /// @private
    /** \brief <b> Compressed memory usage les</b> */
    double cl_;
    /// @private
    /** \brief <b> full memory usage les</b> */
    double fl_;
    /// @private
    /** \brief <b> Column dimension in the orbital space.</b> */
    int size1_; 
    /// @private
    /** \brief <b> Row dimension in the orbital space.</b> */
    int size2_; 
    /// @private
    /** \brief <b> Bose = +1, Fermi =-1. </b> */
    int sig_; // Bose = +1, Fermi =-1
    /// @private
    /** \brief <b> whether or not the object can be extrapolated.  Extrapolation overwrites the last direct slices, so it can only be called immediately after block update </b> */
    bool can_extrap_;
    /// @private ST-2: GMConvTensMatrix_ was built by initGMConvTensor (false for a pre-v2 bosonic checkpoint)
    bool gmconv_valid_ = false;
    /// @private ST-2: mat_hash() of the G^M the tensor was built from
    std::uint64_t gmconv_hash_ = 0;
    /// @private dlr pairing check (tier 2)
    void check_dlr_(const char *where, const dlr_info &dlr) const;
    /// @private HM-C1..C7 constructor validation
    /// @private checkpoint reader: every dataset the checkpoint constructor reads exists (else precondition_error naming
    /// the file, label and dataset); returns the stored r
    static int require_checkpoint_(h5e::File &in, const std::string &label, const char *where);
    static void check_geometry_(const char *where, int nt, int r, int nlvl, double svdtol, int size1, int size2, int sig,
                                int k, double svddelta = default_svddelta);
};

/**
 * @name Distances between two herm_matrix_hodlr objects (absolute Frobenius norm of the difference)
 * Preconditions (tier 2, h_nessi::precondition_error): equal size1 and size2; curr_ret/curr_les: 0 <= tstp in the
 * current windows of both objects and tstp < nt of both; mat, tv: equal r; tv: 0 <= tstp < min(g1.nt(), g2.nt());
 * curr: tstp >= -1 (-1 is the Matsubara distance).
 */
///@{
double distance_norm2_curr(int tstp, herm_matrix_hodlr &g1, herm_matrix_hodlr &g2);
double distance_norm2_mat(herm_matrix_hodlr &g1, herm_matrix_hodlr &g2);
double distance_norm2_curr_ret(int tstp, herm_matrix_hodlr &g1, herm_matrix_hodlr &g2);
double distance_norm2_curr_les(int tstp, herm_matrix_hodlr &g1, herm_matrix_hodlr &g2);
double distance_norm2_tv(int tstp, herm_matrix_hodlr &g1, herm_matrix_hodlr &g2);
///@}

#ifdef INCLUDE_NESSI
/**
 * @name Distance to a NESSi `cntr::herm_matrix<double>` (compiled only with -DINCLUDE_NESSI=ON)
 *
 * Compare a herm_matrix_hodlr `g1` with a NESSi (uncompressed, equidistant-tau) `cntr::herm_matrix<double>` `g2` of
 * the same contour function. Conventions and the storage mapping are in agent_docs/05_nessi_herm_matrix.md:
 * both store G^R(t,t') for t >= t' and G^<(t,t') for t <= t' with the same orbital order (row-major (i,j)), the
 * same sign conventions (G^R = G^> - G^<, rho = -G^M(beta) = i xi G^<(t,t), G^tv(t,0) = G^<(t,0)), and the same
 * time index t_n = n h. NESSi's `nt()` is the LAST time index (nt+1 points) while H-NESSi's `nt()` is the number of
 * points. NESSi stores G^M and G^tv at tau_m = m beta/ntau, m = 0..ntau (ntau = g2.ntau()); H-NESSi stores them at
 * the DLR nodes, so for mat/tv the DLR expansion of g1 is evaluated at NESSi's grid (get_mat_tau_array /
 * get_tv_tau_array), and these two distances contain the DLR interpolation error (~ eps_dlr * |G|).
 *
 * All five return an absolute, unnormalised Frobenius (l2) norm of the difference, summed over all stored entries
 * listed below (no division by the number of points; mat and tv therefore grow like sqrt(ntau+1)). With
 * ||A||^2 = sum_ij |A_ij|^2 for an N_o x N_o block:
 *  - distance_norm2_curr_ret(tstp,g1,g2)  = sqrt( sum_{t'=0..tstp} ||g1^R(tstp,t') - g2^R(tstp,t')||^2 )
 *  - distance_norm2_curr_les(tstp,g1,g2)  = sqrt( sum_{t=0..tstp}  ||g1^<(t,tstp) - g2^<(t,tstp)||^2 )
 *  - distance_norm2_tv(tstp,g1,g2,dlr)    = sqrt( sum_{m=0..ntau}  ||g1^tv(tstp,tau_m) - g2^tv(tstp,tau_m)||^2 )
 *  - distance_norm2_mat(g1,g2,dlr)        = sqrt( sum_{m=0..ntau}  ||g1^M(tau_m) - g2^M(tau_m)||^2 )
 *    (g1^M is real, H-NESSi limitation D1: an imaginary part of g2^M counts fully in the distance)
 *  - distance_norm2_curr(tstp,g1,g2,dlr)  = distance_norm2_mat(g1,g2,dlr) for tstp == -1, otherwise
 *                                           sqrt( curr_ret^2 + curr_les^2 + tv^2 ) at tstp.
 *
 * Preconditions (checked, h_nessi::precondition_error): equal size1/size2 (square), equal sig, g2.nt() >= tstp; for the
 * real-time rows g1 must hold row tstp in its current window (g1.tstpmk() <= tstp <= g1.tstp()); for mat/tv
 * g2.ntau() >= 1 and dlr.r() == g1.r(), dlr.xi() == g1.sig(), dlr.size1() == g1.size1(); tv needs a computed row,
 * 0 <= tstp <= min(g1.tstp(), g1.nt()-1). The checks throw h_nessi::precondition_error (a std::invalid_argument).
 * The beta of NESSi's tau grid is taken from dlr.beta() (NESSi does not store beta).
 * Not thread-safe for a shared dlr_info (eval_point uses dlr scratch, doc 03).
 */
///@{
double distance_norm2_curr(int tstp, herm_matrix_hodlr &g1, cntr::herm_matrix<double> &g2, dlr_info &dlr);
double distance_norm2_mat(herm_matrix_hodlr &g1, cntr::herm_matrix<double> &g2, dlr_info &dlr);
double distance_norm2_curr_ret(int tstp, herm_matrix_hodlr &g1, cntr::herm_matrix<double> &g2);
double distance_norm2_curr_les(int tstp, herm_matrix_hodlr &g1, cntr::herm_matrix<double> &g2);
double distance_norm2_tv(int tstp, herm_matrix_hodlr &g1, cntr::herm_matrix<double> &g2, dlr_info &dlr);
///@}
#endif


}  // namespace
