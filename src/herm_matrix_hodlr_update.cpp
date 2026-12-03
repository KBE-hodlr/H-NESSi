#include <vector>
#include <iostream>
#include <string>

#include "h_nessi/herm_matrix_hodlr.hpp"
#include "h_nessi/checks.hpp"
#include <cstring>
#include <algorithm>

namespace h_nessi {


void herm_matrix_hodlr::update_blocks(Integration::Integrator &I) {
  archive_row_(I, nullptr);
}

// Completion of block b (all rows added): the deferred rotations are multiplied out (WP-H step 3), the factors are
// truncated from the working threshold svddelta*svdtol to svdtol (step 1; not for svddelta = 1, where the working
// threshold is the final one and previously kept singular values are never re-tested, as in the original algorithm),
// the spare capacity is released (step 2) and the orbital elements are packed for the solvers (step 4).
void herm_matrix_hodlr::complete_block_(int bindex) {
  for(int i = 0; i < size1_; i++) {
    for(int j = 0; j < size2_; j++) {
      for(block *B : {&ret_.data().blocks()[bindex][i][j], &les_.data().blocks()[bindex][i][j]}) {
        B->materialize();   // WP-H step 3: multiply the deferred rotations out
        if(svddelta_ < 1) B->truncate(svdtol_);
        B->shrink_to_fit();
      }
    }
  }
  // WP-H step 4: pack the orbital elements of the complete block for the solvers (ret: U grouped by the first
  // orbital index, V by the second, as dyson applies Sigma^R; les: the other way round, for G^< and Sigma^<)
  ret_.data().pack(bindex, true);
  les_.data().pack(bindex, false);
}

// update_blocks and the row replay of resize (preset != nullptr): archive row tstpmk_ from its circular slot. A block b
// with (*preset)[b] != 0 already holds its archived rows (copied by resize): only its row count advances.
void herm_matrix_hodlr::archive_row_(Integration::Integrator &I, const std::vector<char> *preset) {
  // HM-U1 (tier 2, state): an extra (k+2)-th final call would index ntri_[nt], timing(nt,.) (ISSUES H1f)
  HNESSI_REQUIRE_STATE(nt_ >= 1 && 0 <= tstpmk_ && tstpmk_ < nt_, "herm_matrix_hodlr::update_blocks",
                       HNESSI_KV(tstpmk_), HNESSI_KV(nt_),
                       detail::note{"every row is already archived: update_blocks is called once per time step and k+1 "
                                    "times after the last step"});
  // HM-U2 (tier 2): the left-edge pre-weighting uses I.omega(tbar), tbar <= k (doc 12 §4.1)
  HNESSI_REQUIRE(I.k() == k_, "herm_matrix_hodlr::update_blocks", HNESSI_KV(I.k()), HNESSI_KV(k_));
  std::chrono::time_point<std::chrono::steady_clock> start, end;
  std::chrono::duration<double, std::micro> dur;

  start = std::chrono::steady_clock::now();
  // First look at the timestep that you are putting into the svds and see what blocks need to be updated
  std::vector<int> blocks_list(0);
  for( int b = 0; b < nbox_; b++) {
    if(blkr1_[b] <= tstpmk_ && blkr2_[b] >= tstpmk_) {
      blocks_list.push_back(b);
    }
  }

  // Put directly stored data into triangles (row and column)
  int ndir = ntri_[tstpmk_];
  // HM-U6 (tier 1): row tstpmk of the yellow triangle and its square row index ndir-1
  HNESSI_ASSERT(ndir >= 1 && c1_dir_[tstpmk_] == tstpmk_-ndir+1, "herm_matrix_hodlr::update_blocks", HNESSI_KV(ndir),
                HNESSI_KV(tstpmk_), HNESSI_KV(c1_dir_[tstpmk_]));
  cplx *dataptr = curr_timestep_ret_ptr(tstpmk_, tstpmk_);
  for(int i = 0; i < ndir; i++) {
    ZMatrixMap(retptr_col(tstpmk_, tstpmk_-i), size1_, size2_) = ZMatrixMap(dataptr - i*size1_*size2_, size1_, size2_);
  }
  end = std::chrono::steady_clock::now();
  dur = end-start;
  timing(tstpmk_, 0) = dur.count();

  // Put data into ret_corr container
  start = std::chrono::steady_clock::now();
  for(int t2 = std::max(tstpmk_-k_,0); t2 < c1_dir_[tstpmk_]; t2++) {
    ZMatrixMap(retptr_corr(tstpmk_, t2), size1_, size2_) = ZMatrixMap(curr_timestep_ret_ptr(tstpmk_, t2), size1_, size2_);
  }
  end = std::chrono::steady_clock::now();
  dur = end-start;
  timing(tstpmk_, 1) = dur.count();

  // Put data into ret_left_edge conainer
  start = std::chrono::steady_clock::now();
  for(int t2 = 0; t2 <= k_; t2++) {
    ZMatrixMap(ret_left_edge_.data() + (tstpmk_*(k_+1) + t2)*size1_*size2_, size1_, size2_) = ZMatrixMap(curr_timestep_ret_ptr(tstpmk_, t2), size1_, size2_);
  }
  end = std::chrono::steady_clock::now();
  dur = end-start;
  timing(tstpmk_, 2) = dur.count();

  // Loop over blocks and update svds.  Column 5 times the whole loop (BUGS B27: `start` is reused for the per-block
  // columns 6-8 inside the loop, so column 5 used to measure only the last segment); columns 6-8 accumulate.
  const auto loop_start = std::chrono::steady_clock::now();
  for(int b = 0; b < blocks_list.size(); b++) {
    start = std::chrono::steady_clock::now();
    int bindex = blocks_list[b];
    ZMatrix y(1,blkc2_[bindex]-blkc1_[bindex]+1);
    // HM-U5 (tier 1): the block has archived exactly the rows blkr1..tstpmk-1
    HNESSI_ASSERT(blklen_[bindex] == tstpmk_ - blkr1_[bindex], "herm_matrix_hodlr::update_blocks", HNESSI_KV(bindex),
                  HNESSI_KV(blklen_[bindex]), HNESSI_KV(tstpmk_), HNESSI_KV(blkr1_[bindex]));
    end = std::chrono::steady_clock::now();
    dur = end-start;
    timing(tstpmk_, 6) += dur.count();
    if(preset && (*preset)[bindex]) {   // resize: the block state was copied, only the row count advances
      if(blklen_[bindex] == 0) built_blocks_ += 1;
      blklen_[bindex] += 1;
      continue;
    }
    if(blklen_[bindex] == 0) { // no data yet, init the block
      start = std::chrono::steady_clock::now();
      built_blocks_ += 1;
      for(int i = 0; i < size1_; i++) {
        for(int j = 0; j < size2_; j++) {
          y = Eigen::Map<Eigen::MatrixXcd, 0, Eigen::InnerStride<> >(curr_timestep_ret_ptr(tstpmk_,0) + blkc1(bindex)*size1_*size2_ + i*size2_ + j, 1, blkc2(bindex)-blkc1(bindex)+1, Eigen::InnerStride<>(size1_*size2_));
          // simply fill U, S, V from trivial SVD of y
          if(y.norm() > 1e-15) {
            ret_.data().blocks()[bindex][i][j].set_U(ZMatrix::Ones(1,1));
            ret_.data().blocks()[bindex][i][j].S() = y.norm() * DMatrix::Ones(1,1);
            ret_.data().blocks()[bindex][i][j].set_V(y.adjoint()/y.norm());
            ret_.data().blocks()[bindex][i][j].set_rank(1);
          }
          else {
            ret_.data().blocks()[bindex][i][j].set_U(ZMatrix::Ones(1,1));
            ret_.data().blocks()[bindex][i][j].S() = 0. * DMatrix::Ones(1,1);
            ret_.data().blocks()[bindex][i][j].set_V(ZMatrix::Zero(blkc2(bindex)-blkc1(bindex)+1,1));
            ret_.data().blocks()[bindex][i][j].set_rank(1);
          }
        }
      }
      end = std::chrono::steady_clock::now();
      dur = end-start;
      timing(tstpmk_, 7) += dur.count();
    }
    else { // update the tsvd
      start = std::chrono::steady_clock::now();
      for(int i = 0; i < size1_; i++) {
        for(int j = 0; j < size2_; j++) {
          y = Eigen::Map<Eigen::MatrixXcd, 0, Eigen::InnerStride<> >(curr_timestep_ret_ptr(tstpmk_,0) + blkc1(bindex)*size1_*size2_ + i*size2_ + j, 1, blkc2(bindex)-blkc1(bindex)+1, Eigen::InnerStride<>(size1_*size2_));
          updatetsvd(ret_.data().blocks()[bindex][i][j],y,blklen_[bindex]);
        }
      }
      end = std::chrono::steady_clock::now();
      dur = end-start;
      timing(tstpmk_, 8) += dur.count();
    }
    if(blklen_[bindex] == 0) { // no data yet, init the block
      start = std::chrono::steady_clock::now();
      for(int i = 0; i < size1_; i++) {
        for(int j = 0; j < size2_; j++) {
          y = Eigen::Map<Eigen::MatrixXcd, 0, Eigen::InnerStride<> >(curr_timestep_les_ptr(0,tstpmk_) + blkc1(bindex)*size1_*size2_ + i*size2_ + j, 1, blkc2(bindex)-blkc1(bindex)+1, Eigen::InnerStride<>(size1_*size2_));
          // simply fill U, S, V from trivial SVD of y
          if(y.norm() > 1e-15) {
            les_.data().blocks()[bindex][i][j].set_U(ZMatrix::Ones(1,1));
            les_.data().blocks()[bindex][i][j].S() = y.norm() * DMatrix::Ones(1,1);
            les_.data().blocks()[bindex][i][j].set_V(y.adjoint()/y.norm());
            les_.data().blocks()[bindex][i][j].set_rank(1);
          }
          else {
            les_.data().blocks()[bindex][i][j].set_U(ZMatrix::Ones(1,1));
            les_.data().blocks()[bindex][i][j].S() = 0. * DMatrix::Ones(1,1);
            les_.data().blocks()[bindex][i][j].set_V(ZMatrix::Zero(blkc2(bindex)-blkc1(bindex)+1,1));
            les_.data().blocks()[bindex][i][j].set_rank(1);
          }
        }
      }
      end = std::chrono::steady_clock::now();
      dur = end-start;
      timing(tstpmk_, 7) += dur.count();
    }
    else { // update the tsvd
      start = std::chrono::steady_clock::now();
      for(int i = 0; i < size1_; i++) {
        for(int j = 0; j < size2_; j++) {
          y = Eigen::Map<Eigen::MatrixXcd, 0, Eigen::InnerStride<> >(curr_timestep_les_ptr(0,tstpmk_) + blkc1(bindex)*size1_*size2_ + i*size2_ + j, 1, blkc2(bindex)-blkc1(bindex)+1, Eigen::InnerStride<>(size1_*size2_));
          updatetsvd(les_.data().blocks()[bindex][i][j],y,blklen_[bindex]);
        }
      }
      end = std::chrono::steady_clock::now();
      dur = end-start;
      timing(tstpmk_, 8) += dur.count();
    }
    // block now has one more row
    blklen_[bindex] = blklen_[bindex]+1;
    // WP-H: completion of a block (all rows added), timed in column 8 (block update): complete_block_
    if(blklen_[bindex] == blkr2_[bindex]-blkr1_[bindex]+1) {
      start = std::chrono::steady_clock::now();
      complete_block_(bindex);
      end = std::chrono::steady_clock::now();
      dur = end-start;
      timing(tstpmk_, 8) += dur.count();
    }
  }
  end = std::chrono::steady_clock::now();
  dur = end-loop_start;
  timing(tstpmk_, 5) = dur.count();
  // HM-U4 (tier 1): segment index of row tstpmk used for les_dir_square_ below
  HNESSI_ASSERT(built_blocks_ == t_to_dirlvl_[tstpmk_], "herm_matrix_hodlr::update_blocks", HNESSI_KV(built_blocks_),
                HNESSI_KV(t_to_dirlvl_[tstpmk_]), HNESSI_KV(tstpmk_));

  int nao_ = size1_;
  int es_ = nao_*nao_;
  int row = ndir-1;
  start = std::chrono::steady_clock::now();
  for(int d = 0; d < ndir; d++) {
    for(int i = 0; i < nao_; i++) {
      for(int j = 0; j < nao_; j++) {
        dataptr = curr_timestep_les_ptr(tstpmk_-ndir+1+d, tstpmk_);
        les_dir_square_[i*nao_*len_les_dir_square_ + j*len_les_dir_square_ + les_dir_square_first_index_[built_blocks_] + d*blkdirheight_[built_blocks_] + row] = -std::conj(dataptr[j*nao_+i]);
        les_dir_square_[i*nao_*len_les_dir_square_ + j*len_les_dir_square_ + les_dir_square_first_index_[built_blocks_] + row*blkdirheight_[built_blocks_] + d] = dataptr[i*nao_+j];
      }
    }
  }
  end = std::chrono::steady_clock::now();
  dur = end-start;
  timing(tstpmk_, 3) = dur.count();

  start = std::chrono::steady_clock::now();
  int min = std::min(std::min(tstpmk_, k_), c1_dir_[tstpmk_]-1);
  for(int tbar = 0; tbar <= min; tbar++) {
    for(int i = 0; i < nao_; i++) {
      for(int k = 0; k < nao_; k++) {
        les_left_edge_[i * (k_+1) * nt_ * nao_ + tstpmk_ * nao_ * (k_+1) + k * (k_+1) + tbar] = std::conj(curr_timestep_les_ptr(tbar, tstpmk_)[k*nao_+i]) * (1-I.omega(tbar));
      }
    }
  }
  for(int tbar = min + 1; tbar <= k_; tbar++) {
    for(int i = 0; i < nao_; i++) {
      for(int k = 0; k < nao_; k++) {
        les_left_edge_[i * (k_+1) * nt_ * nao_ + tstpmk_ * nao_ * (k_+1) + k * (k_+1) + tbar] = 0.;
      }
    }
  }
  end = std::chrono::steady_clock::now();
  dur = end-start;
  timing(tstpmk_, 4) = dur.count();
  can_extrap_ = true;
  tstpmk_++;
  // WP-H step 2: every block is complete after the last row: release the updatetsvd scratch
  if(tstpmk_ == nt_) {
    for(ZColVector *v : {&upd_u_, &upd_v1_, &upd_v2_, &upd_q1_, &upd_q2_, &upd_qc_, &upd_pc_, &upd_w_, &upd_c_}) v->resize(0);
  }
}

/*
// Modified Gram-Schmidt orthogonalization of b agains subspace V
// Golub Sec. 5.2.8
double herm_matrix_hodlr::mgs(const ZMatrix &V,const ZRowVector &b,const ZRowVector &x_,const ZRowVector &Vb_){
  int rank=V.cols();
  ZRowVector& Vb=const_cast< ZRowVector& >(Vb_); //https://eigen.tuxfamily.org/dox/TopicFunctionTakingEigenTypes.html another option is v
  ZRowVector& x=const_cast< ZRowVector& >(x_);
  x=b;
  for(int i=0;i<rank;i++){
    Vb(i)=V.col(i).dot(x);
    x-=Vb(i)*V.col(i);
  }
  double nrm=x.norm();
  x=x/nrm;
  std::cout << nrm << std::endl<<std::endl;
  std::cout << x.transpose() << std::endl<<std::endl;
  return nrm;
}
*/

double herm_matrix_hodlr::mgs(const Eigen::Ref<const ZMatrix> &V, const ZRowVector &b, const ZRowVector &x_, const ZRowVector &Vb_) {
    int rank = V.cols();
    // HM-U11 (tier 1): x_ and Vb_ are written through const_cast and must be real (sized) objects
    HNESSI_ASSERT(V.rows() == b.size() && Vb_.size() >= rank, "herm_matrix_hodlr::mgs", HNESSI_KV(V.rows()),
                  HNESSI_KV(b.size()), HNESSI_KV(Vb_.size()), HNESSI_KV(rank));
    ZRowVector& Vb = const_cast<ZRowVector&>(Vb_);
    ZRowVector& x = const_cast<ZRowVector&>(x_);

    // 1. Initialize
    x = b;
    double initial_norm = x.norm();
    
    // 2. First Pass: Standard Modified Gram-Schmidt
    for (int i = 0; i < rank; i++) {
        // Compute projection onto i-th basis vector
        std::complex<double> dot_val = V.col(i).dot(x); 
        Vb(i) = dot_val;
        x -= Vb(i) * V.col(i);
    }
    double nrm = x.norm();

    // 3. Re-orthogonalization (Kahan's "Twice is Enough")
    // If the norm dropped significantly (e.g. by factor of 0.5), we lost precision.
    // We must re-project the residual 'x' against V to clean up remaining noise.
    if (nrm < 0.5 * initial_norm) {
        for (int i = 0; i < rank; i++) {
            std::complex<double> correction = V.col(i).dot(x);
            // IMPT: Accumulate the correction into Vb! 
            // The total projection is (First Pass + Second Pass)
            Vb(i) += correction; 
            x -= correction * V.col(i);
        }
        nrm = x.norm();
    }

    // 4. Normalize (with safety check for linear dependence)
    // If nrm is near machine epsilon, b is in the span of V. 
    // We cannot produce a normalized q.
    if (nrm > 1e-15) { 
        x = x / nrm;
    } else {
        // b is linearly dependent on V. beta is effectively 0.
        // We set nrm to 0 and x (q) to 0. 
        // Note: In Eq (15), if beta=0, the 'q' term is multiplied by 0, 
        // so mathematically this is safe for the update structure.
        nrm = 0.0;
        x.setZero(); 
    }

    // Debugging output (optional)
    // std::cout << "Beta: " << nrm << std::endl;
    
    return nrm;
}


namespace {
// grow buf to at least `need` elements (capacity `cap` >= need when it must grow); contents NOT preserved
inline cplx *grow_(ZColVector &buf, Eigen::Index need, Eigen::Index cap) {
  if(buf.size() < need) buf.resize(std::max(need, cap));
  return buf.data();
}
// grow buf to at least `need` elements, preserving the first `keep` elements
inline cplx *grow_keep_(ZColVector &buf, Eigen::Index need, Eigen::Index cap, Eigen::Index keep) {
  if(buf.size() < need) {
    ZColVector nb(std::max(need, cap));
    if(keep > 0) nb.head(keep) = buf.head(keep);
    buf.swap(nb);
  }
  return buf.data();
}
}  // namespace

// WP-H step 3: flush threshold of the deferred rotations of a block of rank r: the U side is multiplied out after
// tsvd_flush_(r) appended rows, the V side when it holds tsvd_flush_(r) more columns than the rank.
int herm_matrix_hodlr::tsvd_flush_(int r) { return std::max(tsvd_flush_min_, r); }

// WP-H step 3: bring a block into the deferred form (Uf = U, Qu = 1; V0 = V stored column-major, Qv = 1).
void herm_matrix_hodlr::enter_deferred_(block &B) {
  const int r = B.epsrank_, n = B.vrows_;
  HNESSI_ASSERT(!B.deferred_ && B.ucols_ == r && B.vcols_ == r, "herm_matrix_hodlr::enter_deferred_", HNESSI_KV(r),
                HNESSI_KV(B.ucols_), HNESSI_KV(B.vcols_));
  if(r > 1) {   // RowMajor n x r -> ColMajor (identical layouts for r = 1)
    upd_v1_.resize((Eigen::Index)n * r);
    std::memcpy(upd_v1_.data(), B.V_.data(), sizeof(cplx) * n * r);
    Eigen::Map<Eigen::Matrix<cplx, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>>(B.V_.data(), n, r) =
        ZMatrixMap(upd_v1_.data(), n, r);
  }
  B.Qu_ = ZMatrix::Identity(r, r).reshaped<Eigen::RowMajor>();
  B.qur_ = B.quc_ = r;
  B.Qv_ = ZMatrix::Identity(r, r).reshaped<Eigen::RowMajor>();
  B.qvr_ = B.qvc_ = r;
  B.deferred_ = true;
}

void herm_matrix_hodlr::updatetsvd(block &B,const ZRowVector &row,int row_cur){
  std::chrono::time_point<std::chrono::steady_clock> start, end;
  std::chrono::duration<double, std::micro> dur;
  using ZMatrixCM = Eigen::Matrix<cplx, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;

  start = std::chrono::steady_clock::now();
  const int cols=B.cols();
  const int rank=B.epsrank();
  // HM-U8 (tier 1): the block holds row_cur rows of rank `rank`
  HNESSI_ASSERT(row.size() == cols && B.urows() == row_cur && B.S().size() == rank && rank <= std::min(row_cur, cols) &&
                (B.deferred() ? (B.quc_ == rank && B.qvc_ == rank && B.qvr_ == B.vcols_ && B.vrows_ == cols)
                              : (B.ucols_ == rank && B.vcols_ == rank && B.vrows_ == cols)),
                "herm_matrix_hodlr::updatetsvd", HNESSI_KV(row.size()), HNESSI_KV(cols), HNESSI_KV(B.urows()),
                HNESSI_KV(row_cur), HNESSI_KV(B.S().size()), HNESSI_KV(rank), HNESSI_KV(B.deferred()));
  if(!B.deferred()) enter_deferred_(B);
  const int rf = B.ucols_, mf = B.urows_, p = B.qur_ - rf, w = B.vcols_;
  Eigen::Map<ZMatrixCM> V0(B.V_.data(), cols, w);
  ZMatrixMap Qv(B.Qv_.data(), w, rank);
  end = std::chrono::steady_clock::now();
  dur = end-start;
  timing(tstpmk_, 9) += dur.count();

  // projection of the new row on V = V0 Qv (classical Gram-Schmidt in two stages, with the same conditional second
  // pass as mgs: "twice is enough"): Vrow = V^H y^H, q = (y^H - V Vrow)/beta, beta = |y^H - V Vrow|
  start = std::chrono::steady_clock::now();
  ZColVector &q = upd_qc_;
  q = row.adjoint();
  const double n0 = q.norm();
  ZColVector &Vrow = upd_pc_;
  {
    ZColVector &tw = upd_w_;
    tw.noalias() = V0.adjoint() * q;
    Vrow.noalias() = Qv.adjoint() * tw;
    tw.noalias() = Qv * Vrow;
    q.noalias() -= V0 * tw;
  }
  double nrm = q.norm();
  if(nrm < 0.5 * n0) {
    ZColVector &tw = upd_w_;
    ZColVector &c = upd_c_;
    tw.noalias() = V0.adjoint() * q;
    c.noalias() = Qv.adjoint() * tw;
    Vrow += c;
    tw.noalias() = Qv * c;
    q.noalias() -= V0 * tw;
    nrm = q.norm();
  }
  if(nrm > 1e-15) {
    q /= nrm;
  } else {
    nrm = 0.0;
    q.setZero();
  }
  end = std::chrono::steady_clock::now();
  dur = end-start;
  timing(tstpmk_, 10) += dur.count();

  // Middle matrix K = [diag(S) 0; conj(Vrow)^T nrm] of Eq. 15 of "Low rank compression in the numerical solution of the
  // nonequilibrium Dyson equation" (doc 12). K is unitarily equivalent to a real arrow matrix: arrow_svd takes its
  // three parts and decomposes the real matrix by JacobiSVD (B38: never BDCSVD, which in Eigen 3.4.0 can return a
  // wrong factorisation). Column 11 builds the last row of K.
  start = std::chrono::steady_clock::now();
  const ZRowVector Klast = Vrow.adjoint();
  end = std::chrono::steady_clock::now();
  dur = end-start;
  timing(tstpmk_, 11) += dur.count();

  start = std::chrono::steady_clock::now();
  ZMatrix unew,vnew;
  DColVector su(rank+1); // Updated singular values
  arrow_svd(B.S(),Klast,nrm,unew,vnew,su);
  end = std::chrono::steady_clock::now();
  dur = end-start;
  timing(tstpmk_, 12) += dur.count();

  // WP-H: the working threshold is svddelta_*svdtol_ (== svdtol_ for svddelta_ = 1); the block is truncated to svdtol_
  // when it is complete (update_blocks). The dropped value is recorded in the block's error.
  start = std::chrono::steady_clock::now();
  const bool grow = !(su(rank)<svdtol_*svddelta_);
  const int rnew = grow ? rank+1 : rank;
  if(!grow) B.add_discarded(su(rank));
  const int maxrank = std::min(B.rows(), cols);
  const int rank_cap = std::min(maxrank, std::max(rnew + rnew/2, rnew + 2));
  const int P = tsvd_flush_(rnew);
  end = std::chrono::steady_clock::now();
  dur = end-start;
  timing(tstpmk_, 13) += dur.count();

  // [U; y] = [U 0; 0 1] unew = blkdiag(Uf, 1_{p+1}) [Qu unew_top; unew_last]: only the small rotation is updated
  start = std::chrono::steady_clock::now();
  {
    const int nq = B.qur_;
    grow_(upd_q1_, (Eigen::Index)(nq+1)*rnew, 0);
    ZMatrixMap Qn(upd_q1_.data(), nq+1, rnew);
    Qn.topRows(nq).noalias() = ZMatrixMap(B.Qu_.data(), nq, rank) * unew.topLeftCorner(rank, rnew);
    Qn.row(nq) = unew.block(rank, 0, 1, rnew);
    std::memcpy(grow_(B.Qu_, (Eigen::Index)(nq+1)*rnew, (Eigen::Index)(rf + 2*P + 2)*rank_cap), Qn.data(),
                sizeof(cplx) * (nq+1) * rnew);
    B.qur_ = nq+1;
    B.quc_ = rnew;
  }
  end = std::chrono::steady_clock::now();
  dur = end-start;
  timing(tstpmk_, 14) += dur.count();

  // flush of the U side after P appended rows: U = [Uf Qu_top; Qu_bot] (m+1) x rnew, Qu = 1
  start = std::chrono::steady_clock::now();
  if(p + 1 >= P) {
    const int m1 = mf + p + 1;
    grow_(upd_u_, (Eigen::Index)mf*rnew, 0);
    ZMatrixMap Ut(upd_u_.data(), mf, rnew);
    Ut.noalias() = ZMatrixMap(B.U_.data(), mf, rf) * ZMatrixMap(B.Qu_.data(), rf, rnew);
    const int row_cap = std::min(B.rows(), std::max(2*m1, 16));
    ZMatrixMap Un(B.reshape_U_(m1, rnew, row_cap, rank_cap), m1, rnew);
    Un.topRows(mf) = Ut;
    Un.bottomRows(p+1) = ZMatrixMap(B.Qu_.data() + (std::size_t)rf*rnew, p+1, rnew);
    Eigen::Map<ZMatrix>(grow_(B.Qu_, (Eigen::Index)rnew*rnew, 0), rnew, rnew).setIdentity();
    B.qur_ = B.quc_ = rnew;
  }
  end = std::chrono::steady_clock::now();
  dur = end-start;
  timing(tstpmk_, 15) += dur.count();

  // [V q] vnew = [V0 q] blkdiag(Qv, 1) vnew: V0 gains the column q (unless q = 0), Qv' = [Qv vnew_top; vnew_last]
  start = std::chrono::steady_clock::now();
  const bool addq = nrm > 0;
  const int w1 = addq ? w+1 : w;
  if(addq) {
    cplx *v0 = grow_keep_(B.V_, (Eigen::Index)cols*w1, (Eigen::Index)cols*std::min(rank_cap + P + 1, maxrank + P + 1),
                          (Eigen::Index)cols*w);
    Eigen::Map<ZColVector>(v0 + (std::size_t)cols*w, cols) = q;
    B.vcols_ = w1;
  }
  end = std::chrono::steady_clock::now();
  dur = end-start;
  timing(tstpmk_, 18) += dur.count();

  start = std::chrono::steady_clock::now();
  {
    grow_(upd_q2_, (Eigen::Index)w1*rnew, 0);
    ZMatrixMap Qn(upd_q2_.data(), w1, rnew);
    Qn.topRows(w).noalias() = ZMatrixMap(B.Qv_.data(), w, rank) * vnew.topLeftCorner(rank, rnew);
    if(addq) Qn.row(w) = vnew.block(rank, 0, 1, rnew);
    std::memcpy(grow_(B.Qv_, (Eigen::Index)w1*rnew, (Eigen::Index)(rank_cap + P + 1)*rank_cap), Qn.data(),
                sizeof(cplx) * w1 * rnew);
    B.qvr_ = w1;
    B.qvc_ = rnew;
  }
  B.set_S(su.head(rnew));
  B.set_rank(rnew);
  end = std::chrono::steady_clock::now();
  dur = end-start;
  timing(tstpmk_, 20) += dur.count();

  // flush of the V side when V0 holds P more columns than the rank: V0 = V0 Qv, Qv = 1
  start = std::chrono::steady_clock::now();
  if(w1 - rnew >= P) {
    grow_(upd_v2_, (Eigen::Index)cols*rnew, 0);
    Eigen::Map<ZMatrixCM> Vt(upd_v2_.data(), cols, rnew);
    Vt.noalias() = Eigen::Map<ZMatrixCM>(B.V_.data(), cols, w1) * ZMatrixMap(B.Qv_.data(), w1, rnew);
    std::memcpy(B.V_.data(), Vt.data(), sizeof(cplx) * cols * rnew);
    B.vcols_ = rnew;
    Eigen::Map<ZMatrix>(grow_(B.Qv_, (Eigen::Index)rnew*rnew, 0), rnew, rnew).setIdentity();
    B.qvr_ = B.qvc_ = rnew;
  }
  end = std::chrono::steady_clock::now();
  dur = end-start;
  timing(tstpmk_, 21) += dur.count();
#ifndef NDEBUG
  // HM-U9 (tier 1): new rank <= min(rows, cols); singular values finite, >= 0, non-increasing
  HNESSI_ASSERT(B.epsrank() <= std::min(row_cur+1, cols) && B.S().size() == B.epsrank(), "herm_matrix_hodlr::updatetsvd",
                HNESSI_KV(B.epsrank()), HNESSI_KV(row_cur), HNESSI_KV(cols));
  for(int i = 0; i < B.S().size(); i++)
    HNESSI_ASSERT(std::isfinite(B.S()(i)) && B.S()(i) >= 0 && (i == 0 || B.S()(i) <= B.S()(i-1)),
                  "herm_matrix_hodlr::updatetsvd", HNESSI_KV(i), HNESSI_KV(B.S()(i)));
#endif
}
} // namespace
