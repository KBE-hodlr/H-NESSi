#include <iostream>
#include "h_nessi/blocks_keldysh.hpp"
#include "h_nessi/checks.hpp"
#include <algorithm>

namespace h_nessi {

/* #######################################################################################
#
#  Blocks list
#
########################################################################################*/

blocks_list::blocks_list() : blocks_() {
    nbox_=0;
    size1_=0;
    size2_=0;
}


blocks_list::blocks_list(int nbox, std::vector<int>& nrows, std::vector<int>& ncols,
                         double svdtol, int size1, int size2)
    : nbox_(nbox), size1_(size1), size2_(size2),
      blocks_(nbox, std::vector<std::vector<block>>(size1, std::vector<block>(size2)))
{
    HNESSI_ASSERT(nrows.size() == nbox && ncols.size() == nbox, "blocks_list::blocks_list", HNESSI_KV(nrows.size()),
                  HNESSI_KV(ncols.size()), HNESSI_KV(nbox));   // BK-3
    // BK-4 (tier 1)
    HNESSI_ASSERT(nbox >= 0 && size1 >= 1 && size2 >= 1, "blocks_list::blocks_list", HNESSI_KV(nbox), HNESSI_KV(size1),
                  HNESSI_KV(size2));
#ifndef NDEBUG
    for (int n = 0; n < nbox; ++n)
        HNESSI_ASSERT(nrows[n] >= 1 && ncols[n] >= 1, "blocks_list::blocks_list", HNESSI_KV(n), HNESSI_KV(nrows[n]),
                      HNESSI_KV(ncols[n]));
#endif

    // Initialize each block
    for (int n = 0; n < nbox_; ++n) {
        for (int i = 0; i < size1_; ++i) {
            for (int j = 0; j < size2_; ++j) {
                blocks_[n][i][j] = block(nrows[n], ncols[n], 0, svdtol); 
            }
        }
    }
}


blocks_list::blocks_list(const blocks_list &o)
    : packs_(o.packs_), blocks_(o.blocks_), nbox_(o.nbox_), size1_(o.size1_), size2_(o.size2_) {
    for(int b = 0; b < (int)packs_.size(); b++) if(packs_[b].valid) repoint_(b);
}

blocks_list &blocks_list::operator=(const blocks_list &o) {
    if(this == &o) return *this;
    packs_ = o.packs_;
    blocks_ = o.blocks_;
    nbox_ = o.nbox_; size1_ = o.size1_; size2_ = o.size2_;
    for(int b = 0; b < (int)packs_.size(); b++) if(packs_[b].valid) repoint_(b);
    return *this;
}

// WP-H step 4: pack the factors of the complete block b (see the header)
void blocks_list::pack(int b, bool u_by_first) {
    HNESSI_ASSERT(0 <= b && b < nbox_, "blocks_list::pack", HNESSI_KV(b), HNESSI_KV(nbox_));
    if((int)packs_.size() < nbox_) packs_.resize(nbox_);
    pack_t &P = packs_[b];
    HNESSI_REQUIRE_STATE(!P.valid, "blocks_list::pack", HNESSI_KV(b), detail::note{"block is already packed"});
    const int es = size1_ * size2_;
    P.u_by_first = u_by_first;
    P.m = blocks_[b][0][0].urows();
    P.n = blocks_[b][0][0].cols();
    const int ngu = u_by_first ? size1_ : size2_, ngv = u_by_first ? size2_ : size1_;
    P.RU.assign(ngu, 0); P.RV.assign(ngv, 0); P.UO.assign(ngu, 0); P.VO.assign(ngv, 0);
    P.ucol.assign(es, 0); P.vcol.assign(es, 0);
    for(int i = 0; i < size1_; i++)
        for(int j = 0; j < size2_; j++) {
            const block &B = blocks_[b][i][j];
            HNESSI_REQUIRE_STATE(!B.deferred() && !B.packed() && B.urows() == P.m && B.cols() == P.n &&
                                 B.ucols_ == B.epsrank() && B.vcols_ == B.epsrank() && B.vrows_ == P.n,
                                 "blocks_list::pack", HNESSI_KV(b), HNESSI_KV(i), HNESSI_KV(j), HNESSI_KV(B.urows()),
                                 HNESSI_KV(P.m), HNESSI_KV(B.epsrank()));
            const int gu = u_by_first ? i : j, gv = u_by_first ? j : i;
            P.ucol[i*size2_ + j] = P.RU[gu]; P.RU[gu] += B.epsrank();
            P.vcol[i*size2_ + j] = P.RV[gv]; P.RV[gv] += B.epsrank();
        }
    long nu = 0, nv = 0;
    for(int g = 0; g < ngu; g++) { P.UO[g] = nu; nu += (long)P.m * P.RU[g]; }
    for(int g = 0; g < ngv; g++) { P.VO[g] = nv; nv += (long)P.n * P.RV[g]; }
    P.U.resize(nu);
    P.V.resize(nv);
    for(int i = 0; i < size1_; i++)
        for(int j = 0; j < size2_; j++) {
            const block &B = blocks_[b][i][j];
            const int gu = u_by_first ? i : j, gv = u_by_first ? j : i, r = B.epsrank(), e = i*size2_ + j;
            Eigen::Map<ZMatrix, 0, Eigen::OuterStride<>>(P.U.data() + P.UO[gu] + P.ucol[e], P.m, r,
                                                         Eigen::OuterStride<>(P.RU[gu])) = B.U();
            Eigen::Map<ZMatrix, 0, Eigen::OuterStride<>>(P.V.data() + P.VO[gv] + P.vcol[e], P.n, r,
                                                         Eigen::OuterStride<>(P.RV[gv])) = B.V();
        }
    P.valid = true;
    repoint_(b);
}

void blocks_list::repoint_(int b) {
    const pack_t &P = packs_[b];
    for(int i = 0; i < size1_; i++)
        for(int j = 0; j < size2_; j++) {
            const int gu = P.u_by_first ? i : j, gv = P.u_by_first ? j : i, e = i*size2_ + j;
            blocks_[b][i][j].attach_packed_(P.U.data() + P.UO[gu] + P.ucol[e], P.RU[gu],
                                            P.V.data() + P.VO[gv] + P.vcol[e], P.RV[gv]);
        }
}

double blocks_list::pack_memory_bytes() const {
    double m = sizeof(pack_t) * (double)packs_.capacity();
    for(const pack_t &P : packs_)
        m += sizeof(cplx) * (double)(P.U.size() + P.V.size()) +
             sizeof(long) * (double)(P.UO.capacity() + P.VO.capacity()) +
             sizeof(int) * (double)(P.RU.capacity() + P.RV.capacity() + P.ucol.capacity() + P.vcol.capacity());
    return m;
}

void blocks_list::apply_packed_impl_(int b, bool f1_is_U, int op1, int op2, cplx alpha, int mode, int f2_row0,
                                     int f2_rows, const zview *X, const zmview *Y, ZColVector &scratch) const {
    const pack_t &P = packs_[b];
    const bool f1_first = (f1_is_U == P.u_by_first);
    const int ng1 = f1_first ? size1_ : size2_, ng2 = f1_first ? size2_ : size1_;
    const int m1 = f1_is_U ? P.m : P.n, m2 = f1_is_U ? P.n : P.m;
    const ZColVector &F1 = f1_is_U ? P.U : P.V, &F2 = f1_is_U ? P.V : P.U;
    const std::vector<long> &O1 = f1_is_U ? P.UO : P.VO, &O2 = f1_is_U ? P.VO : P.UO;
    const std::vector<int> &R1 = f1_is_U ? P.RU : P.RV, &R2 = f1_is_U ? P.RV : P.RU;
    const std::vector<int> &C1 = f1_is_U ? P.ucol : P.vcol, &C2 = f1_is_U ? P.vcol : P.ucol;
    const int k = X[0].cols;
    // T_g = op1(F1_g)^T X_g for all groups, stacked; W_h = (alpha S_e) T_g[e] gathered in F2-group order
    // caller-owned scratch (grown on demand): T (sum_g R1[g] x k) followed by W (max_h R2[h] x k)
    long nT = 0, maxR2 = 0;
    for(int g = 0; g < ng1; g++) nT += R1[g];
    for(int h = 0; h < ng2; h++) maxR2 = std::max<long>(maxR2, R2[h]);
    if(scratch.size() < (nT + maxR2) * k) scratch.resize((nT + maxR2) * k);
    cplx *const Tdat = scratch.data(), *const Wdat = scratch.data() + nT * k;
    long TOs[16];
    std::vector<long> TOh;
    if(ng1 > 16) TOh.resize(ng1);
    long *TO = ng1 > 16 ? TOh.data() : TOs;
    long t = 0;
    for(int g = 0; g < ng1; g++) {
        TO[g] = t;
        if(R1[g] > 0)
            zgemm_view(zview{F1.data() + O1[g], m1, R1[g], R1[g], 1, false}, op1, X[g],
                       zmview{Tdat + t*k, R1[g], k, k, 1}, 0);
        t += R1[g];
    }
    (void)m2;
    for(int h = 0; h < ng2; h++) {
        if(R2[h] == 0) continue;
        for(int g = 0; g < ng1; g++) {
            const int i = f1_first ? g : h, j = f1_first ? h : g, e = i*size2_ + j;
            const block &B = blocks_[b][i][j];
            const int r = B.epsrank();
            const cplx *src = Tdat + (TO[g] + C1[e]) * k;
            cplx *dst = Wdat + (long)C2[e] * k;
            const double *S = B.S().data();
            for(int q = 0; q < r; q++) {
                const cplx f = alpha * S[q];
                for(int c = 0; c < k; c++) dst[q*k + c] = f * src[q*k + c];
            }
        }
        zgemm_view(zview{F2.data() + O2[h] + (long)f2_row0 * R2[h], f2_rows, R2[h], R2[h], 1, false}, op2,
                   zview{Wdat, R2[h], k, k, 1, false}, Y[h], mode);
    }
}

// t1 and t2 are measured from the edge of the block
void blocks_list::get_compress(int t1,int t2,int b,ZMatrix &M){
  // BK-5: M is not resized
  HNESSI_ASSERT(M.rows() == size1_ && M.cols() == size2_, "blocks_list::get_compress", HNESSI_KV(M.rows()),
                HNESSI_KV(M.cols()), HNESSI_KV(size1_));
  get_compress(t1, t2, b, M.data());
}


void blocks_list::get_compress(int t1,int t2,int b,cplx *M){
    HNESSI_ASSERT(0 <= b && b < nbox_, "blocks_list::get_compress", HNESSI_KV(b), HNESSI_KV(nbox_));   // BK-5
    for(int i=0;i<size1_;i++){
        for(int j=0;j<size2_;j++){
            const block &B = blocks_[b][i][j];
            // BK-5 (tier 1): row t1 built, column t2 inside the block, S consistent with epsrank
            HNESSI_ASSERT(0 <= t1 && t1 < B.urows() && 0 <= t2 && t2 < B.cols() && B.S().size() >= B.epsrank(),
                          "blocks_list::get_compress", HNESSI_KV(t1), HNESSI_KV(t2), HNESSI_KV(b), HNESSI_KV(B.urows()),
                          HNESSI_KV(B.cols()), HNESSI_KV(B.epsrank()));
            M[i*size2_ + j] = B.value(t1, t2);   // WP-H: explicit (the former expression, bitwise) or deferred form
        }
    }
}

/* #######################################################################################
#
#  Specialization for retarded
#
########################################################################################*/


ret_blocks::ret_blocks() {
    data_=blocks_list();
    ndir_ = 0;
    dirtricol_ = std::vector<std::complex<double>>(0);
}


ret_blocks::ret_blocks(int nbox,int ndir,std::vector<int> &nrows,std::vector<int> &ncols,double svdtol,int size1,int size2) :
data_(nbox,nrows,ncols,svdtol,size1,size2)
{
    HNESSI_ASSERT(ndir >= 0, "ret_blocks::ret_blocks", HNESSI_KV(ndir));   // BK-7
//    data_=blocks_list(nbox,nrows,ncols,svdtol,size1,size2);
    ndir_=ndir;
    dirtricol_ = std::vector<std::complex<double>>(ndir_*size1*size2);
}


void ret_blocks::set_direct_col(int i,ZMatrix &M){
    // BK-8, LX-18 (tier 1)
    HNESSI_ASSERT(0 <= i && i < ndir_ && M.rows() == data_.size1() && M.cols() == data_.size2(),
                  "ret_blocks::set_direct_col", HNESSI_KV(i), HNESSI_KV(ndir_), HNESSI_KV(M.rows()), HNESSI_KV(M.cols()));
    ZMatrixMap(dirtricol_.data() + i*data_.size1()*data_.size2(), data_.size1(), data_.size2()) = M;
}

void ret_blocks::get_direct_col(int i,ZMatrix &M){
    HNESSI_ASSERT(0 <= i && i < ndir_, "ret_blocks::get_direct_col", HNESSI_KV(i), HNESSI_KV(ndir_));   // BK-8, LX-18
    M = ZMatrixMap(dirtricol_.data() + i*data_.size1()*data_.size2(), data_.size1(), data_.size2());
}

void ret_blocks::get_direct_col(int i,cplx *M){
    HNESSI_ASSERT(0 <= i && i < ndir_, "ret_blocks::get_direct_col", HNESSI_KV(i), HNESSI_KV(ndir_));   // BK-8, LX-18
    memcpy(M, dirtricol_.data()+i*data_.size1()*data_.size2(), data_.size1()*data_.size2()*sizeof(cplx));
}

// t1 and t2 are measured from the edge of the block
void ret_blocks::get_compress(int t1,int t2,int b,ZMatrix &M){
    data_.get_compress(t1,t2,b,M);   // BK-6: checked in blocks_list
}


// t1 and t2 are measured from the edge of the block
void ret_blocks::get_compress(int t1,int t2,int b,cplx *M){
    data_.get_compress(t1,t2,b,M);
}

/* #######################################################################################
#
#  Specialization for lesser
#
########################################################################################*/

les_blocks::les_blocks() {
    data_=blocks_list();
 }

les_blocks::les_blocks(int nbox,std::vector<int> &nrows,std::vector<int> &ncols,double svdtol,int size1,int size2) :
data_(nbox,nrows,ncols,svdtol,size1,size2)
{
}


void les_blocks::get_compress(int t1,int t2,int b,ZMatrix &M){
    data_.get_compress(t1,t2,b,M);   // BK-6: checked in blocks_list
}

void les_blocks::get_compress(int t1,int t2,int b,cplx *M){
    data_.get_compress(t1,t2,b,M);
}


/* #######################################################################################
#
#  Specialization for mixed
#
########################################################################################*/
tv_blocks::tv_blocks() :
    data_(0,cplx(0.,0.)) {
}

tv_blocks::tv_blocks(int size1,int size2,int nt,int ntau,double svdtol) : 
      data_(nt*ntau*size1*size2,std::complex<double>(0.,0.)) {
    HNESSI_ASSERT(size1 >= 1 && size2 >= 1 && nt >= 1 && ntau >= 1, "tv_blocks::tv_blocks", HNESSI_KV(size1),
                  HNESSI_KV(size2), HNESSI_KV(nt), HNESSI_KV(ntau));   // BK-9
}

} // namespace
