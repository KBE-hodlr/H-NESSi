/**
 * @file block.hpp
 * @brief Defines the block class for low-rank matrix storage using SVD in the HODLR library.
 */
#pragma once

#include "utils.hpp"
#include "checks.hpp"
#include <cmath>
#include <vector>



/**
 * @namespace h_nessi
 * @brief Namespace for hierarchical matrix algorithms and data structures.
 */
namespace h_nessi {

/** Read-only view of a RowMajor complex matrix with a leading dimension (the factors U, V of a block; the leading
 * dimension is the number of columns, except for the factors of a complete block that are packed with the other
 * orbital elements of the same block, WP-H step 4). */
using ZMatrixCMap = Eigen::Map<const ZMatrix, 0, Eigen::OuterStride<>>;

/** WP-H step 3: read-only strided view of a complex matrix: element (a,c) = p[a*rs + c*cs], conjugated if conj. */
struct zview { const cplx *p; int rows, cols; long rs, cs; bool conj; };
/** WP-H step 3: writable strided view: element (a,c) = p[a*rs + c*cs]. */
struct zmview { cplx *p; int rows, cols; long rs, cs; };
/** Views of a dense Eigen object with direct access (Matrix, Map with any strides, block of these). */
template <class M> inline zview zv(const M &m, bool conj = false) {
  return zview{m.data(), (int)m.rows(), (int)m.cols(), (long)m.rowStride(), (long)m.colStride(), conj};
}
template <class M> inline zmview zmv(M &&m) {
  return zmview{m.data(), (int)m.rows(), (int)m.cols(), (long)m.rowStride(), (long)m.colStride()};
}
/** C (mode 0: =, 1: +=, 2: -=) opA(A) * B on strided views; opA: 0 = A, 1 = A^T, 2 = conj(A), 3 = A^H; B is conjugated
 * if B.conj. Plain loops for small products, Eigen's GEMM otherwise (WP-H; block.cpp). */
void zgemm_view(const zview &A, int opA, const zview &B, const zmview &C, int mode);

/**
 * @class block
 * @brief Stores a single block of a matrix in compressed SVD form for HODLR algorithms.
 *
 * The block class represents a matrix block compressed via singular value decomposition (SVD):
 * \f$ B = U S V^\dagger \f$, B(a,c) = sum_r U(a,r) S(r) conj(V(c,r)).
 * - U: Left singular vectors (built rows x epsrank)
 * - S: Singular values (epsrank)
 * - V: Right singular vectors (cols x epsrank), V itself (not V^dagger)
 *
 * Storage (WP-H step 2): U and V are RowMajor (Udata()[a*ldU() + r] = U(a,r), Vdata()[c*ldV() + r] = V(c,r); the leading
 * dimension is the number of columns, except for a packed complete block, step 4) in buffers with spare capacity, so
 * that the incremental TSVD can append rows and grow the rank without reallocating them on every update. U() and V() are
 * read-only views of the logical factors; they are written with set_U / set_V (or by the update kernels of
 * herm_matrix_hodlr). Capacity beyond the logical size is released by shrink_to_fit() (called when a block is
 * complete).
 *
 * Deferred form (WP-H step 3, Brand's rotation accumulation): while a block is being built, herm_matrix_hodlr keeps it
 * as U = [Uf Qu_top; Qu_bot] (Uf: rows built at the last flush x rf, Qu: (rf + rows appended since) x epsrank) and
 * V = V0 Qv (V0: cols x w, stored column-major, the columns of the last flush plus the residual directions appended
 * since; Qv: w x epsrank), so that an appended row costs O((rf + w) r^2 + cols w) instead of O((rows + cols) r^2).
 * In this form U(), V(), Udata(), Vdata() are not available (h_nessi::state_error); the contraction members below
 * (Ut_mul, U_add, Uc_sub, Vh_mul, Vt_mul, Vc_add, V_row, value) work in both forms and are what the solvers use.
 * materialize() (and the completion of the block) multiplies the rotations out; the writers use U_explicit() /
 * V_explicit() and leave the block unchanged.
 *
 * Packed form (WP-H step 4): the factors of a complete block live in the packed group storage of the owning
 * blocks_list (blocks_list::pack); U(), V() are then views with the group width as leading dimension, and the block is
 * read-only (set_U, set_V, truncate throw h_nessi::state_error).
 */
class block {
  public:


    /**
     * @brief Default constructor: an empty 0x0 block of rank 0 with zero SVD tolerance.
     */
    block();

    /**
     * @brief Constructs a block with specified dimensions, rank, and SVD tolerance.
     * @param rows Number of rows.
     * @param cols Number of columns.
     * @param epsrank SVD rank (number of singular values/vectors).
     * @param svdtol SVD truncation tolerance.
     */
    block(int rows,int cols,int epsrank,double svdtol);

    /**
     * @brief Resize only the SVD rank of the block.
     * @param epsrank New SVD rank.
     */
    void set_rank(int epsrank);


    /** @brief Get the number of columns in the block. */
    int cols(void) const {return cols_;};
    /** @brief Get the number of rows in the block. */
    int rows(void) const {return rows_;};
    /** @brief Get the SVD rank of the block. */
    int epsrank(void) const {return epsrank_;};
    /** @brief Get the SVD truncation tolerance. */
    double svdtol(void) const {return svdtol_;};
    /** @brief Access the singular values vector. */
    DColVector &S(void) {return S_;};
    /** @brief Read-only access to the singular values. */
    const DColVector &S(void) const {return S_;};
    /** @brief Read-only view of the left singular vectors (built rows x epsrank, RowMajor, leading dimension ldU()).
     * Explicit form only (state_error for a block in the deferred form; see materialize()). */
    ZMatrixCMap U(void) const {
      require_explicit_("block::U");
      return ZMatrixCMap(up_(), urows_, ucols_, Eigen::OuterStride<>(ldu_()));
    };
    /** @brief Read-only view of the right singular vectors (cols x epsrank, RowMajor). Explicit form only. */
    ZMatrixCMap V(void) const {
      require_explicit_("block::V");
      return ZMatrixCMap(vp_(), vrows_, vcols_, Eigen::OuterStride<>(ldv_()));
    };


    /** @brief Get a pointer to the singular values data. */
    double *Sdata(void) {return S_.data();};
    /** @brief Get a pointer to the left singular vector data: RowMajor, U(a,r) = Udata()[a*ldU() + r]. Explicit form
     * only. The data of a complete (packed) block are read-only. */
    cplx *Udata(void) {require_explicit_("block::Udata"); return const_cast<cplx*>(up_());};
    /** @brief Get a pointer to the right singular vector data: RowMajor, V(c,r) = Vdata()[c*ldV() + r]. Explicit form only. */
    cplx *Vdata(void) {require_explicit_("block::Vdata"); return const_cast<cplx*>(vp_());};
    /** @brief Leading dimension of Udata() (= epsrank, or the packed group width for a complete block, WP-H step 4). */
    long ldU(void) const {return ldu_();};
    /** @brief Leading dimension of Vdata(). */
    long ldV(void) const {return ldv_();};
    /** @brief WP-H step 4: true if the factors live in the packed storage of the owning blocks_list (complete block). */
    bool packed(void) const {return eu_ != nullptr;};

    /** @brief WP-H step 3: true while the block holds deferred rotations (U = [Uf Qu_top; Qu_bot], V = V0 Qv). */
    bool deferred(void) const {return deferred_;};
    /** @brief WP-H step 3: number of rows of U (built rows), in both forms. */
    int urows(void) const {return deferred_ ? urows_ + qur_ - ucols_ : urows_;};
    /** @brief WP-H step 3: multiply the deferred rotations out (explicit form afterwards; a no-op for an explicit
     * block). The result is the same block to roundoff; later updates then round differently than without the call. */
    void materialize(void);
    /** @brief WP-H step 3: copies of the explicit factors U (urows() x epsrank) and V (cols x epsrank) in either form,
     * without changing the block (used by the writers). */
    ZMatrix U_explicit(void) const;
    ZMatrix V_explicit(void) const;

    /** @name WP-H step 3: contractions with the factors, valid in both forms. X, T are read-only strided views (zview,
     * built from an Eigen Map with zv(); optionally conjugated), Y, tmp writable strided views (zmv()); k = any number of
     * columns. Small products use plain loops, larger ones Eigen's GEMM (one out-of-line implementation, block.cpp). */
    ///@{
    /** tmp (epsrank x k) = U^T X, X: urows() x k */
    void Ut_mul(const zview &X, const zmview &tmp) const;
    /** Y (urows() x k) += U T, T: epsrank x k */
    void U_add(const zview &T, const zmview &Y) const;
    /** Y (urows() x k) -= conj(U) T */
    void Uc_sub(const zview &T, const zmview &Y) const;
    /** tmp (epsrank x k) = V^H X, X: cols x k */
    void Vh_mul(const zview &X, const zmview &tmp) const;
    /** tmp (epsrank x k) = V^T X */
    void Vt_mul(const zview &X, const zmview &tmp) const;
    /** Y (cols x k) += conj(V) T */
    void Vc_add(const zview &T, const zmview &Y) const;
    /** row c of V (1 x epsrank) */
    ZRowVector V_row(int c) const;
    /** B(a,c) = sum_r U(a,r) S(r) conj(V(c,r)) */
    cplx value(int a, int c) const;
    ///@}


    /** @brief Set the singular values vector.
     * @param S New singular values.
     */
    void set_S(const DColVector &S) {S_=S;};
    /** @brief Set the left singular vector matrix (copied into the block's buffer; the capacity is kept if it suffices).
     * @param U New U matrix.
     */
    void set_U(const ZMatrix &U);
    /** @brief Set the right singular vector matrix (copied into the block's buffer; the capacity is kept if it suffices).
     * @param V New V matrix.
     */
    void set_V(const ZMatrix &V);
    /** @brief Set the SVD truncation tolerance.
     * @param svdtol New tolerance value.
     */
    void set_svdtol(double svdtol) {svdtol_=svdtol;};
    /** @brief Set the SVD rank.
     * @param epsrank New rank value.
     */
    void set_epsrank(int epsrank) {
      HNESSI_ASSERT(epsrank >= 0, "block::set_epsrank", HNESSI_KV(epsrank));   // BK-2 (int since WP6b, was double)
      epsrank_=epsrank;
    };
    /** @brief Set the number of rows in the block.
     * @param rows New number of rows.
     */
    void set_rows(int rows) {rows_=rows;};
    /** @brief Set the number of columns in the block.
     * @param cols New number of columns.
     */
    void set_cols(int cols) {cols_=cols;};

    /** @brief WP-H: sum of the squares of all singular values discarded so far by the incremental TSVD of this block
     * (the newest singular value of a row update that is below the working threshold, and the values removed by the
     * completion truncation). In exact arithmetic the Frobenius error of the block is sqrt(trunc_err2()). */
    double trunc_err2(void) const {return trunc_err2_;};
    /** @brief WP-H: sqrt(trunc_err2()), the Frobenius-norm estimate of the truncation error of the block. */
    double trunc_err(void) const {return std::sqrt(trunc_err2_);};
    /** @brief WP-H: set the accumulated squared truncation error (checkpoint restore). */
    void set_trunc_err2(double e2) {trunc_err2_ = e2;};
    /** @brief WP-H: add a discarded singular value sigma to the accumulated error (trunc_err2 += sigma^2). */
    void add_discarded(double sigma) {trunc_err2_ += sigma*sigma;};

    /**
     * @brief WP-H: truncate the factors to the singular values S_i >= tol (S is sorted descending), keeping at least
     * min_rank (<= epsrank) of them; the removed values are added to trunc_err2(). Returns the new rank.
     */
    int truncate(double tol, int min_rank = 1);

    /** @brief WP-H: bytes held by the block: U, V buffers (with capacity), S, the deferred rotations Qu, Qv and the
     * scalar members added by WP-H (for herm_matrix_hodlr::get_memory_usage). */
    double memory_bytes(void) const {
      return sizeof(cplx) * (double)(U_.size() + V_.size() + Qu_.size() + Qv_.size()) + sizeof(double) * (double)S_.size() +
             sizeof(trunc_err2_) + sizeof(urows_) + sizeof(ucols_) + sizeof(vrows_) + sizeof(vcols_) + sizeof(deferred_) +
             4 * sizeof(qur_) + sizeof(eu_) + sizeof(ev_) + sizeof(eldu_) + sizeof(eldv_);
    };   // packed factors (WP-H step 4) are counted by the owning blocks_list
    /** @brief WP-H step 2: release the spare capacity of U and V (exact sizes afterwards). */
    void shrink_to_fit(void);

    /// @private WP-H step 2: the incremental TSVD writes the new factors in place.
    /** Make U a rows x cols factor (RowMajor, packed) with room for `row_cap` x `col_cap` without reallocation and
     * return its buffer; existing contents are NOT preserved when the shape changes. */
    cplx *reshape_U_(int rows, int cols, int row_cap, int col_cap);
    /** Same for V. */
    cplx *reshape_V_(int rows, int cols, int row_cap, int col_cap);


  private:
    friend class herm_matrix_hodlr;   // the incremental TSVD (updatetsvd) and the checkpoint I/O use the deferred form
    friend class blocks_list;         // packing of complete blocks (WP-H step 4)
    // explicit form: own buffers, or the packed storage of the blocks_list (eu_/ev_ != nullptr)
    const cplx *up_() const {return eu_ ? eu_ : U_.data();}
    const cplx *vp_() const {return ev_ ? ev_ : V_.data();}
    long ldu_() const {return eu_ ? eldu_ : ucols_;}
    long ldv_() const {return ev_ ? eldv_ : vcols_;}
    void require_unpacked_(const char *where) const {
      HNESSI_REQUIRE_STATE(eu_ == nullptr, where, detail::note{"the block is complete and its factors are packed "
                           "with the other orbital elements (read-only, WP-H step 4)"});
    }
    /// point the factors into packed storage (and release the own buffers)
    void attach_packed_(const cplx *u, long ldu, const cplx *v, long ldv) {
      eu_ = u; eldu_ = ldu; ev_ = v; eldv_ = ldv;
      U_.resize(0); V_.resize(0);
    }
    void require_explicit_(const char *where) const {
      HNESSI_REQUIRE_STATE(!deferred_, where, detail::note{"the block holds deferred rotations (it is being built); "
                           "use the contraction members or materialize() first (WP-H)"});
    }
    using ZMatrixCM = Eigen::Matrix<cplx, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
    /// restore a deferred form (checkpoint read): Uf (mf x rf), Qu ((rf+p) x r), V0 (n x w), Qv (w x r)
    void set_deferred_(const ZMatrix &Uf, const ZMatrix &Qu, const ZMatrix &V0, const ZMatrix &Qv);
    /// deferred form: Uf (urows_ x ucols_, RowMajor) in U_, V0 (vrows_ x vcols_, ColMajor) in V_
    // Product operands are non-const Maps (over const data; never written through): Eigen 3.4 evaluates small products
    // with a Map<const Matrix> operand through a markedly slower kernel (measured 3x on 8x8 rank-4 blocks), so the
    // contractions below use these views, like the solvers did with Udata()/Vdata() before WP-H.
    ZMatrixMap Uf_() const {return ZMatrixMap(const_cast<cplx*>(U_.data()), urows_, ucols_);}
    Eigen::Map<ZMatrixCM> V0_() const {return Eigen::Map<ZMatrixCM>(const_cast<cplx*>(V_.data()), vrows_, vcols_);}
    ZMatrixMap Qu() const {return ZMatrixMap(const_cast<cplx*>(Qu_.data()), qur_, quc_);}
    ZMatrixMap Qv() const {return ZMatrixMap(const_cast<cplx*>(Qv_.data()), qvr_, qvc_);}
    // Eigen-allocated (EIGEN_MAX_ALIGN_BYTES-aligned like the former ZMatrix members: the vectorised kernels peel by
    // alignment, so the base alignment must not change for bitwise-identical results)
    ZColVector U_;   /**< Left singular vectors: urows_ x ucols_ RowMajor packed, with spare capacity. */
    ZColVector V_;   /**< Right singular vectors: vrows_ x vcols_ RowMajor packed, with spare capacity. */
    DColVector S_;   /**< Singular values vector. */
    double svdtol_;  /**< SVD truncation tolerance. */
    int epsrank_;    /**< SVD rank. */
    int rows_;       /**< Number of rows in the block. */
    int cols_;       /**< Number of columns in the block. */
    int urows_ = 0, ucols_ = 0;   /**< WP-H step 2: logical shape of U. */
    int vrows_ = 0, vcols_ = 0;   /**< WP-H step 2: logical shape of V. */
    double trunc_err2_ = 0;   /**< WP-H: sum of squares of the discarded singular values (see trunc_err2()). */
    bool deferred_ = false;   /**< WP-H step 3: deferred form (see the class note). */
    const cplx *eu_ = nullptr, *ev_ = nullptr;   /**< WP-H step 4: packed factors (owned by the blocks_list), or null */
    long eldu_ = 0, eldv_ = 0;                   /**< WP-H step 4: their leading dimensions */
    ZColVector Qu_;   /**< WP-H step 3: accumulated left rotation, qur_ x quc_ = (ucols_ + rows appended since the last
                           flush) x epsrank, RowMajor packed, with spare capacity. */
    ZColVector Qv_;   /**< WP-H step 3: accumulated right rotation, qvr_ x qvc_ = vcols_ x epsrank, RowMajor packed. */
    int qur_ = 0, quc_ = 0, qvr_ = 0, qvc_ = 0;
};

}  // namespace
