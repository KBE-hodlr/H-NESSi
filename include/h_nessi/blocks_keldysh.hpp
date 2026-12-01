
/**
 * @file blocks_keldysh.hpp
 * @brief Declares classes for storing and manipulating two-time contour objects using HODLR compression in the Keldysh formalism.
 *
 * This file provides classes for compressed storage and access of two-time Green's functions and related objects on the Keldysh contour, using hierarchical matrix algorithms.
 */
#pragma once

#include "block.hpp"
#include "utils.hpp"


/**
 * @namespace h_nessi
 * @brief Namespace for hierarchical matrix algorithms and quantum many-body data structures.
 */
namespace h_nessi {


/**
 * @class blocks_list
 * @brief Stores arrays of block objects and directly stored entries for two-time Keldysh contour objects.
 *
 * The blocks_list class manages a set of block matrices, each compressed using SVD, for efficient storage and manipulation of two-time Green's functions and related objects.
 */
class blocks_list{
  public: 

    /**
     * @brief Default constructor. Initializes an empty blocks_list object.
     */
    blocks_list();

    /**
     * @brief Constructs a blocks_list object with specified parameters.
     * @param nbox Number of block boxes.
     * @param nrows Vector of row dimensions for each block.
     * @param ncols Vector of column dimensions for each block.
     * @param svdtol SVD truncation tolerance.
     * @param size1 Column dimension in orbital space.
     * @param size2 Row dimension in orbital space.
     */
    blocks_list(int nbox,std::vector<int> &nrows,std::vector<int> &ncols,double svdtol,int size1,int size2);

    /** Copy: deep copy; the packed factors of the copy point into its own packed storage (WP-H step 4). */
    blocks_list(const blocks_list &o);
    blocks_list &operator=(const blocks_list &o);
    blocks_list(blocks_list &&o) = default;              // buffers move with their (stable) heap storage
    blocks_list &operator=(blocks_list &&o) = default;



    /** @brief Returns the number of block boxes. */
    int nbox(void) const {return nbox_;};
    /** @brief Returns the column dimension in orbital space. */
    int size1(void) const {return size1_;};
    /** @brief Returns the row dimension in orbital space. */
    int size2(void) const {return size2_;};
    /** @brief Returns block objects. */
    std::vector<std::vector<std::vector<block>>> &blocks() { return blocks_; }


    /**
     * @brief Retrieves the value of the compressed block and stores it in matrix M.
     * @param i Block row index. - this is a real-time argument but it is measured from the edge of the block
     * @param j Block column index. - this is a real-time argument but it is measured from the edge of the block
     * @param b Block box index.
     * @param M Output matrix.
     */
    void get_compress(int i,int j, int b, ZMatrix &M);
    /**
     * @brief Retrieves the value of the compressed block and stores it in array M.
     * @param i Block row index. - this is a real-time argument but it is measured from the edge of the block
     * @param j Block column index. - this is a real-time argument but it is measured from the edge of the block
     * @param b Block box index.
     * @param M Output array.
     */
    void get_compress(int i,int j, int b, cplx *M);

    /**
     * @name WP-H step 4: packed storage of complete blocks
     * When block b is complete (all rows added, explicit form), pack(b, u_by_first) copies the U factors of its
     * size1*size2 orbital elements into size1 (u_by_first) or size2 contiguous group matrices, U_g = [U_{g,0} | U_{g,1}
     * | ...] (u_by_first: group g = first orbital index; otherwise U_g = [U_{0,g} | U_{1,g} | ...]), and the V factors
     * into groups by the other index. The element blocks then view their factors in the groups (read-only, leading
     * dimension = group width, block::ldU()/ldV()); their own buffers are released. The solvers apply a packed block
     * with apply_packed (one product per group instead of one per element). S stays in the element blocks.
     */
    ///@{
    void pack(int b, bool u_by_first);
    bool packed(int b) const {return b < (int)packs_.size() && packs_[b].valid;}
    /**
     * Y_h (mode 1: +=, 2: -=) sum_g op2(F2_e[rows]) (alpha S_e) op1(F1_e)^T X_g over the elements e of block b, for a
     * packed block: F1 = U (f1_is_U) or V, op1 = 1 (transpose) or 3 (adjoint); F2 = the other factor, op2 = 0 (as is)
     * or 2 (conjugate), restricted to the rows [f2_row0, f2_row0 + f2_rows). g runs over the groups of F1 (X(g): view
     * of the operand for group g, rows = rows of F1), h over the groups of F2 (Y(h): view of the output, f2_rows rows);
     * the element of (g, h) is (g, h) if F1 is grouped by the first orbital index, else (h, g). `scratch` is the
     * caller's work buffer (grown on demand; dyson::pack_tmp_).
     */
    template <class XF, class YF>
    void apply_packed(int b, bool f1_is_U, int op1, int op2, cplx alpha, int mode, int f2_row0, int f2_rows, XF &&X,
                      YF &&Y, ZColVector &scratch) const;
    /** bytes of the packed storage (for the memory report) */
    double pack_memory_bytes() const;
    ///@}


  private:
    /// WP-H step 4: packed factors of one complete block
    struct pack_t {
      bool valid = false;
      bool u_by_first = true;
      int m = 0, n = 0;                    // rows of U, rows of V
      ZColVector U, V;                     // groups concatenated, each RowMajor (m x RU[g]) / (n x RV[g])
      std::vector<long> UO, VO;            // offset of group g in U / V
      std::vector<int> RU, RV;             // width (total rank) of group g
      std::vector<int> ucol, vcol;         // per element e = i*size2+j: first column in its U group / V group
    };
    std::vector<pack_t> packs_;            /**< WP-H step 4: per block (empty or invalid = not packed) */
    void repoint_(int b);                  /**< point the element blocks of b into packs_[b] */
    void apply_packed_impl_(int b, bool f1_is_U, int op1, int op2, cplx alpha, int mode, int f2_row0, int f2_rows,
                            const zview *X, const zmview *Y, ZColVector &scratch) const;
    std::vector<std::vector<std::vector<block>>> blocks_;/**< Set of blocks stored in compressed form. Order: [block b][i][j], i < size1_, j < size2_ */
    int nbox_;                /**< Number of block boxes. */
    int size1_;               /**< Column dimension in orbital space. */
    int size2_;               /**< Row dimension in orbital space. */
};

template <class XF, class YF>
void blocks_list::apply_packed(int b, bool f1_is_U, int op1, int op2, cplx alpha, int mode, int f2_row0, int f2_rows,
                               XF &&X, YF &&Y, ZColVector &scratch) const {
  const pack_t &P = packs_[b];
  const bool f1_first = (f1_is_U == P.u_by_first);
  const int ng1 = f1_first ? size1_ : size2_, ng2 = f1_first ? size2_ : size1_;
  // the operand views (on the stack for up to 16 orbitals)
  zview xs[16];
  zmview ys[16];
  std::vector<zview> xh;
  std::vector<zmview> yh;
  if(ng1 > 16) xh.resize(ng1);
  if(ng2 > 16) yh.resize(ng2);
  zview *xv = ng1 > 16 ? xh.data() : xs;
  zmview *yv = ng2 > 16 ? yh.data() : ys;
  for(int g = 0; g < ng1; g++) xv[g] = X(g);
  for(int h = 0; h < ng2; h++) yv[h] = Y(h);
  apply_packed_impl_(b, f1_is_U, op1, op2, alpha, mode, f2_row0, f2_rows, xv, yv, scratch);
}

/**
 * @class ret_blocks
 * @brief Stores two-time retarded contour objects compressed with HODLR structure (one triangle stored).
 *
 * The ret_blocks class manages compressed storage and direct access for retarded Green's functions and related objects on the Keldysh contour. Stores both compressed blocks and directly stored triangular regions at the diagonal.
 */
class ret_blocks{
  public:

    /** @brief Default constructor. Initializes an empty ret_blocks object. */
    ret_blocks();
    /**
     * @brief Constructs a ret_blocks object with specified parameters.
     * @param nbox Number of block boxes.
     * @param ndir Number of directly stored values.
     * @param nrows Vector of row dimensions for each block.
     * @param ncols Vector of column dimensions for each block.
     * @param svdtol SVD truncation tolerance.
     * @param size1 Column dimension in orbital space.
     * @param size2 Row dimension in orbital space.
     */
    ret_blocks(int nbox,int ndir,std::vector<int> &nrows,std::vector<int> &ncols,double svdtol,int size1,int size2);

    /** @brief Returns the number of directly stored values. */
    int ndir(void) const {return ndir_;};

    /**
     * @brief Retrieves the value of the compressed block and stores it in matrix M.
     * @param i Block row index.  - this is a real-time argument but it is measured from the edge of the block
     * @param j Block column index.  - this is a real-time argument but it is measured from the edge of the block
     * @param b Block box index.
     * @param M Output matrix.
     */
    void get_compress(int i,int j, int b,ZMatrix &M);
    /**
     * @brief Retrieves the value of the compressed block and stores it in array M.
     * @param i Block row index.  - this is a real-time argument but it is measured from the edge of the block
     * @param j Block column index.  - this is a real-time argument but it is measured from the edge of the block
     * @param b Block box index.
     * @param M Output array.
     */
    void get_compress(int i,int j, int b,cplx *M);
    /** @brief Returns reference to the underlying blocks_list data. */
    blocks_list &data(void) {return data_;};
    /** @brief Returns pointer to directly stored column data. - t is the continuous time index (not t')*/
    std::complex<double> * dirtricol(void) {return dirtricol_.data();};

    /**
     * @brief Sets the directly stored column data for index i using matrix M.
     * @param i Column index.
     * @param M Input matrix data.
     */
    void set_direct_col(int i, ZMatrix &M);
    /**
     * @brief Retrieves the directly stored column data for index i into matrix M.
     * @param i Column index.
     * @param M Output matrix data.
     */
    void get_direct_col(int i, ZMatrix &M);
    /**
     * @brief Retrieves the directly stored column data for index i into array M.
     * @param i Column index.
     * @param M Output array data.
     */
    void get_direct_col(int i, cplx *M);


  private:
    blocks_list data_;              /**< Set of blocks for compressed storage. */
    std::vector<std::complex<double>> dirtricol_;  /**< Directly stored column data. */
    int ndir_;                         /**< Number of directly stored values. */
};

/**
 * @class les_blocks
 * @brief Stores two-time lesser contour objects compressed with HODLR structure and hermitian symmetry.
 *
 * The les_blocks class manages compressed storage and access for lesser Green's functions and related objects on the Keldysh contour.
 */
class les_blocks{
  public:

    /** @brief Default constructor. Initializes an empty les_blocks object. */
    les_blocks();
    /**
     * @brief Constructs a les_blocks object with specified parameters.
     * @param nbox Number of block boxes.
     * @param nrows Vector of row dimensions for each block.
     * @param ncols Vector of column dimensions for each block.
     * @param svdtol SVD truncation tolerance.
     * @param size1 Column dimension in orbital space.
     * @param size2 Row dimension in orbital space.
     */
    les_blocks(int nbox,std::vector<int> &nrows,std::vector<int> &ncols,double svdtol,int size1,int size2);

    /**
     * @brief Retrieves the value of the compressed block and stores it in matrix M.
     * @param t1 First time index.  - this is a real-time argument but it is measured from the edge of the block
     * @param t2 Second time index.  - this is a real-time argument but it is measured from the edge of the block
     * @param b Block box index.
     * @param M Output matrix.
     */
    void get_compress(int t1,int t2,int b,ZMatrix &M);
    /**
     * @brief Retrieves the value of the compressed block and stores it in array M.
     * @param t1 First time index.  - this is a real-time argument but it is measured from the edge of the block
     * @param t2 Second time index.  - this is a real-time argument but it is measured from the edge of the block
     * @param b Block box index.
     * @param M Output array.
     */
    void get_compress(int t1,int t2,int b, cplx *M);
    /** @brief Returns reference to the underlying blocks_list data. */
    blocks_list &data(void) {return data_;};


  private:
    blocks_list data_; /**< Set of blocks for compressed storage. */
};

/**
 * @class tv_blocks
 * @brief Stores the mixed contour component G^tv(t, tau_n) (dense, nt x r x size1 x size2; not compressed).
 *
 * The tv_blocks class holds the mixed component for every time slice t = 0..nt-1 (zero-initialised), not only the window.
 */
class tv_blocks{
  public:

    /** @brief Default constructor. Initializes an empty tv_blocks object. */
    tv_blocks();
    /**
     * @brief Constructs a tv_blocks object with specified parameters.
     * @param size1 Column dimension in orbital space.
     * @param size2 Row dimension in orbital space.
     * @param nt Number of time slices.
     * @param ntau Number of tau slices.
     * @param svdtol SVD truncation tolerance.
     */
    tv_blocks(int size1,int size2,int nt,int ntau,double svdtol);

    /** @brief Returns pointer to the data array. */
    cplx* data(void) { return data_.data(); };

    /** @brief Returns reference to the data vector. */
    std::vector<cplx> &data_vector(void) { return data_; }

  private:
    std::vector<cplx> data_; /**< Data array for mixed contour objects - stored in (t \tau i j) order (the orbital-
                                  transposed copy tv_trans was removed in WP6c, ISSUES H27; readers contract on data_) */
};


}  // namespace
