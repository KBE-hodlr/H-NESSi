#include <vector>
#include <iostream>
#include <string>

#include "h_nessi/herm_matrix_hodlr.hpp"
#include "h_nessi/checks.hpp"

namespace h_nessi {

// WP-H step 3: the deferred form of a block that is being built is checkpointed as well (datasets deferred_Uf,
// deferred_Qu, deferred_V0, deferred_Qv next to the explicit U, S, V), so that a restart continues bitwise like the
// uninterrupted run. Files without these datasets (all pre-WP-H files) give explicit blocks.
// Returns the payload bytes written (for the flush interval of the block loops, P4a).
std::size_t herm_matrix_hodlr::write_deferred_(h5e::File &out, const std::string &prelabel, const block &B) {
  if(!B.deferred()) return 0;
  ZMatrix Uf(B.Uf_()), Qu(B.Qu()), V0(B.V0_()), Qv(B.Qv());
  detail::h5dump(out, prelabel + "deferred_Uf", Uf);
  detail::h5dump(out, prelabel + "deferred_Qu", Qu);
  detail::h5dump(out, prelabel + "deferred_V0", V0);
  detail::h5dump(out, prelabel + "deferred_Qv", Qv);
  return sizeof(cplx) * (std::size_t)(Uf.size() + Qu.size() + V0.size() + Qv.size());
}

void herm_matrix_hodlr::read_deferred_(h5e::File &in, const std::string &prelabel, block &B, const char *where) {
  if(!in.exist(prelabel + "deferred_Qu")) return;
  ZMatrix Uf = in.getDataSet(prelabel + "deferred_Uf").read<ZMatrix>();
  ZMatrix Qu = in.getDataSet(prelabel + "deferred_Qu").read<ZMatrix>();
  ZMatrix V0 = in.getDataSet(prelabel + "deferred_V0").read<ZMatrix>();
  ZMatrix Qv = in.getDataSet(prelabel + "deferred_Qv").read<ZMatrix>();
  const int r = B.epsrank(), m = B.urows();
  HNESSI_REQUIRE(Qu.cols() == r && Qv.cols() == r && Qu.rows() >= Uf.cols() && Uf.rows() + Qu.rows() - Uf.cols() == m &&
                 Qv.rows() == V0.cols() && V0.rows() == B.cols(), where, HNESSI_KV(prelabel), HNESSI_KV(r), HNESSI_KV(m),
                 HNESSI_KV(Uf.rows()), HNESSI_KV(Uf.cols()), HNESSI_KV(Qu.rows()), HNESSI_KV(Qu.cols()),
                 HNESSI_KV(V0.rows()), HNESSI_KV(V0.cols()), HNESSI_KV(Qv.rows()), HNESSI_KV(Qv.cols()),
                 detail::note{"inconsistent deferred TSVD data (WP-H)"});
  B.set_deferred_(Uf, Qu, V0, Qv);
}

namespace {
// One block of the ret/les block lists (datasets epsrank, rows, cols, U, V, S under prelabel); returns the payload
// bytes written (for the flush interval of the block loops, P4a).
std::size_t write_block_(h5e::File &out, const std::string &prelabel, const block &B) {
  const ZMatrix U = B.U_explicit(), V = B.V_explicit();
  detail::h5dump(out, prelabel + "epsrank", B.epsrank());
  detail::h5dump(out, prelabel + "rows", B.rows());
  detail::h5dump(out, prelabel + "cols", B.cols());
  detail::h5dump(out, prelabel + "U", U);
  detail::h5dump(out, prelabel + "V", V);
  detail::h5dump(out, prelabel + "S", B.S());
  return sizeof(cplx) * (std::size_t)(U.size() + V.size()) + sizeof(double) * (std::size_t)B.S().size() + 3 * sizeof(int);
}

// P4a: the block loops flush the file after about this much block payload (at block boundaries), so that the dirty
// metadata stays well below HDF5's default metadata cache and is written in few large writes.
constexpr std::size_t block_flush_bytes = std::size_t(1) << 20;

// HM-C11 (tier 2): a checkpoint dataset must have the size implied by the stored geometry
void require_dataset_size(const char *where, const std::string &name, long long got, long long expected) {
  HNESSI_REQUIRE(got == expected, where, HNESSI_KV(name), HNESSI_KV(got), HNESSI_KV(expected),
                 detail::note{"the checkpoint dataset does not match the stored geometry (corrupt or foreign file)"});
}
}  // namespace

int herm_matrix_hodlr::require_checkpoint_(h5e::File &in, const std::string &label, const char *where) {
  const char *what = "not a checkpoint written by herm_matrix_hodlr::write_checkpoint_hdf5 under this label";
  detail::h5_require(in, where, label,
                     {"nt", "r", "nlvl", "svdtol", "size1", "size2", "sig", "k", "tstpmk", "built_blocks", "can_extrap",
                      "mat", "GMConvTensMatrix", "curr_timestep_ret", "curr_timestep_les", "blklen", "ret/dirtricol",
                      "ret/ret_corr_below_tri", "ret_left_edge", "les_dir_square", "les_left_edge", "tv"},
                     what);
  const int built = in.getDataSet(h5_join({label, "built_blocks"})).read<int>();
  const int s1 = in.getDataSet(h5_join({label, "size1"})).read<int>();
  const int s2 = in.getDataSet(h5_join({label, "size2"})).read<int>();
  std::vector<std::string> blocks;
  for(int b = 0; b < built; b++)
    for(int i = 0; i < s1; i++)
      for(int j = 0; j < s2; j++)
        for(const char *c : {"ret", "les"})
          for(const char *d : {"epsrank", "U", "V", "S"})
            blocks.push_back(std::string(c) + "/" + std::to_string(b) + "_" + std::to_string(i) + "_" +
                             std::to_string(j) + "/" + d);
  detail::h5_require(in, where, label, blocks, what);
  return in.getDataSet(h5_join({label, "r"})).read<int>();
}

herm_matrix_hodlr::herm_matrix_hodlr(h5e::File &in, std::string label) :
  // every dataset read below must exist (a precondition_error naming it instead of a HighFive exception)
  r_(require_checkpoint_(in, label, "herm_matrix_hodlr::herm_matrix_hodlr(h5e::File&,label)"))
{
  nt_ = in.getDataSet(h5_join({label, "nt"})).read<int>();
  nlvl_ = in.getDataSet(h5_join({label, "nlvl"})).read<int>();
  svdtol_ = in.getDataSet(h5_join({label, "svdtol"})).read<double>();
  size1_ = in.getDataSet(h5_join({label, "size1"})).read<int>();
  size2_ = in.getDataSet(h5_join({label, "size2"})).read<int>();
  ntau_ = in.getDataSet(h5_join({label, "r"})).read<int>();
  sig_ = in.getDataSet(h5_join({label, "sig"})).read<int>();
  k_ = in.getDataSet(h5_join({label, "k"})).read<int>();
  tstpmk_ = in.getDataSet(h5_join({label, "tstpmk"})).read<int>();
  built_blocks_ = in.getDataSet(h5_join({label, "built_blocks"})).read<int>();
  can_extrap_ = in.getDataSet(h5_join({label, "can_extrap"})).read<bool>();
  // WP-H: TSVD safety factor (optional dataset; files written before WP-H have none and used the one-threshold
  // algorithm, i.e. svddelta = 1)
  svddelta_ = 1.0;
  if(in.exist(h5_join({label, "svddelta"}))) svddelta_ = in.getDataSet(h5_join({label, "svddelta"})).read<double>();
  read_tol_history_(in, label);   // resize with a tolerance override (optional datasets)
  // HM-C11 (scalar part, tier 2): the stored geometry must be one the constructor accepts
  check_geometry_("herm_matrix_hodlr::herm_matrix_hodlr(h5e::File&,label)", nt_, r_, nlvl_, svdtol_, size1_, size2_,
                  sig_, k_, svddelta_);
  const char *where = "herm_matrix_hodlr::herm_matrix_hodlr(h5e::File&,label)";
  HNESSI_REQUIRE(0 <= tstpmk_ && tstpmk_ <= nt_, where, HNESSI_KV(tstpmk_), HNESSI_KV(nt_));
  const long long es = (long long)size1_ * size2_;

  mat_.resize(r_ * size1_ * size2_);
  {
    DMatrix m = in.getDataSet(h5_join({label, "mat"})).read<DMatrix>();
    HNESSI_REQUIRE(m.rows() == r_ && m.cols() == es, where, HNESSI_KV(m.rows()), HNESSI_KV(m.cols()), HNESSI_KV(r_),
                   HNESSI_KV(es), detail::note{"dataset mat must be r x size1*size2"});
    DMatrixMap(mat_.data(), r_, size1_*size2_) = m;
  }
  GMConvTensMatrix_ = in.getDataSet(h5_join({label, "GMConvTensMatrix"})).read<DMatrix>();
  require_dataset_size(where, "GMConvTensMatrix", GMConvTensMatrix_.size(), (long long)r_ * r_ * es);

  // Checkpoints without format_version (or older than 2) were written before the bosonic sign fix of
  // initGMConvTensor: for bosons the stored GMConvTensMatrix has the wrong sign.
  int format_version = 1;
  if(in.exist(h5_join({label, "format_version"}))) {
    format_version = in.getDataSet(h5_join({label, "format_version"})).read<int>();
  }
  // HM-C11: versions 1..checkpoint_format_version are readable (3: no tv_trans dataset; older files carry one, which
  // is ignored since WP6c, ISSUES H27)
  HNESSI_REQUIRE(1 <= format_version && format_version <= checkpoint_format_version, where, HNESSI_KV(format_version),
                 HNESSI_KV(checkpoint_format_version),
                 detail::note{"unknown checkpoint format (written by a newer H-NESSi?)"});
  if(format_version < 2 && sig_ == 1) {
    std::cerr << "h_nessi warning: bosonic checkpoint '" << label << "' has format_version " << format_version
              << " < 2. Its GMConvTensMatrix was written before the bosonic-sign fix and is wrong;"
              << " rebuild it with initGMConvTensor(dlr) before time stepping." << std::endl;
  }
  // ST-2: the stored tensor is accepted for the stored G^M unless it is a pre-v2 bosonic tensor (wrong sign) or the
  // writer recorded it as not built for its G^M (gmconv_valid = 0, written since WP6); the solvers refuse an invalid
  // tensor until initGMConvTensor is called.
  bool stored_valid = true;
  if(in.exist(h5_join({label, "gmconv_valid"}))) {
    stored_valid = in.getDataSet(h5_join({label, "gmconv_valid"})).read<int>() != 0;
  }
  gmconv_valid_ = stored_valid && !(format_version < 2 && sig_ == 1);
  gmconv_hash_ = mat_hash();

  curr_timestep_ret_ = in.getDataSet(h5_join({label, "curr_timestep_ret"})).read<std::vector<cplx>>();
  curr_timestep_les_ = in.getDataSet(h5_join({label, "curr_timestep_les"})).read<std::vector<cplx>>();
  require_dataset_size(where, "curr_timestep_ret", curr_timestep_ret_.size(), (long long)(k_+1) * (nt_+1) * es);
  require_dataset_size(where, "curr_timestep_les", curr_timestep_les_.size(), (long long)(k_+1) * (nt_+1) * es);

  init_shape(nt_,nlvl_);
  // init_shape sized every direct store from the geometry: the datasets read below must have the same sizes
  const long long len_les_dir = les_dir_square_.size(), len_edge = les_left_edge_.size(),
                  len_corr = ret_corr_below_tri_.size();
  blklen_ = in.getDataSet(h5_join({label, "blklen"})).read<std::vector<int>>();
  require_dataset_size(where, "blklen", blklen_.size(), nbox_);
  HNESSI_REQUIRE(0 <= built_blocks_ && built_blocks_ <= nbox_, where, HNESSI_KV(built_blocks_), HNESSI_KV(nbox_));
  for(int b = 0; b < nbox_; b++)
    HNESSI_REQUIRE(0 <= blklen_[b] && blklen_[b] <= blkr2_[b]-blkr1_[b]+1 && (b < built_blocks_ || blklen_[b] == 0),
                   where, HNESSI_KV(b), HNESSI_KV(blklen_[b]), HNESSI_KV(built_blocks_));

  std::vector<int> nrows(nbox_),ncols(nbox_);
  for(int i=0;i<nbox_;i++){
    nrows[i]=blkr2_[i]-blkr1_[i]+1;
    ncols[i]=blkc2_[i]-blkc1_[i]+1;
  }

  // real time
  ret_=ret_blocks(nbox_,ndir_,nrows,ncols,svdtol_,size1_,size2_);
  les_=les_blocks(nbox_,nrows,ncols,svdtol_,size1_,size2_);
  tv_ =tv_blocks(size1_, size2_, nt_, r_, svdtol_);

  // Retarded block data
  for(int b = 0; b < built_blocks_; b++) {
    for(int i = 0; i < size1_; i++) {
      for(int j = 0; j < size2_; j++) {
        std::string prelabel = h5_join({label, "ret", std::to_string(b)+"_"+std::to_string(i)+"_"+std::to_string(j)}) + "/";
        int epsrank = in.getDataSet(prelabel + "epsrank").read<int>();
        block &B = ret_.data().blocks()[b][i][j];
        B.set_epsrank(epsrank);
        B.set_U(in.getDataSet(prelabel + "U").read<ZMatrix>());
        B.set_V(in.getDataSet(prelabel + "V").read<ZMatrix>());
        auto a = in.getDataSet(prelabel + "S").read<std::vector<double>>();
        // HM-C11 per block: 0 <= epsrank <= min(rows built, cols), U is rows x epsrank, V is cols x epsrank
        HNESSI_REQUIRE(0 <= epsrank && epsrank <= std::min(blklen_[b], B.cols()) && B.U().rows() == blklen_[b] &&
                       B.U().cols() == epsrank && B.V().rows() == B.cols() && B.V().cols() == epsrank &&
                       (long long)a.size() >= epsrank, where, HNESSI_KV(prelabel), HNESSI_KV(epsrank),
                       HNESSI_KV(blklen_[b]), HNESSI_KV(B.cols()), HNESSI_KV(B.U().rows()), HNESSI_KV(B.U().cols()),
                       HNESSI_KV(B.V().rows()), HNESSI_KV(B.V().cols()), HNESSI_KV(a.size()));
        B.S() = Eigen::Map<Eigen::VectorXd>(a.data(), epsrank);
        read_deferred_(in, prelabel, B, where);   // WP-H step 3: a block being built continues in its deferred form
      }
    }
  }

  // Retarded diagonal data
  {
    ZMatrix d = in.getDataSet(h5_join({label, "ret", "dirtricol"})).read<ZMatrix>();
    require_dataset_size(where, "ret/dirtricol", d.size(), (long long)ndir_ * es);
    ZMatrixMap(ret_.dirtricol(), ndir_*size1_*size2_, 1) = ZMatrixMap(d.data(), ndir_*size1_*size2_, 1);
  }

  // Lesser diagonal data
  ret_corr_below_tri_ = in.getDataSet(h5_join({label, "ret", "ret_corr_below_tri"})).read<std::vector<cplx>>();
  require_dataset_size(where, "ret/ret_corr_below_tri", ret_corr_below_tri_.size(), len_corr);

  // Retarded data on left edge
  ret_left_edge_ = in.getDataSet(h5_join({label, "ret_left_edge"})).read<std::vector<cplx>>();
  require_dataset_size(where, "ret_left_edge", ret_left_edge_.size(), len_edge);

  // Lesser block data
  for(int b = 0; b < built_blocks_; b++) {
    for(int i = 0; i < size1_; i++) {
      for(int j = 0; j < size2_; j++) {
        std::string prelabel = h5_join({label, "les", std::to_string(b)+"_"+std::to_string(i)+"_"+std::to_string(j)}) + "/";
        int epsrank = in.getDataSet(prelabel + "epsrank").read<int>();
        block &B = les_.data().blocks()[b][i][j];
        B.set_epsrank(epsrank);
        B.set_U(in.getDataSet(prelabel + "U").read<ZMatrix>());
        B.set_V(in.getDataSet(prelabel + "V").read<ZMatrix>());
        auto a = in.getDataSet(prelabel + "S").read<std::vector<double>>();
        // HM-C11 per block: 0 <= epsrank <= min(rows built, cols), U is rows x epsrank, V is cols x epsrank
        HNESSI_REQUIRE(0 <= epsrank && epsrank <= std::min(blklen_[b], B.cols()) && B.U().rows() == blklen_[b] &&
                       B.U().cols() == epsrank && B.V().rows() == B.cols() && B.V().cols() == epsrank &&
                       (long long)a.size() >= epsrank, where, HNESSI_KV(prelabel), HNESSI_KV(epsrank),
                       HNESSI_KV(blklen_[b]), HNESSI_KV(B.cols()), HNESSI_KV(B.U().rows()), HNESSI_KV(B.U().cols()),
                       HNESSI_KV(B.V().rows()), HNESSI_KV(B.V().cols()), HNESSI_KV(a.size()));
        B.S() = Eigen::Map<Eigen::VectorXd>(a.data(), epsrank);
        read_deferred_(in, prelabel, B, where);   // WP-H step 3: a block being built continues in its deferred form
      }
    }
  }

  // WP-H: accumulated truncation errors of the blocks (optional datasets ret_trunc_err2 / les_trunc_err2, flat index
  // b*size1*size2 + i*size2 + j over all nbox blocks; missing in files written before WP-H: the estimates restart at 0)
  for(int c = 0; c < 2; c++) {
    const std::string name = c == 0 ? "ret_trunc_err2" : "les_trunc_err2";
    if(!in.exist(h5_join({label, name}))) continue;
    std::vector<double> e2 = in.getDataSet(h5_join({label, name})).read<std::vector<double>>();
    require_dataset_size(where, name.c_str(), e2.size(), (long long)nbox_ * es);
    for(int b = 0; b < nbox_; b++)
      for(int i = 0; i < size1_; i++)
        for(int j = 0; j < size2_; j++)
          (c == 0 ? ret_.data() : les_.data()).blocks()[b][i][j].set_trunc_err2(e2[(b*size1_ + i)*size2_ + j]);
  }

  // WP-H step 4: complete blocks are packed as in update_blocks
  for(int b = 0; b < built_blocks_; b++) {
    if(blklen_[b] == blkr2_[b]-blkr1_[b]+1) {
      ret_.data().pack(b, true);
      les_.data().pack(b, false);
    }
  }

  // Lesser diagonal data
  les_dir_square_ = in.getDataSet(h5_join({label, "les_dir_square"})).read<std::vector<cplx>>();
  require_dataset_size(where, "les_dir_square", les_dir_square_.size(), len_les_dir);

  // Lesser data on left edge
  les_left_edge_ = in.getDataSet(h5_join({label, "les_left_edge"})).read<std::vector<cplx>>();
  require_dataset_size(where, "les_left_edge", les_left_edge_.size(), len_edge);

  // TV data
  // (format_version <= 2 files also hold the orbital-transposed copy "tv_trans"; it is not read: WP6c, ISSUES H27)
  tv_.data_vector() = in.getDataSet(h5_join({label, "tv"})).read<std::vector<cplx>>();
  require_dataset_size(where, "tv", tv_.data_vector().size(), (long long)nt_ * r_ * es);

  // timing
  try {
    timing = in.getDataSet(h5_join({label, "timing"})).read<DMatrix>();
  }
  catch (const HighFive::DataSetException& e) {
    timing = DMatrix::Zero(nt_, 22);   // BUGS B9: was uninitialised
  }
  HNESSI_REQUIRE(timing.rows() == nt_ && timing.cols() == 22, where, HNESSI_KV(timing.rows()), HNESSI_KV(timing.cols()),
                 HNESSI_KV(nt_));
}

void herm_matrix_hodlr::write_checkpoint_hdf5(h5e::File &out, std::string label) {
  // checkpoint format version (2: GMConvTensMatrix built with the xi factor, bosonic sign fix; 3: no tv_trans)
  detail::h5dump(out, h5_join({label, "format_version"}), checkpoint_format_version);

  // scalar parameters
  detail::h5dump(out, h5_join({label, "nt"}), nt_);
  detail::h5dump(out, h5_join({label, "r"}), r_);
  detail::h5dump(out, h5_join({label, "nlvl"}), nlvl_);
  detail::h5dump(out, h5_join({label, "svdtol"}), svdtol_);
  detail::h5dump(out, h5_join({label, "svddelta"}), svddelta_);   // WP-H (optional on read: missing = 1)
  write_tol_history_(out, label);   // resize with a tolerance override (only if set)
  detail::h5dump(out, h5_join({label, "size1"}), size1_);
  detail::h5dump(out, h5_join({label, "size2"}), size2_);
  detail::h5dump(out, h5_join({label, "sig"}), sig_);
  detail::h5dump(out, h5_join({label, "k"}), k_);
  detail::h5dump(out, h5_join({label, "tstpmk"}), tstpmk_);
  detail::h5dump(out, h5_join({label, "built_blocks"}), built_blocks_);
  detail::h5dump(out, h5_join({label, "can_extrap"}), can_extrap_);

  // Matsubara data
  detail::h5dump(out, h5_join({label, "mat"}), DMatrixMap(mat_.data(), r_, size1_*size2_));
  detail::h5dump(out, h5_join({label, "GMConvTensMatrix"}), GMConvTensMatrix_);
  detail::h5dump(out, h5_join({label, "gmconv_valid"}), int(gmconv_current() ? 1 : 0));

  // Current timestep data
  detail::h5dump(out, h5_join({label, "curr_timestep_ret"}), curr_timestep_ret_);
  detail::h5dump(out, h5_join({label, "curr_timestep_les"}), curr_timestep_les_);

  // Number of rows each block has built
  detail::h5dump(out, h5_join({label, "blklen"}), blklen_);

  // Retarded block data
  detail::h5_flush_every fl{out, block_flush_bytes};   // P4a
  for(int b = 0; b < built_blocks_; b++) {
    for(int i = 0; i < size1_; i++) {
      for(int j = 0; j < size2_; j++) {
        std::string prelabel = h5_join({label, "ret", std::to_string(b)+"_"+std::to_string(i)+"_"+std::to_string(j)}) + "/";
        const block &B = ret_.data().blocks()[b][i][j];
        std::size_t nbytes = write_block_(out, prelabel, B);
        nbytes += write_deferred_(out, prelabel, B);   // WP-H step 3 (blocks being built only)
        fl.add(nbytes);   // P4a: flush every ~1 MiB of block payload, at block boundaries
      }
    }
  }
  
  // Retarded diagonal data
  detail::h5dump(out, h5_join({label, "ret", "dirtricol"}), ZMatrixMap(ret_.dirtricol(), ndir_*size1_*size2_, 1));

  // Retarded data k below diagonal
  detail::h5dump(out, h5_join({label, "ret", "ret_corr_below_tri"}), ret_corr_below_tri_);

  // Retarded data on left edge
  detail::h5dump(out, h5_join({label, "ret_left_edge"}), ret_left_edge_);

  // Les block data
  for(int b = 0; b < built_blocks_; b++) {
    for(int i = 0; i < size1_; i++) {
      for(int j = 0; j < size2_; j++) {
        std::string prelabel = h5_join({label, "les", std::to_string(b)+"_"+std::to_string(i)+"_"+std::to_string(j)}) + "/";
        const block &B = les_.data().blocks()[b][i][j];
        std::size_t nbytes = write_block_(out, prelabel, B);
        nbytes += write_deferred_(out, prelabel, B);   // WP-H step 3 (blocks being built only)
        fl.add(nbytes);   // P4a: flush every ~1 MiB of block payload, at block boundaries
      }
    }
  }

  // WP-H: accumulated truncation errors of all blocks (flat b*size1*size2 + i*size2 + j)
  for(int c = 0; c < 2; c++) {
    std::vector<double> e2((size_t)nbox_ * size1_ * size2_);
    for(int b = 0; b < nbox_; b++)
      for(int i = 0; i < size1_; i++)
        for(int j = 0; j < size2_; j++)
          e2[(b*size1_ + i)*size2_ + j] = (c == 0 ? ret_.data() : les_.data()).blocks()[b][i][j].trunc_err2();
    detail::h5dump(out, h5_join({label, c == 0 ? "ret_trunc_err2" : "les_trunc_err2"}), e2);
  }

  // Lesser diagonal data
  detail::h5dump(out, h5_join({label, "les_dir_square"}), les_dir_square_);

  // Lesser data on left edge
  detail::h5dump(out, h5_join({label, "les_left_edge"}), les_left_edge_);

  // TV data
  detail::h5dump(out, h5_join({label, "tv"}), tv_.data_vector());

  // timing
  detail::h5dump(out, h5_join({label, "timing"}), timing);
  out.flush();   // P4a: the object is on disk when the writer returns (as with H5Easy's per-dataset flush before)
}

void herm_matrix_hodlr::write_to_hdf5(h5e::File &out, std::string label, std::string geometry_label) {
  // HM-W2 (Q-8: warning): rows >= tstpmk are still in the circular buffers and are not written by this function
  if(tstpmk_ != nt_) {
    detail::warn("h_nessi::herm_matrix_hodlr::write_to_hdf5('" + label + "'): tstpmk=" + std::to_string(tstpmk_) +
                 " < nt=" + std::to_string(nt_) + ": the final k+1 update_blocks calls have not been made, rows >= " +
                 std::to_string(tstpmk_) + " are missing from the compressed output");
  }
  // HM-W3 (tier 2): an existing geometry group must describe this geometry (the readers use it for every object
  // written with this geometry_label)
  if (out.exist(h5_join({"geometry", geometry_label, "blkr1"}))) {
    std::vector<int> b1 = out.getDataSet(h5_join({"geometry", geometry_label, "blkr1"})).read<std::vector<int>>();
    HNESSI_REQUIRE(b1 == blkr1_, "herm_matrix_hodlr::write_to_hdf5", HNESSI_KV(geometry_label), HNESSI_KV(b1.size()),
                   HNESSI_KV(nbox_), detail::note{"geometry/<geometry_label> already holds a different geometry (other "
                                                  "nt or nlvl): pass a different geometry_label"});
  }
  detail::h5dump(out, h5_join({label, "nt"}), nt_);
  detail::h5dump(out, h5_join({label, "r"}), r_);
  detail::h5dump(out, h5_join({label, "size1"}), size1_);
  detail::h5dump(out, h5_join({label, "size2"}), size2_);
  detail::h5dump(out, h5_join({label, "ndir"}), ndir_);
  detail::h5dump(out, h5_join({label, "nbox"}), nbox_);
  detail::h5dump(out, h5_join({label, "nlvl"}), nlvl_);
  detail::h5dump(out, h5_join({label, "maxdir"}), maxdir_);
  detail::h5dump(out, h5_join({label, "k"}), k_);
  detail::h5dump(out, h5_join({label, "tstpmk"}), tstpmk_);
  detail::h5dump(out, h5_join({label, "built_blocks"}), built_blocks_);
  // resize work: the parameters read_output_hdf5 / from_output_resized need (optional on read; older outputs lack them)
  detail::h5dump(out, h5_join({label, "sig"}), sig_);
  detail::h5dump(out, h5_join({label, "svdtol"}), svdtol_);
  detail::h5dump(out, h5_join({label, "svddelta"}), svddelta_);
  write_tol_history_(out, label);

  if (!out.exist(  h5_join({"geometry", geometry_label, "blkr1"}))) {
    detail::h5dump(out, h5_join({"geometry", geometry_label, "blkr1"}), blkr1_,h5e::DumpMode::Overwrite);
    detail::h5dump(out, h5_join({"geometry", geometry_label, "blkr2"}), blkr2_,h5e::DumpMode::Overwrite);
    detail::h5dump(out, h5_join({"geometry", geometry_label, "blkc1"}), blkc1_,h5e::DumpMode::Overwrite);
    detail::h5dump(out, h5_join({"geometry", geometry_label, "blkc2"}), blkc2_,h5e::DumpMode::Overwrite);
    detail::h5dump(out, h5_join({"geometry", geometry_label, "blklevel"}), blklevel_,h5e::DumpMode::Overwrite);
    detail::h5dump(out, h5_join({"geometry", geometry_label, "blkdirheight"}), blkdirheight_,h5e::DumpMode::Overwrite);
    detail::h5dump(out, h5_join({"geometry", geometry_label, "blkndirstart"}), blkndirstart_,h5e::DumpMode::Overwrite);
    detail::h5dump(out, h5_join({"geometry", geometry_label, "c1_dir"}), c1_dir_,h5e::DumpMode::Overwrite);
    detail::h5dump(out, h5_join({"geometry", geometry_label, "r2_dir"}), r2_dir_,h5e::DumpMode::Overwrite);
    detail::h5dump(out, h5_join({"geometry", geometry_label, "ntri"}), ntri_,h5e::DumpMode::Overwrite);
    detail::h5dump(out, h5_join({"geometry", geometry_label, "blklen"}), blklen_,h5e::DumpMode::Overwrite);
  }

  write_mat_to_hdf5(out, label);

  detail::h5_flush_every fl{out, block_flush_bytes};   // P4a
  for(int b = 0; b < nbox_; b++) {
    for(int i = 0; i < size1_; i++) {
      for(int j = 0; j < size2_; j++) {
        std::string prelabel = h5_join({label, "ret", std::to_string(b)+"_"+std::to_string(i)+"_"+std::to_string(j)}) + "/";
        const block &B = ret_.data().blocks()[b][i][j];
        fl.add(write_block_(out, prelabel, B));   // P4a: flush every ~1 MiB of block payload, at block boundaries
      }
    }
  }

  for(int b = 0; b < nbox_; b++) {
    for(int i = 0; i < size1_; i++) {
      for(int j = 0; j < size2_; j++) {
        std::string prelabel = h5_join({label, "les", std::to_string(b)+"_"+std::to_string(i)+"_"+std::to_string(j)}) + "/";
        const block &B = les_.data().blocks()[b][i][j];
        fl.add(write_block_(out, prelabel, B));   // P4a: flush every ~1 MiB of block payload, at block boundaries
      }
    }
  }

  // les_dir data is stored as (i,j,t,t') but since each square along diagonal is not, in general, the same size
  // we can only print it out as (i,j,z)
  std::array<size_t, 3> les_dir_shape = {
    static_cast<size_t>(size1_),
    static_cast<size_t>(size2_),
    static_cast<size_t>(len_les_dir_square_)
  };
  auto dset_les = detail::h5create<cplx>(out, h5_join({label, "les", "dir"}), les_dir_shape);
  dset_les.write_raw(les_dir_square_.data());

  // ret_dir is (z,i,j), where z starts at diagonal and goes downwards
  std::array<size_t, 3> ret_dir_shape = {
    static_cast<size_t>(ndir_),
    static_cast<size_t>(size1_),
    static_cast<size_t>(size2_)
  };
  auto dset_ret = detail::h5create<cplx>(out, h5_join({label, "ret", "dirtricol"}), ret_dir_shape);
  dset_ret.write_raw(ret_.dirtricol());

  // TV data
  std::array<size_t, 4> shape = {
    static_cast<size_t>(nt_),
    static_cast<size_t>(r_),
    static_cast<size_t>(size1_),
    static_cast<size_t>(size2_)
  };
  auto dset = detail::h5create<cplx>(out, h5_join({label, "tv"}), shape);
  dset.write_raw(tv_.data_vector().data()); 

  // timing
  detail::h5dump(out, h5_join({label, "timing"}), timing);
  out.flush();   // P4a: the object is on disk when the writer returns (as with H5Easy's per-dataset flush before)
}

// HM-W4, HM-W5 (tier 2): writers that read every row 0..nt-1
#define HNESSI_REQUIRE_ALL_ROWS_(where)                                                                             \
  HNESSI_REQUIRE(tstpmk_ + k_ >= nt_ - 1, where, HNESSI_KV(tstpmk_), HNESSI_KV(k_), HNESSI_KV(nt_),                 \
                 detail::note{"all rows 0..nt-1 must be computed (tstp() >= nt-1)"})

void herm_matrix_hodlr::write_rho_to_hdf5(h5e::File &out, std::string label, dlr_info &dlr) {
  HNESSI_REQUIRE_ALL_ROWS_("herm_matrix_hodlr::write_rho_to_hdf5");
  check_dlr_("herm_matrix_hodlr::write_rho_to_hdf5", dlr);
  ZMatrix rho_t((nt_+1)*size1_*size2_, 1);
  ZMatrix rho(size1_, size2_);
  for(int i = -1; i < nt_; i++) {
    density_matrix(i, dlr, rho);
    ZMatrixMap(rho_t.data() + (i+1)*size1_*size2_, size1_, size2_) = rho;
  }
  std::array<size_t, 3> shape = {
    static_cast<size_t>(nt_+1),
    static_cast<size_t>(size1_),
    static_cast<size_t>(size2_)
  };
  auto dset = detail::h5create<cplx>(out, label, shape);
  dset.write_raw(rho_t.data());
}

void herm_matrix_hodlr::write_rank_to_hdf5(h5e::File &out, std::string label) {
  IColVector ranksR(nlvl_*size1_*size2_);
  IColVector ranksL(nlvl_*size1_*size2_);

  for(int b = 0, i = 0; b < nlvl_; i+=std::pow(2,b), b++) {
    for(int j = 0; j < size1_; j++) {
      for(int k = 0; k < size2_; k++) {
        ranksR(b*size1_*size2_ + j*size2_ + k) = ret_.data().blocks()[i][j][k].epsrank();
        ranksL(b*size1_*size2_ + j*size2_ + k) = les_.data().blocks()[i][j][k].epsrank();
      }
    }
  }

  std::array<size_t, 3> shape = {
    static_cast<size_t>(nlvl_),
    static_cast<size_t>(size1_),
    static_cast<size_t>(size2_)
  };
  auto dset = detail::h5create<int>(out, h5_join({label, "ranksR"}), shape);
  dset.write_raw(ranksR.data());
  dset = detail::h5create<int>(out, h5_join({label, "ranksL"}), shape);
  dset.write_raw(ranksL.data());
}

void herm_matrix_hodlr::write_mat_to_hdf5(h5e::File &out, std::string label) {
  std::array<size_t, 3> shape = {
    static_cast<size_t>(r_),
    static_cast<size_t>(size1_),
    static_cast<size_t>(size2_)
  };
  auto dset = detail::h5create<double>(out, h5_join({label, "mat"}), shape);
  dset.write_raw(mat_.data());
}

void herm_matrix_hodlr::write_curr_to_hdf5(h5e::File &out, std::string label) {
  detail::h5dump(out, h5_join({label, "curr_timestep_ret"}), curr_timestep_ret_);
  detail::h5dump(out, h5_join({label, "curr_timestep_les"}), curr_timestep_les_);
  out.flush();   // P4a (see write_checkpoint_hdf5)
}

void herm_matrix_hodlr::write_GR0_to_hdf5(h5e::File &out, std::string label) {
    HNESSI_REQUIRE_ALL_ROWS_("herm_matrix_hodlr::write_GR0_to_hdf5");
    ZMatrix GR_t(nt_*size1_*size1_, 1);
    for(int i = 0; i < nt_; i++) {
      get_ret(i, 0, GR_t.data() + i*size1_*size1_);
    }
    
  std::array<size_t, 3> shape = {
    static_cast<size_t>(nt_),
    static_cast<size_t>(size1_),
    static_cast<size_t>(size2_)
  };
  auto dset = detail::h5create<cplx>(out, h5_join({label, "R0"}), shape);
  dset.write_raw(GR_t.data());
}

void herm_matrix_hodlr::write_GL0_to_hdf5(h5e::File &out, std::string label) {
    HNESSI_REQUIRE_ALL_ROWS_("herm_matrix_hodlr::write_GL0_to_hdf5");
    ZMatrix GL_t(nt_*size1_*size1_, 1);
    for(int i = 0; i < nt_; i++) {
      get_les(0, i, GL_t.data() + i*size1_*size1_);
    }
    
  std::array<size_t, 3> shape = {
    static_cast<size_t>(nt_),
    static_cast<size_t>(size1_),
    static_cast<size_t>(size2_)
  };
  auto dset = detail::h5create<cplx>(out, h5_join({label, "L0"}), shape);
  dset.write_raw(GL_t.data());
}
} // namespace
