// Restart on a longer time grid: resize, from_checkpoint_resized, read_output_hdf5, from_output_resized (doc 12 §6.5).
#include <algorithm>
#include <cstdio>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "h_nessi/herm_matrix_hodlr.hpp"
#include "h_nessi/checks.hpp"

namespace h_nessi {

namespace {
// rows -> the compressed blocks that contain the row (at most nlvl per row), for an O(nlvl) lookup of (t, c)
std::vector<std::vector<int>> row_blocks(int nrows, int nbox, const std::vector<int> &r1, const std::vector<int> &r2) {
  std::vector<std::vector<int>> rb(nrows);
  for(int b = 0; b < nbox; b++)
    for(int t = r1[b]; t <= std::min(r2[b], nrows - 1); t++) rb[t].push_back(b);
  return rb;
}

// HighFive's exist() throws when an intermediate group is missing: treat that as "does not exist"
bool has_(h5e::File &in, const std::string &path) {
  try {
    return in.exist(path);
  } catch(const std::exception &) {
    return false;
  }
}
}  // namespace

void herm_matrix_hodlr::write_tol_history_(h5e::File &out, const std::string &label) const {
  if(svdtol_previous_ > 0) detail::h5dump(out, h5_join({label, "svdtol_previous"}), svdtol_previous_);
  if(svddelta_previous_ > 0) detail::h5dump(out, h5_join({label, "svddelta_previous"}), svddelta_previous_);
}

void herm_matrix_hodlr::read_tol_history_(h5e::File &in, const std::string &label) {
  if(has_(in, h5_join({label, "svdtol_previous"})))
    svdtol_previous_ = in.getDataSet(h5_join({label, "svdtol_previous"})).read<double>();
  if(has_(in, h5_join({label, "svddelta_previous"})))
    svddelta_previous_ = in.getDataSet(h5_join({label, "svddelta_previous"})).read<double>();
}

void herm_matrix_hodlr::copy_block_state_(const block &src, block &dst) {
  // the same steps as checkpoint write + read (write_block_/write_deferred_ and the checkpoint constructor), so that a
  // copied block continues bitwise like the source (tests/test_resize.cpp)
  const int r = src.epsrank();
  dst.set_epsrank(r);
  dst.set_U(src.U_explicit());
  dst.set_V(src.V_explicit());
  dst.S() = src.S().head(r);
  dst.set_trunc_err2(src.trunc_err2());
  if(src.deferred()) dst.set_deferred_(ZMatrix(src.Uf_()), ZMatrix(src.Qu()), ZMatrix(src.V0_()), ZMatrix(src.Qv()));
}

// Fill this freshly constructed object (geometry nt_, nlvl_; same r, svdtol, svddelta, sizes, sig, k as old) from old.
// keep_window: new tstpmk = old tstpmk, the window and can_extrap are copied. Otherwise the object is put into the
// state after time step tlast (tstpmk = tlast - k, window rows tlast-k..tlast, can_extrap false).
void herm_matrix_hodlr::rebuild_from_(herm_matrix_hodlr &old, bool keep_window, int tlast, resize_report &rep) {
  const int K = k_;
  const int es = size1_ * size2_;
  const int nao = size1_;
  const int tmk = keep_window ? old.tstpmk_ : tlast - K;   // new tstpmk: rows 0..tmk-1 are archived
  rep = resize_report();
  rep.window_kept = keep_window;
  rep.tlast = tlast;
  bool used_compressed = false, taller_copy = false, same_direct = true;

  // ---- Matsubara component and convolution tensor (independent of nt)
  mat_ = old.mat_;
  GMConvTensMatrix_ = old.GMConvTensMatrix_;
  gmconv_valid_ = old.gmconv_valid_;
  gmconv_hash_ = old.gmconv_hash_;

  // ---- tv rows (keep_window: every allocated row, as the source holds them; else the computed rows 0..tlast)
  {
    const int ntv = keep_window ? std::min(old.nt_, nt_) : tlast + 1;
    std::copy(old.tv_.data(), old.tv_.data() + (std::size_t)ntv * r_ * es, tv_.data());
  }

  // ---- old storage lookup
  const int oarch = std::min(old.tstpmk_, old.nt_);   // old rows 0..oarch-1 are archived
  const std::vector<std::vector<int>> orow = row_blocks(oarch, old.nbox_, old.blkr1_, old.blkr2_);
  // explicit factors of old blocks in the deferred form, built on first use (key: comp*nbox + b, comp 0 = ret)
  std::map<int, std::pair<std::vector<ZMatrix>, std::vector<ZMatrix>>> dcache;
  // value of old compressed block entry (row t, column c) of component comp (0: G^R(t,c), 1: G^<(c,t)) into out
  auto old_block_value = [&](int comp, int t, int c, cplx *out) {
    int b = -1;
    for(int bb : orow[t])
      if(old.blkc1_[bb] <= c && c <= old.blkc2_[bb]) { b = bb; break; }
    HNESSI_REQUIRE_STATE(b >= 0, "herm_matrix_hodlr::resize", HNESSI_KV(t), HNESSI_KV(c),
                         detail::note{"internal error: no old block holds (t, c)"});
    const int a = t - old.blkr1_[b], cc = c - old.blkc1_[b];
    auto &bl = (comp == 0 ? old.ret_.data() : old.les_.data()).blocks()[b];
    for(int i = 0; i < size1_; i++)
      for(int j = 0; j < size2_; j++) {
        const block &B = bl[i][j];
        if(!B.deferred()) {
          out[i*size2_ + j] = B.value(a, cc);
        } else {
          auto it = dcache.find(comp * old.nbox_ + b);
          if(it == dcache.end()) {
            std::vector<ZMatrix> U(es), V(es);
            for(int e = 0; e < es; e++) {
              U[e] = bl[e / size2_][e % size2_].U_explicit();
              V[e] = bl[e / size2_][e % size2_].V_explicit();
            }
            it = dcache.emplace(comp * old.nbox_ + b, std::make_pair(std::move(U), std::move(V))).first;
          }
          const ZMatrix &U = it->second.first[i*size2_ + j], &V = it->second.second[i*size2_ + j];
          cplx s = 0;
          for(int q = 0; q < B.epsrank(); q++) s += U(a, q) * B.S()(q) * std::conj(V(cc, q));
          out[i*size2_ + j] = s;
        }
      }
    used_compressed = true;
  };
  // row t of the old object into the slot of row t of this object (tstpmk_ must put t into the window):
  // ret: G^R(t,c) for c in the intervals (c > t: the bootstrap continuation entries, c <= k); les: G^<(c,t), c <= t
  using ivs = std::vector<std::pair<int,int>>;
  auto load_row = [&](int t, const ivs &ivr, const ivs &ivl) {
    cplx *rs = curr_timestep_ret_ptr(t, 0);
    cplx *ls = curr_timestep_les_ptr(0, t);
    const bool oslot = t >= old.tstpmk_;   // the row is in the old window
    for(auto &iv : ivr)
      for(int c = iv.first; c <= iv.second; c++) {
        cplx *dst = rs + (std::size_t)c * es;
        if(c > t) {   // continuation entry (t < c <= k)
          const cplx *src = oslot ? old.curr_timestep_ret_ptr(t, c) : old.ret_left_edge_.data() + ((std::size_t)t*(K+1) + c)*es;
          std::copy(src, src + es, dst);
        } else if(oslot || c >= old.c1_dir_[t] || t - c <= K || c <= K) {
          old.get_ret(t, c, dst);   // exact: window, direct triangle, correction strip or left edge
        } else {
          old_block_value(0, t, c, dst);
        }
      }
    for(auto &iv : ivl)
      for(int c = iv.first; c <= iv.second; c++) {
        cplx *dst = ls + (std::size_t)c * es;
        if(oslot || c >= old.c1_dir_[t]) old.get_les(c, t, dst);   // exact: window or direct square
        else old_block_value(1, t, c, dst);
      }
  };
  auto add_iv = [](ivs &v, int a, int b) { if(a <= b) v.emplace_back(a, b); };
  auto merge = [](ivs &v) {
    std::sort(v.begin(), v.end());
    ivs m;
    for(auto &p : v) {
      if(!m.empty() && p.first <= m.back().second + 1) m.back().second = std::max(m.back().second, p.second);
      else m.push_back(p);
    }
    v.swap(m);
  };
  auto min_edge = [K](int t, int c1) { return std::min(std::min(t, K), c1 - 1); };   // last tbar of the les left edge

  // ---- blocks: take over the TSVD state of an old block with the same first row and columns and the same number of
  // archived rows; the others are rebuilt by the row replay below
  std::map<std::tuple<int,int,int>, int> oblk;
  for(int b = 0; b < old.nbox_; b++) oblk[std::make_tuple(old.blkr1_[b], old.blkc1_[b], old.blkc2_[b])] = b;
  std::vector<char> preset(nbox_, 0);
  for(int b = 0; b < nbox_; b++) {
    const int rows = blkr2_[b] - blkr1_[b] + 1;
    const int nb = std::max(0, std::min(tmk - blkr1_[b], rows));   // rows of block b archived after the rebuild
    if(nb == 0) continue;
    auto it = oblk.find(std::make_tuple(blkr1_[b], blkc1_[b], blkc2_[b]));
    if(it == oblk.end() || old.blklen_[it->second] != nb) { rep.rebuilt_blocks++; continue; }
    const int ob = it->second;
    const int orows = old.blkr2_[ob] - old.blkr1_[ob] + 1;
    const bool ocomplete = old.blklen_[ob] == orows;
    for(int i = 0; i < size1_; i++)
      for(int j = 0; j < size2_; j++) {
        copy_block_state_(old.ret_.data().blocks()[ob][i][j], ret_.data().blocks()[b][i][j]);
        copy_block_state_(old.les_.data().blocks()[ob][i][j], les_.data().blocks()[b][i][j]);
      }
    if(nb == rows) {
      if(ocomplete) {   // complete in both: pack as the checkpoint constructor does
        ret_.data().pack(b, true);
        les_.data().pack(b, false);
      } else {          // the old block was still being built: complete it as update_blocks would at this row
        complete_block_(b);
      }
    } else if(ocomplete) {
      taller_copy = true;   // truncated to svdtol by the old run; continues as an in-progress block (O(svdtol))
    }
    preset[b] = 1;
    rep.copied_blocks++;
  }

  // ---- row replay: rows 0..tmk-1 are archived through archive_row_ (direct stores, correction strip, left edges,
  // blocks without a copied state). Only the slot entries archive_row_ reads are loaded.
  Integration::Integrator I(K);
  const std::vector<std::vector<int>> nrowb = row_blocks(tmk, nbox_, blkr1_, blkr2_);
  for(int t = 0; t < tmk; t++) {
    tstpmk_ = t;
    if(t < old.tstpmk_ && c1_dir_[t] != old.c1_dir_[t]) same_direct = false;
    ivs ivr, ivl;
    add_iv(ivr, 0, K);                                                 // ret left edge (incl. continuation)
    add_iv(ivr, std::min(c1_dir_[t], std::max(t - K, 0)), t);         // ret direct triangle and correction strip
    add_iv(ivl, c1_dir_[t], t);                                        // les direct square row
    const int mn = min_edge(t, c1_dir_[t]);
    const int mo = t < old.tstpmk_ ? min_edge(t, old.c1_dir_[t]) : -1;   // old left edge copied below for tbar <= mo
    add_iv(ivl, std::max(0, std::min(mo, mn) + 1), mn);
    for(int b : nrowb[t])
      if(!preset[b]) {
        add_iv(ivr, blkc1_[b], blkc2_[b]);
        add_iv(ivl, blkc1_[b], blkc2_[b]);
      }
    merge(ivr);
    merge(ivl);
    load_row(t, ivr, ivl);
    archive_row_(I, &preset);
    // exact les left edge of the old run where both geometries keep it (the replay used the slot, which was not loaded)
    for(int tbar = 0; tbar <= std::min(mo, mn); tbar++)
      for(int i = 0; i < nao; i++)
        for(int kk = 0; kk < nao; kk++)
          les_left_edge_[(std::size_t)i*(K+1)*nt_*nao + (std::size_t)t*nao*(K+1) + kk*(K+1) + tbar] =
              old.les_left_edge_[(std::size_t)i*(K+1)*old.nt_*nao + (std::size_t)t*nao*(K+1) + kk*(K+1) + tbar];
  }
  HNESSI_REQUIRE_STATE(tstpmk_ == tmk, "herm_matrix_hodlr::resize", HNESSI_KV(tstpmk_), HNESSI_KV(tmk),
                       detail::note{"internal error: row replay ended at the wrong row"});

  // ---- timing of the archived rows (the replay overwrote them; rows >= tmk start at zero as in a fresh run)
  timing.setZero();
  {
    const int nrow = std::min(std::min(tmk, old.nt_), nt_);
    if(nrow > 0) timing.topRows(nrow) = old.timing.topRows(nrow);
  }

  // ---- window
  tstpmk_ = tmk;
  if(keep_window) {
    const std::size_t len = (std::size_t)(std::min(old.nt_, nt_) + 1) * es;
    for(int s = 0; s <= K; s++) {
      std::copy(old.curr_timestep_ret_.begin() + s*(std::size_t)(old.nt_+1)*es,
                old.curr_timestep_ret_.begin() + s*(std::size_t)(old.nt_+1)*es + len,
                curr_timestep_ret_.begin() + s*(std::size_t)(nt_+1)*es);
      std::copy(old.curr_timestep_les_.begin() + s*(std::size_t)(old.nt_+1)*es,
                old.curr_timestep_les_.begin() + s*(std::size_t)(old.nt_+1)*es + len,
                curr_timestep_les_.begin() + s*(std::size_t)(nt_+1)*es);
    }
    can_extrap_ = old.can_extrap_;
  } else {
    for(int t = tmk; t <= tlast; t++) {
      ivs ivr{{0, std::max(t, K)}}, ivl{{0, t}};
      load_row(t, ivr, ivl);
    }
    can_extrap_ = false;
  }

  // tolerance history: an override records the old values (otherwise the old history is inherited)
  rep.tolerance_changed = svdtol_ != old.svdtol_ || svddelta_ != old.svddelta_;
  svdtol_previous_ = svdtol_ != old.svdtol_ ? old.svdtol_ : old.svdtol_previous_;
  svddelta_previous_ = svddelta_ != old.svddelta_ ? old.svddelta_ : old.svddelta_previous_;
  rep.lossless = keep_window && !used_compressed && !taller_copy && same_direct && rep.rebuilt_blocks == 0 &&
                 !rep.tolerance_changed;
}

void herm_matrix_hodlr::resize(int nt, int nlvl, resize_report *report, double svdtol, double svddelta) {
  const char *where = "herm_matrix_hodlr::resize";
  // tolerances: inherited by default; an explicit value is an opt-in override (checked by the constructor below)
  const double tol = svdtol > 0 ? svdtol : svdtol_, del = svddelta > 0 ? svddelta : svddelta_;
  HNESSI_REQUIRE(svdtol <= 0 || std::isfinite(svdtol), where, HNESSI_KV(svdtol));
  HNESSI_REQUIRE(nt_ >= 1 && nbox_ >= 1, where, HNESSI_KV(nt_), detail::note{"the object is empty"});
  // time-stepping phase: the window rows tstpmk..tstpmk+k all lie below nt (no final update_blocks call yet)
  const bool keep = tstpmk_ + k_ <= nt_ - 1;
  if(keep) {
    HNESSI_REQUIRE(nt > tstpmk_ + k_, where, HNESSI_KV(nt), HNESSI_KV(tstpmk_ + k_), HNESSI_KV(nt_),
                   detail::note{"the new nt must exceed the current time step tstp() = tstpmk()+k() of the object "
                                "(the row its window ends at)"});
  } else {
    HNESSI_REQUIRE(nt > nt_, where, HNESSI_KV(nt), HNESSI_KV(nt_), HNESSI_KV(tstpmk_),
                   detail::note{"after the final update_blocks calls every row 0..nt()-1 is computed: the new nt must "
                                "exceed the old nt"});
  }
  const int tlast = keep ? tstpmk_ + k_ : nt_ - 1;
  herm_matrix_hodlr N(nt, r_, nlvl, tol, size1_, size2_, sig_, k_, del);   // checks (nt, nlvl, tolerances)
  if(tol != svdtol_ || del != svddelta_) {
    auto g = [](double x) { char b[32]; std::snprintf(b, sizeof b, "%g", x); return std::string(b); };
    detail::warn("h_nessi::herm_matrix_hodlr::resize: tolerance override svdtol " + g(svdtol_) + " -> " + g(tol) +
                 ", svddelta " + g(svddelta_) + " -> " + g(del) +
                 ": the archived history keeps the old truncation (tightening cannot recover it; its error enters the "
                 "new rows through the memory integrals), blocks in progress mix both thresholds; the continuation is "
                 "not bitwise. The old values are recorded as svdtol_previous / svddelta_previous.");
  }
  resize_report rep;
  N.rebuild_from_(*this, keep, tlast, rep);
  *this = std::move(N);
  if(report) *report = rep;
}

herm_matrix_hodlr herm_matrix_hodlr::from_checkpoint_resized(h5e::File &in, const std::string &label, int nt, int nlvl,
                                                             resize_report *report, double svdtol, double svddelta) {
  // every dataset the checkpoint constructor reads must exist (a missing one would surface as a HighFive exception)
  const char *where = "herm_matrix_hodlr::from_checkpoint_resized";
  auto require_ds = [&](const std::string &name) {
    HNESSI_REQUIRE(has_(in, name), where, HNESSI_KV(name),
                   detail::note{"dataset missing: not a checkpoint of write_checkpoint_hdf5 under this label"});
  };
  for(const char *n : {"nt", "r", "nlvl", "svdtol", "size1", "size2", "sig", "k", "tstpmk", "built_blocks",
                       "can_extrap", "mat", "GMConvTensMatrix", "curr_timestep_ret", "curr_timestep_les", "blklen",
                       "ret/dirtricol", "ret/ret_corr_below_tri", "ret_left_edge", "les_dir_square", "les_left_edge",
                       "tv"})
    require_ds(h5_join({label, n}));
  {
    const int built = in.getDataSet(h5_join({label, "built_blocks"})).read<int>();
    const int s1 = in.getDataSet(h5_join({label, "size1"})).read<int>();
    const int s2 = in.getDataSet(h5_join({label, "size2"})).read<int>();
    for(int b = 0; b < built; b++)
      for(int i = 0; i < s1; i++)
        for(int j = 0; j < s2; j++)
          for(const char *c : {"ret", "les"})
            for(const char *d : {"epsrank", "U", "V", "S"})
              require_ds(h5_join({label, c, std::to_string(b) + "_" + std::to_string(i) + "_" + std::to_string(j), d}));
  }
  herm_matrix_hodlr G(in, label);
  G.resize(nt, nlvl, report, svdtol, svddelta);
  return G;
}

herm_matrix_hodlr herm_matrix_hodlr::from_output_resized(h5e::File &in, const std::string &label, int nt, int nlvl,
                                                         int sig, double svdtol, double svddelta,
                                                         const std::string &geometry_label, resize_report *report,
                                                         double new_svdtol, double new_svddelta) {
  herm_matrix_hodlr G = read_output_hdf5(in, label, sig, svdtol, svddelta, geometry_label);
  HNESSI_REQUIRE(nt > G.nt(), "herm_matrix_hodlr::from_output_resized", HNESSI_KV(nt), HNESSI_KV(G.nt()),
                 detail::note{"a completed output holds rows 0..nt-1: the new nt must exceed the nt of the file"});
  G.resize(nt, nlvl, report, new_svdtol, new_svddelta);
  return G;
}

herm_matrix_hodlr herm_matrix_hodlr::read_output_hdf5(h5e::File &in, const std::string &label, int sig, double svdtol,
                                                      double svddelta, const std::string &geometry_label) {
  const char *where = "herm_matrix_hodlr::read_output_hdf5";
  auto path = [&](std::initializer_list<std::string> p) {
    std::vector<std::string> v{label};
    v.insert(v.end(), p.begin(), p.end());
    std::string s;
    for(auto &x : v) s = s.empty() ? h5_join({x}) : h5_join({s, x});
    return s;
  };
  auto require_ds = [&](const std::string &name) {
    HNESSI_REQUIRE(has_(in, name), where, HNESSI_KV(name),
                   detail::note{"dataset missing: not a complete output of write_to_hdf5 under this label"});
  };
  auto rd_int = [&](const char *n) { require_ds(path({n})); return in.getDataSet(path({n})).read<int>(); };
  const int nt = rd_int("nt"), r = rd_int("r"), size1 = rd_int("size1"), size2 = rd_int("size2"), nlvl = rd_int("nlvl");
  const int k = rd_int("k"), tstpmk = rd_int("tstpmk"), built = rd_int("built_blocks"), nbox = rd_int("nbox");
  const int ndir = rd_int("ndir"), maxdir = rd_int("maxdir");
  // tolerances: < 0 = from the file (written since the resize work); a given value must agree with a stored one
  if(svdtol <= 0) {
    HNESSI_REQUIRE(has_(in, path({"svdtol"})), where, HNESSI_KV(svdtol),
                   detail::note{"the output does not store svdtol (written before the resize work): pass the svdtol "
                                "of the run that wrote it"});
    svdtol = in.getDataSet(path({"svdtol"})).read<double>();
  }
  if(svddelta <= 0) {
    if(has_(in, path({"svddelta"}))) {
      svddelta = in.getDataSet(path({"svddelta"})).read<double>();
    } else {
      svddelta = default_svddelta;
      detail::warn("h_nessi::herm_matrix_hodlr::read_output_hdf5('" + label + "'): the output does not store svddelta "
                   "(written before the resize work); using the library default 0.2");
    }
  }
  check_geometry_(where, nt, r, nlvl, svdtol, size1, size2, sig, k, svddelta);
  // optional metadata (written since the resize work): must agree with the arguments
  if(has_(in, path({"sig"}))) {
    const int fsig = in.getDataSet(path({"sig"})).read<int>();
    HNESSI_REQUIRE(fsig == sig, where, HNESSI_KV(fsig), HNESSI_KV(sig),
                   detail::note{"the statistics (xi) of the file differ from the argument sig"});
  }
  if(has_(in, path({"svdtol"}))) {
    const double f = in.getDataSet(path({"svdtol"})).read<double>();
    HNESSI_REQUIRE(f == svdtol, where, HNESSI_KV(f), HNESSI_KV(svdtol), detail::note{"svdtol differs from the file"});
  }
  if(has_(in, path({"svddelta"}))) {
    const double f = in.getDataSet(path({"svddelta"})).read<double>();
    HNESSI_REQUIRE(f == svddelta, where, HNESSI_KV(f), HNESSI_KV(svddelta),
                   detail::note{"svddelta differs from the file"});
  }
  HNESSI_REQUIRE(tstpmk == nt, where, HNESSI_KV(tstpmk), HNESSI_KV(nt),
                 detail::note{"incomplete output: the final k+1 update_blocks calls were not made before write_to_hdf5, "
                              "rows >= tstpmk are missing from the file"});

  herm_matrix_hodlr G(nt, r, nlvl, svdtol, size1, size2, sig, k, svddelta);
  HNESSI_REQUIRE(nbox == G.nbox_ && ndir == G.ndir_ && maxdir == G.maxdir_ && built == G.nbox_, where, HNESSI_KV(nbox),
                 HNESSI_KV(G.nbox_), HNESSI_KV(ndir), HNESSI_KV(G.ndir_), HNESSI_KV(maxdir), HNESSI_KV(built),
                 detail::note{"the stored geometry does not match nt/nlvl (corrupt or foreign file)"});
  {
    const std::string gp = h5_join({"geometry", geometry_label, "blkr1"});
    if(has_(in, gp)) {
      std::vector<int> b1 = in.getDataSet(gp).read<std::vector<int>>();
      HNESSI_REQUIRE(b1 == G.blkr1_, where, HNESSI_KV(geometry_label), HNESSI_KV(b1.size()), HNESSI_KV(G.nbox_),
                     detail::note{"geometry/<geometry_label> describes another geometry: pass the geometry_label used "
                                  "by write_to_hdf5 for this object"});
    }
  }
  const std::size_t es = (std::size_t)size1 * size2;
  // raw read of an N-d dataset with the given dimensions
  auto read_raw = [&](const std::string &name, const std::vector<std::size_t> &dims, auto *dst) {
    require_ds(name);
    auto ds = in.getDataSet(name);
    std::vector<std::size_t> d = ds.getDimensions();
    HNESSI_REQUIRE(d == dims, where, HNESSI_KV(name), HNESSI_KV(d.size()), HNESSI_KV(dims.size()),
                   detail::note{"dataset shape does not match the stored geometry (nt, r, size1, size2, ndir)"});
    ds.read_raw(dst);
  };
  read_raw(path({"mat"}), {(std::size_t)r, (std::size_t)size1, (std::size_t)size2}, G.mat_.data());
  read_raw(path({"tv"}), {(std::size_t)nt, (std::size_t)r, (std::size_t)size1, (std::size_t)size2}, G.tv_.data());
  read_raw(path({"ret", "dirtricol"}), {(std::size_t)ndir, (std::size_t)size1, (std::size_t)size2}, G.ret_.dirtricol());
  read_raw(path({"les", "dir"}), {(std::size_t)size1, (std::size_t)size2, (std::size_t)G.len_les_dir_square_},
           G.les_dir_square_.data());

  for(int c = 0; c < 2; c++) {
    for(int b = 0; b < G.nbox_; b++) {
      const int rows = G.blkr2_[b] - G.blkr1_[b] + 1, cols = G.blkc2_[b] - G.blkc1_[b] + 1;
      for(int i = 0; i < size1; i++)
        for(int j = 0; j < size2; j++) {
          const std::string pre = path({c == 0 ? "ret" : "les", std::to_string(b) + "_" + std::to_string(i) + "_" +
                                        std::to_string(j)}) + "/";
          require_ds(pre + "epsrank");
          require_ds(pre + "U");
          require_ds(pre + "V");
          require_ds(pre + "S");
          const int epsrank = in.getDataSet(pre + "epsrank").read<int>();
          ZMatrix U = in.getDataSet(pre + "U").read<ZMatrix>();
          ZMatrix V = in.getDataSet(pre + "V").read<ZMatrix>();
          std::vector<double> S = in.getDataSet(pre + "S").read<std::vector<double>>();
          HNESSI_REQUIRE(0 <= epsrank && epsrank <= std::min(rows, cols) && U.rows() == rows && U.cols() == epsrank &&
                         V.rows() == cols && V.cols() == epsrank && (long long)S.size() >= epsrank, where,
                         HNESSI_KV(pre), HNESSI_KV(epsrank), HNESSI_KV(rows), HNESSI_KV(cols), HNESSI_KV(U.rows()),
                         HNESSI_KV(U.cols()), HNESSI_KV(V.rows()), HNESSI_KV(V.cols()), HNESSI_KV(S.size()),
                         detail::note{"block factors do not match the geometry (complete blocks expected)"});
          block &B = (c == 0 ? G.ret_.data() : G.les_.data()).blocks()[b][i][j];
          B.set_epsrank(epsrank);
          B.set_U(U);
          B.set_V(V);
          B.S() = Eigen::Map<Eigen::VectorXd>(S.data(), epsrank);
        }
    }
  }
  for(int b = 0; b < G.nbox_; b++) {
    G.blklen_[b] = G.blkr2_[b] - G.blkr1_[b] + 1;
    G.ret_.data().pack(b, true);
    G.les_.data().pack(b, false);
  }
  G.built_blocks_ = G.nbox_;
  G.tstpmk_ = nt;
  G.can_extrap_ = false;
  G.gmconv_valid_ = false;   // the tensor is not in the output: initGMConvTensor(dlr) before time stepping
  G.gmconv_hash_ = 0;
  G.read_tol_history_(in, path({}));
  if(has_(in, path({"timing"}))) {
    DMatrix tm = in.getDataSet(path({"timing"})).read<DMatrix>();
    if(tm.rows() == nt && tm.cols() == G.timing.cols()) G.timing = tm;
  }

  // derived stores (not in the output): correction strip, retarded left edge, pre-weighted lesser left edge
  Integration::Integrator I(k);
  const std::vector<std::vector<int>> rb = row_blocks(nt, G.nbox_, G.blkr1_, G.blkr2_);
  auto bval = [&](int comp, int t, int c, cplx *out) {
    for(int b : rb[t])
      if(G.blkc1_[b] <= c && c <= G.blkc2_[b]) {
        (comp == 0 ? G.ret_.data() : G.les_.data()).get_compress(t - G.blkr1_[b], c - G.blkc1_[b], b, out);
        return;
      }
    HNESSI_REQUIRE_STATE(false, where, HNESSI_KV(t), HNESSI_KV(c), detail::note{"internal error: no block holds (t, c)"});
  };
  std::vector<cplx> M(es);
  const int nao = size1;
  for(int t = 0; t < nt; t++) {
    for(int c = std::max(t - k, 0); c < G.c1_dir_[t]; c++) bval(0, t, c, G.retptr_corr(t, c));
    for(int c = 0; c <= k; c++) {
      cplx *dst = G.ret_left_edge_.data() + ((std::size_t)t*(k+1) + c)*es;
      if(c > t) std::fill(dst, dst + es, cplx(0.));   // bootstrap continuation: not in the output, unused later
      else if(c >= G.c1_dir_[t]) std::copy(G.retptr_col(t, c), G.retptr_col(t, c) + es, dst);
      else if(t - c <= k) std::copy(G.retptr_corr(t, c), G.retptr_corr(t, c) + es, dst);
      else bval(0, t, c, dst);
    }
    const int mn = std::min(std::min(t, k), G.c1_dir_[t] - 1);
    for(int tbar = 0; tbar <= k; tbar++) {
      if(tbar <= mn) bval(1, t, tbar, M.data());   // G^<(tbar, t), blue
      for(int i = 0; i < nao; i++)
        for(int kk = 0; kk < nao; kk++)
          G.les_left_edge_[(std::size_t)i*(k+1)*nt*nao + (std::size_t)t*nao*(k+1) + kk*(k+1) + tbar] =
              tbar <= mn ? std::conj(M[kk*nao + i]) * (1 - I.omega(tbar)) : cplx(0.);
    }
  }
  return G;
}

}  // namespace h_nessi
