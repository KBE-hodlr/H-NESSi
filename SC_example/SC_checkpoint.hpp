// SC_example checkpoint format, shared by SC.cpp (checkpoint / restart of a run) and SC_extend.cpp (continuation on a
// longer time grid). Header-only, example level (not part of the library).
//
// A checkpoint is written after a finished time step tdone and BEFORE the next update_blocks ("state C", restart
// point 1 of doc 12 §6.5): rows 0..tdone are final, G.tstp() = tdone. It holds
//   G/, S/       herm_matrix_hodlr::write_checkpoint_hdf5 of G and Delta+Sigma
//   dyson/       dyson::write_checkpoint_hdf5 (timings, DLR parameters)
//   hmf/         function::write_checkpoint_hdf5 of h(t) (mean-field part, computed per time step)
//   meta/...     the parameters below, tdone and meta/complete = 1 (written last)
// SC.cpp adds its observables (obs/...), diagnostics (diag/...) and wall-clock bookkeeping to the same file.
// Files are replaced atomically (atomic_write), so a crash never leaves a damaged checkpoint behind.
#pragma once

#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>

#include "h_nessi/dyson.hpp"
#include "h_nessi/function.hpp"
#include "h_nessi/herm_matrix_hodlr.hpp"

namespace sc_ckpt {

// Exit code of a run that stopped early on purpose (signal, deadline or __stop_tstp=) after writing its checkpoint:
// the driver script restarts it. 0 = finished, anything else = error.
constexpr int EXIT_CHECKPOINTED = 99;
// Version of the checkpoint layout (meta/sc_ckpt_version).
constexpr int VERSION = 1;

inline bool file_exists(const std::string &p) {
  struct stat st;
  return ::stat(p.c_str(), &st) == 0;
}

inline void fsync_path(const std::string &p) {
  int fd = ::open(p.c_str(), O_RDONLY);
  if(fd >= 0) { ::fsync(fd); ::close(fd); }
}

inline std::string dir_of(const std::string &p) {
  auto s = p.find_last_of('/');
  return s == std::string::npos ? std::string(".") : (s == 0 ? std::string("/") : p.substr(0, s));
}

// Write a file atomically: writer(tmp file) -> close -> fsync -> verify -> (keep_prev: hard link path -> path.prev)
// -> rename(tmp, path) (atomic on POSIX file systems incl. Lustre) -> fsync(dir). At every moment `path` is either the
// previous complete file or the new complete file; a crash leaves at most a stale path.tmp. A file with a group
// "meta" (a checkpoint) must carry meta/complete = 1, or the old file is kept.
inline void atomic_write(const std::string &path, const std::function<void(h5e::File &)> &writer,
                         bool keep_prev = false) {
  const std::string tmp = path + ".tmp";
  std::remove(tmp.c_str());
  {
    h5e::File f(tmp, h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);
    writer(f);
    f.flush();
  }   // HDF5 file closed here
  fsync_path(tmp);
  {
    h5e::File chk(tmp, h5e::File::ReadOnly);
    if(chk.exist("meta") && !(chk.exist("meta/complete") && chk.getDataSet("meta/complete").read<int>() == 1))
      throw std::runtime_error("verification of " + tmp + " failed (meta/complete missing); " + path + " kept");
  }
  if(keep_prev && file_exists(path)) {
    const std::string prev = path + ".prev";
    std::remove(prev.c_str());
    if(::link(path.c_str(), prev.c_str()) != 0) std::rename(path.c_str(), prev.c_str());   // fallback: no hard links
  }
  if(std::rename(tmp.c_str(), path.c_str()) != 0)
    throw std::runtime_error("rename(" + tmp + ", " + path + ") failed: " + std::strerror(errno));
  fsync_path(dir_of(path));
}

// FNV-1a over the bytes of the first n entries of the drive: a restart refuses a different phi_input.h5
inline uint64_t drive_hash(const h_nessi::DColVector &phi, int n) {
  const unsigned char *c = reinterpret_cast<const unsigned char *>(phi.data());
  uint64_t h = 1469598103934665603ULL;
  for(size_t i = 0; i < sizeof(double) * (size_t)n; i++) { h ^= c[i]; h *= 1099511628211ULL; }
  return h;
}

// The run parameters stored in meta/ (everything that changes the result; nt, nlevel and the corrector settings may
// differ for an extension, see compatible_model)
struct params {
  int nt = 0, nlvl = 0, SolverOrder = 0, CorrectorSteps = 0;
  double svdtol = 0, svddelta = 0, h = 0, beta = 0, U = 0, phi0 = 0, epsdlr = 0, lambda = 0, CorrectorMaxErr = 0;
  uint64_t phi_hash = 0;   // drive_hash(phi, nt)

  void write(h5e::File &f) const {
    using h_nessi::detail::h5dump;
    h5dump(f, "meta/sc_ckpt_version", VERSION);
    h5dump(f, "meta/nt", nt);
    h5dump(f, "meta/nlvl", nlvl);
    h5dump(f, "meta/SolverOrder", SolverOrder);
    h5dump(f, "meta/svdtol", svdtol);
    h5dump(f, "meta/svddelta", svddelta);
    h5dump(f, "meta/h", h);
    h5dump(f, "meta/beta", beta);
    h5dump(f, "meta/U", U);
    h5dump(f, "meta/phi0", phi0);
    h5dump(f, "meta/epsdlr", epsdlr);
    h5dump(f, "meta/lambda", lambda);
    h5dump(f, "meta/CorrectorMaxErr", CorrectorMaxErr);
    h5dump(f, "meta/CorrectorSteps", CorrectorSteps);
    h5dump(f, "meta/phi_hash", phi_hash);
  }
  // read from a complete checkpoint of this version; false (and a message in *why) otherwise
  bool read(h5e::File &f, std::string *why) {
    auto has = [&](const char *n) { return f.exist(std::string("meta/") + n); };
    if(!has("complete") || f.getDataSet("meta/complete").read<int>() != 1) {
      *why = "incomplete (meta/complete missing)";
      return false;
    }
    if(!has("sc_ckpt_version") || f.getDataSet("meta/sc_ckpt_version").read<int>() != VERSION) {
      *why = "written by another checkpoint version";
      return false;
    }
    auto rd_i = [&](const char *n) { return f.getDataSet(std::string("meta/") + n).read<int>(); };
    auto rd_d = [&](const char *n) { return f.getDataSet(std::string("meta/") + n).read<double>(); };
    nt = rd_i("nt"); nlvl = rd_i("nlvl"); SolverOrder = rd_i("SolverOrder"); CorrectorSteps = rd_i("CorrectorSteps");
    svdtol = rd_d("svdtol"); svddelta = rd_d("svddelta"); h = rd_d("h"); beta = rd_d("beta"); U = rd_d("U");
    phi0 = rd_d("phi0"); epsdlr = rd_d("epsdlr"); lambda = rd_d("lambda"); CorrectorMaxErr = rd_d("CorrectorMaxErr");
    phi_hash = f.getDataSet("meta/phi_hash").read<uint64_t>();
    return true;
  }
  // same physical model, time step, DLR basis and solver order (what an extension to another nt / nlevel needs)
  bool compatible_model(const params &o) const {
    return SolverOrder == o.SolverOrder && h == o.h && beta == o.beta && U == o.U && phi0 == o.phi0 &&
           epsdlr == o.epsdlr && lambda == o.lambda;
  }
  // everything equal (a plain restart of the same run)
  bool same_run(const params &o) const {
    return compatible_model(o) && nt == o.nt && nlvl == o.nlvl && svdtol == o.svdtol && svddelta == o.svddelta &&
           CorrectorMaxErr == o.CorrectorMaxErr && CorrectorSteps == o.CorrectorSteps && phi_hash == o.phi_hash;
  }
};

// The part of the checkpoint every reader needs (call inside atomic_write; finish the file with mark_complete)
inline void write_core(h5e::File &f, h_nessi::herm_matrix_hodlr &G, h_nessi::herm_matrix_hodlr &S,
                       h_nessi::dyson &dyson, h_nessi::function &Hmf, const params &p, int tdone) {
  G.write_checkpoint_hdf5(f, "G/");
  S.write_checkpoint_hdf5(f, "S/");
  dyson.write_checkpoint_hdf5(f, "dyson/");
  Hmf.write_checkpoint_hdf5(f, "hmf/");
  p.write(f);
  h_nessi::detail::h5dump(f, "meta/tdone", tdone);
}

// last dataset of a checkpoint: a file without it is never used
inline void mark_complete(h5e::File &f) { h_nessi::detail::h5dump(f, "meta/complete", 1); }

}  // namespace sc_ckpt
