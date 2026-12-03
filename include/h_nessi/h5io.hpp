#ifndef H_NESSI_H5IO_HPP
#define H_NESSI_H5IO_HPP

// P4a: HDF5 write helpers used by every H-NESSi writer (library and examples).
//
// h5dump(file, path, data[, mode]) writes exactly the dataset that H5Easy::dump(file, path, data, mode) writes (same
// path, dataspace shape, datatype and values; intermediate groups are created as by H5Easy) with two differences that
// change only the speed and the storage layout, not what a reader sees:
//  - no H5Fflush after the dataset (H5Easy's default Flush::True flushes the whole file once per dataset, which was
//    the dominant cost of the writers: ~50k flushes for a nt=8192 G output);
//  - a new dataset with at most h5_compact_max_bytes of payload gets the COMPACT layout (raw data stored in the
//    object header, no separate data block). Larger datasets keep H5Easy's CONTIGUOUS default.
// An existing dataset (DumpMode::Overwrite) is handled by H5Easy itself (same shape check, same exceptions).
//
// h5create<V>(file, path, shape) is the createDataSet<V>(path, DataSpace(shape)) of the library writers with the same
// COMPACT rule.
//
// Callers that need the data on disk at a given point flush the file (the top-level library writers flush once at
// their end, see doc 12 "Write performance").
#include <Eigen/Eigen>
#include <highfive/H5Easy.hpp>

#include "h_nessi/checks.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace h_nessi {
namespace detail {

/// Datasets with at most this many bytes of payload are created with the COMPACT layout (the object-header limit is
/// 64 KiB; 99% of the datasets of a HODLR output are below 32 KiB).
constexpr std::size_t h5_compact_max_bytes = 32 * 1024;

/// Dataset creation properties for a new dataset of `nbytes` payload bytes: COMPACT up to h5_compact_max_bytes,
/// HDF5 defaults (CONTIGUOUS) otherwise.
inline HighFive::DataSetCreateProps h5_create_props(std::size_t nbytes) {
  if(nbytes > h5_compact_max_bytes) return HighFive::DataSetCreateProps::Default();
  auto p = HighFive::DataSetCreateProps::Empty();
  if(H5Pset_layout(p.getId(), H5D_COMPACT) < 0)
    throw std::runtime_error("h_nessi::detail::h5_create_props: H5Pset_layout(H5D_COMPACT) failed");
  return p;
}

/// createDataSet<V>(path, DataSpace(shape)) with the COMPACT rule (intermediate groups are created).
template <class V, class Shape>
HighFive::DataSet h5create(HighFive::File &file, const std::string &path, const Shape &shape) {
  std::vector<std::size_t> dims(std::begin(shape), std::end(shape));
  std::size_t nbytes = sizeof(V);
  for(auto d : dims) nbytes *= d;
  return file.createDataSet<V>(path, HighFive::DataSpace(dims), h5_create_props(nbytes),
                               HighFive::DataSetAccessProps::Default(), true);
}

/// Eigen objects: shapes as H5Easy::detail::io_impl<Eigen> (vectors are 1D in the file).
template <class T>
typename std::enable_if<std::is_base_of<Eigen::DenseBase<T>, T>::value>::type
h5dump(HighFive::File &file, const std::string &path, const T &data, H5Easy::DumpMode mode = H5Easy::DumpMode::Create) {
  if(file.exist(path)) {   // overwrite (or H5Easy's "already exists" error)
    H5Easy::dump(file, path, data, H5Easy::DumpOptions(mode, H5Easy::Flush::False));
    return;
  }
  using impl = H5Easy::detail::io_impl<T>;
  using V = typename std::decay<T>::type::Scalar;
  h5create<V>(file, path, impl::file_shape(data)).reshapeMemSpace(impl::mem_shape(data)).write(data);
}

/// Scalars, std::vector (nested) and everything else: shapes as H5Easy::detail::default_io_impl.
template <class T>
typename std::enable_if<!std::is_base_of<Eigen::DenseBase<T>, T>::value>::type
h5dump(HighFive::File &file, const std::string &path, const T &data, H5Easy::DumpMode mode = H5Easy::DumpMode::Create) {
  if(file.exist(path)) {
    H5Easy::dump(file, path, data, H5Easy::DumpOptions(mode, H5Easy::Flush::False));
    return;
  }
  using V = typename HighFive::details::inspector<T>::base_type;
  h5create<V>(file, path, HighFive::details::inspector<T>::getDimensions(data)).write(data);
}

/// Flushes `file` after every `bytes` of payload, called at block boundaries by the HODLR block writers so that the
/// dirty metadata of the file stays well below the default metadata cache (P4a: without it the cache grows and evicts
/// entries one by one, i.e. many small writes).
struct h5_flush_every {
  HighFive::File &file;
  std::size_t bytes;
  std::size_t acc = 0;
  void add(std::size_t n) {
    acc += n;
    if(acc >= bytes) { file.flush(); acc = 0; }
  }
};

// ---- readers: datasets that must exist
/// true if `path` names an object of the file (a missing intermediate group gives false, not an exception)
inline bool h5_has(H5Easy::File &f, const std::string &path) noexcept {
  try {
    return f.exist(path);
  } catch(...) {
    return false;
  }
}

/// `label` + "/" + `name` (label may end in '/' or be empty)
inline std::string h5_path(const std::string &label, const std::string &name) {
  if(label.empty()) return name;
  return label.back() == '/' ? label + name : label + "/" + name;
}

/// Readers of checkpoint / output files check up front that every dataset they read exists: a missing one gives a
/// precondition_error naming the file, the label and the dataset (and `what`, e.g. "not a checkpoint written by
/// herm_matrix_hodlr::write_checkpoint_hdf5"), instead of a HighFive exception from deep inside the reader.
inline void h5_require(H5Easy::File &f, const char *where, const std::string &label, const std::vector<std::string> &names,
                       const char *what) {
  for(const std::string &n : names) {
    const bool dataset_exists = h5_has(f, h5_path(label, n));
    if(dataset_exists) continue;
    const std::string file = f.getName(), dataset = h5_path(label, n);
    HNESSI_REQUIRE(dataset_exists, where, HNESSI_KV(file), HNESSI_KV(label), HNESSI_KV(dataset),
                   note{std::string("dataset missing: ") + what});
  }
}

}  // namespace detail
}  // namespace h_nessi

#endif
