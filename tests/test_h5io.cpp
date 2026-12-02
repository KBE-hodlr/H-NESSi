// P4a: HDF5 write helpers (include/h_nessi/h5io.hpp) and the HODLR writers that use them.
//  - detail::h5dump writes the same dataset as H5Easy::dump (dataspace class and dims, datatype, raw bytes) for every
//    type the writers use; the only difference is the COMPACT layout of datasets <= detail::h5_compact_max_bytes.
//    Overwrite / create-on-existing behave as in H5Easy.
//  - write_to_hdf5 / write_checkpoint_hdf5: every dataset <= 32 KiB is COMPACT, larger ones CONTIGUOUS (no filters),
//    the block factors equal the explicit U, S, V of the object, scalars have a scalar dataspace, and the checkpoint
//    round trip (write, read, write again) is bitwise.
#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>
#include <hdf5.h>

#include "h_nessi/herm_matrix_hodlr.hpp"
#include "h_nessi/utils.hpp"
#include "h_nessi/integration.hpp"

using namespace h_nessi;

namespace {
// Everything a reader can see of one dataset, plus its storage layout.
struct DsInfo {
  H5S_class_t sclass;
  std::vector<hsize_t> dims;
  hid_t type = -1;   // file datatype (closed in the destructor)
  std::vector<char> raw;
  H5D_layout_t layout;
  int nfilters;
  DsInfo() = default;
  DsInfo(const DsInfo &) = delete;
  DsInfo(DsInfo &&o) noexcept : sclass(o.sclass), dims(o.dims), type(o.type), raw(std::move(o.raw)), layout(o.layout),
                                nfilters(o.nfilters) { o.type = -1; }
  ~DsInfo() { if(type >= 0) H5Tclose(type); }
};

DsInfo info(hid_t f, const std::string &path) {
  DsInfo r;
  hid_t d = H5Dopen2(f, path.c_str(), H5P_DEFAULT);
  EXPECT_GE(d, 0) << path;
  hid_t sp = H5Dget_space(d), dc = H5Dget_create_plist(d);
  r.sclass = H5Sget_simple_extent_type(sp);
  int nd = H5Sget_simple_extent_ndims(sp);
  r.dims.resize(nd);
  if(nd > 0) H5Sget_simple_extent_dims(sp, r.dims.data(), nullptr);
  r.type = H5Dget_type(d);
  r.raw.resize(H5Tget_size(r.type) * H5Sget_simple_extent_npoints(sp));
  if(!r.raw.empty()) H5Dread(d, r.type, H5S_ALL, H5S_ALL, H5P_DEFAULT, r.raw.data());   // file type: byte order too
  r.layout = H5Pget_layout(dc);
  r.nfilters = H5Pget_nfilters(dc);
  H5Pclose(dc);
  H5Sclose(sp);
  H5Dclose(d);
  return r;
}

herr_t collect_ds(hid_t, const char *name, const H5O_info2_t *oi, void *op) {
  if(oi->type == H5O_TYPE_DATASET) ((std::vector<std::string> *)op)->push_back(name);
  return 0;
}
std::vector<std::string> datasets(hid_t f) {
  std::vector<std::string> names;
  H5Ovisit3(f, H5_INDEX_NAME, H5_ITER_INC, collect_ds, &names, H5O_INFO_BASIC);
  return names;
}

std::string tmpname(const std::string &tag) { return "h5io_" + tag + "_" + std::to_string(getpid()) + ".h5"; }

// Writes `data` under `path` with H5Easy::dump into ref and with detail::h5dump into tst.
struct Pair {
  std::string fa, fb;
  h5e::File a, b;
  explicit Pair(const std::string &tag)
      : fa(tmpname(tag + "_ref")), fb(tmpname(tag + "_new")),
        a(fa, h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create),
        b(fb, h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create) {}
  ~Pair() { std::remove(fa.c_str()); std::remove(fb.c_str()); }
  std::vector<std::pair<std::string, size_t>> written;   // path, payload bytes
  template <class T> void put(const std::string &path, const T &data, size_t nbytes) {
    h5e::dump(a, path, data);
    detail::h5dump(b, path, data);
    written.push_back({path, nbytes});
  }
};
}  // namespace

// detail::h5dump == H5Easy::dump for every type the library and the examples write, except the COMPACT layout.
TEST(H5io, DumpMatchesH5Easy) {
  Pair p("types");
  std::vector<cplx> vc(5);
  for(int i = 0; i < 5; i++) vc[i] = cplx(i, -0.5 * i);
  std::vector<double> big(5000);   // 40000 bytes > 32 KiB: CONTIGUOUS
  for(size_t i = 0; i < big.size(); i++) big[i] = std::sin(0.1 * i);
  std::vector<std::vector<double>> vv = {{1., 2., 3.}, {4., 5., 6.}};
  ZMatrix Z(3, 2);
  for(int i = 0; i < 3; i++)
    for(int j = 0; j < 2; j++) Z(i, j) = cplx(i + 0.1 * j, j - i);
  ZMatrix Z0(4, 0);   // 0-size U of an unbuilt block
  DMatrix D(2, 4);
  for(int i = 0; i < 8; i++) D.data()[i] = 0.25 * i;
  DColVector S(3);
  S << 3., 2., 1.;
  std::vector<double> m(6, 1.5);
  ZMatrix Zbig(64, 40);   // 40960 bytes: CONTIGUOUS
  for(int i = 0; i < Zbig.size(); i++) Zbig.data()[i] = cplx(i, 1);
  p.put("s/int", 7, 4);
  p.put("s/double", 0.125, 8);
  p.put("s/bool", true, 1);
  p.put("v/int", std::vector<int>{1, 2, 3}, 12);
  p.put("v/cplx", vc, 80);
  p.put("v/big", big, 40000);
  p.put("v/vv", vv, 48);
  p.put("e/Z", Z, 96);
  p.put("e/Z0", Z0, 0);
  p.put("e/D", D, 64);
  p.put("e/Dmap", DMatrixMap(D.data(), 8, 1), 64);   // column vector map: 1D in the file
  p.put("e/S", S, 24);
  p.put("e/Zmap", ZMatrixMap(Z.data(), 6, 1), 96);
  p.put("e/Zbig", Zbig, 40960);
  p.put("a/b/c/deep", m, 48);   // intermediate groups
  p.a.flush();
  p.b.flush();
  for(auto &w : p.written) {
    DsInfo x = info(p.a.getId(), w.first), y = info(p.b.getId(), w.first);
    EXPECT_EQ(x.sclass, y.sclass) << w.first;
    EXPECT_EQ(x.dims, y.dims) << w.first;
    EXPECT_GT(H5Tequal(x.type, y.type), 0) << w.first << ": datatype differs";
    EXPECT_TRUE(x.raw == y.raw) << w.first << ": values differ";
    EXPECT_EQ(x.raw.size(), w.second) << w.first;
    EXPECT_EQ(x.layout, H5D_CONTIGUOUS) << w.first;
    EXPECT_EQ(y.layout, w.second <= detail::h5_compact_max_bytes ? H5D_COMPACT : H5D_CONTIGUOUS) << w.first;
    EXPECT_EQ(y.nfilters, 0) << w.first;
  }
  // scalars have a scalar dataspace, Eigen column vectors are 1D
  EXPECT_EQ(info(p.b.getId(), "s/int").sclass, H5S_SCALAR);
  EXPECT_EQ(info(p.b.getId(), "e/S").dims.size(), 1u);
  // readable with H5Easy::load
  EXPECT_EQ(h5e::load<int>(p.b, "s/int"), 7);
  EXPECT_TRUE(h5e::load<ZMatrix>(p.b, "e/Z") == Z);
  EXPECT_EQ(h5e::load<std::vector<double>>(p.b, "v/big"), big);
}

// DumpMode semantics as in H5Easy: Create on an existing dataset throws, Overwrite writes in place (same shape).
TEST(H5io, DumpModes) {
  std::string fn = tmpname("modes");
  {
    h5e::File f(fn, h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);
    detail::h5dump(f, "x", std::vector<double>{1., 2.});
    EXPECT_THROW(detail::h5dump(f, "x", std::vector<double>{3., 4.}), H5Easy::Exception);
    detail::h5dump(f, "x", std::vector<double>{5., 6.}, h5e::DumpMode::Overwrite);
    EXPECT_THROW(detail::h5dump(f, "x", std::vector<double>{1., 2., 3.}, h5e::DumpMode::Overwrite), H5Easy::Exception);
    detail::h5dump(f, "y", 3, h5e::DumpMode::Overwrite);   // Overwrite of a new path creates it
  }
  h5e::File f(fn, h5e::File::ReadOnly);
  EXPECT_EQ(h5e::load<std::vector<double>>(f, "x"), (std::vector<double>{5., 6.}));
  EXPECT_EQ(h5e::load<int>(f, "y"), 3);
  std::remove(fn.c_str());
}

namespace {
// A propagated object (nao = 2) with complete and partly built blocks, a tv array > 32 KiB and a deferred block.
herm_matrix_hodlr make_object(int Tend, bool finish = false) {   // finish: the final k+1 update_blocks
  const int nt = 64, nlvl = 3, k = 3, nao = 2, r = 70;   // tv: 64*70*4*16 = 286720 bytes
  Integration::Integrator I(k);
  herm_matrix_hodlr G(nt, r, nlvl, 1e-12, nao, nao, -1, k);
  auto val = [](int a, int b, int i, int j) {
    return cplx(std::cos(0.1 * a - 0.07 * b + i), 0.2 * std::sin(0.05 * b * (j + 1))) * std::exp(-0.01 * (a - b));
  };
  auto row = [&](int T) {
    for(int tp = 0; tp <= T; tp++) {
      ZMatrix Y(nao, nao), L(nao, nao);
      for(int i = 0; i < nao; i++)
        for(int j = 0; j < nao; j++) {
          Y(i, j) = val(T, tp, i, j);
          L(i, j) = val(tp, T, j, i) * cplx(0, 1);
        }
      G.set_ret_curr(T, tp, Y);
      G.set_les_curr(tp, T, L);
    }
    for(int m = 0; m < r; m++) {
      ZMatrix X(nao, nao);
      for(int i = 0; i < nao; i++)
        for(int j = 0; j < nao; j++) X(i, j) = cplx(0.01 * (T + m), i - j);
      G.set_tv(T, m, X);
    }
  };
  for(int T = 0; T <= k; T++) row(T);
  for(int T = k + 1; T <= Tend; T++) {
    G.update_blocks(I);
    row(T);
  }
  if(finish)
    for(int t = 0; t <= k; t++) G.update_blocks(I);
  return G;
}

void check_layouts(hid_t f, const std::string &what, int *ncompact, int *ncontig) {
  *ncompact = *ncontig = 0;
  for(auto &n : datasets(f)) {
    DsInfo x = info(f, n);
    EXPECT_EQ(x.nfilters, 0) << what << " " << n;
    if(x.raw.size() <= detail::h5_compact_max_bytes) {
      EXPECT_EQ(x.layout, H5D_COMPACT) << what << " " << n;
      (*ncompact)++;
    } else {
      EXPECT_EQ(x.layout, H5D_CONTIGUOUS) << what << " " << n;
      (*ncontig)++;
    }
  }
}
}  // namespace

// write_to_hdf5: layouts, the documented shapes/dtypes, block factors = explicit U, S, V of the object.
TEST(H5io, HodlrOutputLayoutAndValues) {
  herm_matrix_hodlr G = make_object(63, true);
  std::string fn = tmpname("out");
  {
    h5e::File out(fn, h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);
    G.write_to_hdf5(out, "G/");
  }
  h5e::File in(fn, h5e::File::ReadOnly);
  int nc, nl;
  check_layouts(in.getId(), "output", &nc, &nl);
  EXPECT_GT(nc, 50);
  EXPECT_GE(nl, 1);   // tv
  EXPECT_EQ(info(in.getId(), "G/tv").layout, H5D_CONTIGUOUS);
  EXPECT_EQ(info(in.getId(), "G/nt").sclass, H5S_SCALAR);
  EXPECT_EQ(h5e::load<int>(in, "G/nt"), G.nt());
  EXPECT_EQ(h5e::load<int>(in, "G/nbox"), G.nbox());
  EXPECT_EQ(in.getDataSet("G/tv").getDimensions(), (std::vector<size_t>{64, 70, 2, 2}));
  int nblk = 0;
  for(int b = 0; b < G.nbox(); b++)
    for(int c = 0; c < 2; c++)
      for(int i = 0; i < 2; i++)
        for(int j = 0; j < 2; j++) {
          const block &B = (c == 0 ? G.ret().data() : G.les().data()).blocks()[b][i][j];
          std::string pre = std::string("G/") + (c == 0 ? "ret/" : "les/") + std::to_string(b) + "_" +
                            std::to_string(i) + "_" + std::to_string(j) + "/";
          EXPECT_EQ(h5e::load<int>(in, pre + "epsrank"), B.epsrank()) << pre;
          ZMatrix U = h5e::load<ZMatrix>(in, pre + "U"), V = h5e::load<ZMatrix>(in, pre + "V");
          EXPECT_TRUE(U == B.U_explicit()) << pre;
          EXPECT_TRUE(V == B.V_explicit()) << pre;
          EXPECT_EQ(in.getDataSet(pre + "S").getDimensions().size(), 1u) << pre;
          if(B.epsrank() > 0) nblk++;
        }
  EXPECT_GT(nblk, 8);
  std::remove(fn.c_str());
}

// write_checkpoint_hdf5: layouts and a bitwise write -> read -> write round trip (mid-run, deferred block included).
TEST(H5io, HodlrCheckpointLayoutAndRoundTrip) {
  herm_matrix_hodlr G = make_object(45);   // block being built at row 45
  std::string f1 = tmpname("ck1"), f2 = tmpname("ck2");
  {
    h5e::File out(f1, h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);
    G.write_checkpoint_hdf5(out, "G/");
  }
  {
    h5e::File in(f1, h5e::File::ReadOnly);
    herm_matrix_hodlr G2(in, "G/");
    h5e::File out(f2, h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);
    G2.write_checkpoint_hdf5(out, "G/");
  }
  hid_t a = H5Fopen(f1.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), b = H5Fopen(f2.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  int nc, nl;
  check_layouts(a, "checkpoint", &nc, &nl);
  EXPECT_GT(nc, 50);
  EXPECT_GE(nl, 1);
  auto na = datasets(a), nb = datasets(b);
  EXPECT_EQ(na, nb);
  bool deferred = false;
  for(auto &n : na) {
    if(n.find("deferred_") != std::string::npos) deferred = true;
    DsInfo x = info(a, n), y = info(b, n);
    EXPECT_EQ(x.dims, y.dims) << n;
    EXPECT_GT(H5Tequal(x.type, y.type), 0) << n;
    if(n.find("timing") == std::string::npos) EXPECT_TRUE(x.raw == y.raw) << n;
    EXPECT_EQ(x.layout, y.layout) << n;
  }
  EXPECT_TRUE(deferred) << "the test object should hold a block in the deferred form";
  H5Fclose(a);
  H5Fclose(b);
  std::remove(f1.c_str());
  std::remove(f2.c_str());
}
