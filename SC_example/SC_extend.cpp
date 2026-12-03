// SC_extend.x: the SC_example model (SC.cpp: second Born impurity + self-consistent hybridisation, drive phi(t)),
// reduced to what is needed to show how a run is CONTINUED ON A LONGER TIME GRID (doc 12 §6.5).
//
//   usage: SC_extend.x input.inp phi_input.h5 output.h5 checkpoint.h5
//
//   * checkpoint.h5 does not exist: fresh run to __nt= (Matsubara, bootstrap, time stepping), as SC.x.
//   * checkpoint.h5 exists (written by an earlier SC_extend.x run, or by SC.x, with a SMALLER nt; the format is
//     SC_checkpoint.hpp, the state after a finished time step): G and Sigma are read and
//     re-gridded to the __nt= / __nlevel= of input.inp by herm_matrix_hodlr::from_checkpoint_resized, h(t), the dyson
//     solver and the drive are rebuilt for the new nt, and time stepping continues at t = nt_old.
//   * Either way, after the last time step (t = nt-1) and BEFORE the final update_blocks flush, checkpoint.h5 is
//     (re)written: it is the seed for the next extension (runs can be chained: 64 -> 128 -> 256 ...).
//
// Result: if the new grid refines the old one (nt' = 2^m nt, nlevel' = nlevel + m) the extended run is BITWISE identical
// to an uninterrupted run with the new __nt= / __nlevel=; otherwise it agrees to O(svdtol).
// The checkpoint written here holds only what the time stepping reads (no observables; see SC.cpp for those).
#include <cstdio>
#include <iostream>
#include <memory>
#include <string>

#include "h_nessi/read_inputfile.hpp"
#include "h_nessi/herm_matrix_hodlr.hpp"
#include "h_nessi/dyson.hpp"
#include "h_nessi/integration.hpp"
#include "SC_gf2.hpp"
#include "SC_checkpoint.hpp"

using h_nessi::herm_matrix_hodlr;

static void fill_t0_mat(h_nessi::function &phi_func, h_nessi::function &t0_func) {
  t0_func.set_zero();
  const h_nessi::cplx I(0., 1.);
  for(int t = -1; t < t0_func.nt(); t++) {
    t0_func(t, 0, 0) = std::exp(I * phi_func(t, 0, 0));
    t0_func(t, 1, 1) = std::exp(-I * phi_func(t, 0, 0));
  }
}

int main(int argc, char *argv[]) {
  if(argc < 5) {
    std::cerr << "usage: " << argv[0] << " input.inp phi_input.h5 output.h5 checkpoint.h5" << std::endl;
    return 1;
  }
  char *flin = argv[1];
  const std::string phi_path = argv[2], out_path = argv[3], ckpt_path = argv[4];

  // ---------------------------------------------------------------- parameters (as SC.cpp)
  int nt, nlvl, SolverOrder, MatsMaxIter, BootstrapMaxIter, CorrectorSteps, r;
  double svdtol, h, epsdlr, lambda, MatsMaxErr, beta, BootstrapMaxErr, CorrectorMaxErr, phi0, U;
  double svddelta = herm_matrix_hodlr::default_svddelta;
  find_param(flin, "__nt=", nt);
  find_param(flin, "__nlevel=", nlvl);
  find_param(flin, "__svdtol=", svdtol);
  find_param_optional(flin, "__svddelta=", svddelta);
  find_param(flin, "__h=", h);
  find_param(flin, "__SolverOrder=", SolverOrder);
  find_param(flin, "__epsdlr=", epsdlr);
  find_param(flin, "__lambda=", lambda);
  find_param(flin, "__MatsubaraMaxErr=", MatsMaxErr);
  find_param(flin, "__MatsubaraMaxIter=", MatsMaxIter);
  find_param(flin, "__beta=", beta);
  find_param(flin, "__BootstrapMaxIter=", BootstrapMaxIter);
  find_param(flin, "__BootstrapMaxErr=", BootstrapMaxErr);
  find_param(flin, "__CorrectorSteps=", CorrectorSteps);
  find_param(flin, "__CorrectorMaxErr=", CorrectorMaxErr);
  find_param(flin, "__phi0=", phi0);
  find_param(flin, "__U=", U);
  const int size = 2, xi = -1, k = SolverOrder;
  const double mu = 0;
  if(nt <= k) { std::cerr << "SC_extend.x: __nt= must be > __SolverOrder=" << std::endl; return 1; }

  // The drive is needed for the NEW nt: phi(t), t = 0..nt-1 (an extension needs a drive longer than the old run's).
  h5e::File phi_file(phi_path, h5e::File::ReadOnly);
  const h_nessi::DColVector phi_vec = h5e::load<h_nessi::DColVector>(phi_file, "phi");
  if(phi_vec.size() < nt) {
    std::cerr << "SC_extend.x: phi has " << phi_vec.size() << " entries, nt = " << nt << " needs nt" << std::endl;
    return 1;
  }

  h_nessi::dlr_info dlr(r, lambda, epsdlr, beta, size, xi);
  Integration::Integrator I(k);
  h_nessi::SC_gf2 SC_gf2_solver(dlr);

  // h(t), drive phi(t), t0(t) = exp(+-i phi(t)), U(t): all built for the NEW nt
  h_nessi::function Hmf(nt, size, size), phi(nt, 1, 1), t0_func(nt, size, size), U_func(nt, 1, 1);
  for(int t = 0; t < nt; t++) phi(t, 0, 0) = phi0 * phi_vec(t);
  phi(-1, 0, 0) = phi(0, 0, 0);
  fill_t0_mat(phi, t0_func);
  U_func.set_constant(U);

  std::unique_ptr<herm_matrix_hodlr> G_p, S_p;
  std::unique_ptr<h_nessi::dyson> dyson_p;
  // the parameters of this run, as stored in the checkpoint (SC_checkpoint.hpp)
  sc_ckpt::params run_params;
  run_params.nt = nt; run_params.nlvl = nlvl; run_params.SolverOrder = k; run_params.CorrectorSteps = CorrectorSteps;
  run_params.svdtol = svdtol; run_params.svddelta = svddelta; run_params.h = h; run_params.beta = beta;
  run_params.U = U; run_params.phi0 = phi0; run_params.epsdlr = epsdlr; run_params.lambda = lambda;
  run_params.CorrectorMaxErr = CorrectorMaxErr;
  run_params.phi_hash = sc_ckpt::drive_hash(phi_vec, nt);
  const bool extend = sc_ckpt::file_exists(ckpt_path);

  if(extend) {
    // ============================================================ continue from the checkpoint on the new grid
    h5e::File ck(ckpt_path, h5e::File::ReadOnly);
    // the model, time step, DLR basis and the drive on t < nt_old must be those of the checkpointed run (nt and
    // nlevel may change; svdtol / svddelta are taken from the checkpoint)
    sc_ckpt::params ckp;
    std::string why;
    if(!ckp.read(ck, &why)) {
      std::cerr << "SC_extend.x: checkpoint " << ckpt_path << " is " << why << std::endl;
      return 1;
    }
    // (a new nt that does not exceed the checkpointed time step is refused by from_checkpoint_resized below)
    if(!ckp.compatible_model(run_params) || ckp.nt > (int)phi_vec.size() ||
       ckp.phi_hash != sc_ckpt::drive_hash(phi_vec, ckp.nt)) {
      std::cerr << "SC_extend.x: " << ckpt_path << " was written with another h / beta / U / phi0 / SolverOrder / DLR "
                << "basis or drive" << std::endl;
      return 1;
    }
    run_params.svdtol = ckp.svdtol;
    run_params.svddelta = ckp.svddelta;
    // G and Sigma re-gridded to (nt, nlevel). svdtol / svddelta are those of the checkpoint (the __svdtol= line is not
    // used here; an override would be an explicit extra argument and is never bitwise). Throws a
    // precondition_error with a message if nt is not larger than the checkpointed time step.
    herm_matrix_hodlr::resize_report rep;
    try {
      G_p = std::make_unique<herm_matrix_hodlr>(herm_matrix_hodlr::from_checkpoint_resized(ck, "G/", nt, nlvl, &rep));
      S_p = std::make_unique<herm_matrix_hodlr>(herm_matrix_hodlr::from_checkpoint_resized(ck, "S/", nt, nlvl));
    } catch(const h_nessi::precondition_error &e) {
      std::cerr << "SC_extend.x: cannot continue from " << ckpt_path << ": " << e.what() << std::endl;
      return 1;
    }
    // dyson: built for the new nt (keeps the timing rows of the checkpoint); its LU cache is rebuilt lazily
    dyson_p = std::make_unique<h_nessi::dyson>(ck, "dyson/", dlr, nt);
    // h(t) of the finished steps (Fock term, computed by the old run); slices >= nt_old are filled by the time steps
    h_nessi::function Hold(ck, "hmf/");
    for(int t = -1; t < Hold.nt(); t++) Hmf.get_map(t) = Hold.get_map(t);
    std::cout << "Extension: " << ckpt_path << " (G up to t = " << G_p->tstp() << ") -> nt = " << nt
              << ", nlevel = " << nlvl << ": " << rep.copied_blocks << " blocks copied, " << rep.rebuilt_blocks
              << " rebuilt, " << (rep.lossless ? "bitwise continuation" : "continuation accurate to O(svdtol)")
              << std::endl;
  } else {
    // ============================================================ fresh start (as SC.cpp)
    dyson_p = std::make_unique<h_nessi::dyson>(nt, size, k, dlr, /*rho_version=*/1, /*profile=*/true);
    G_p = std::make_unique<herm_matrix_hodlr>(nt, r, nlvl, svdtol, size, size, xi, k, svddelta);
    S_p = std::make_unique<herm_matrix_hodlr>(nt, r, nlvl, svdtol, size, size, xi, k, svddelta);
    herm_matrix_hodlr &G = *G_p, &S = *S_p;
    h_nessi::dyson &dyson = *dyson_p;
    G.set_tstp_zero(-1);
    // Matsubara (with a small symmetry-breaking seed eta in the first iterations)
    const double eta = 0.0001;
    const int eta_steps = 5;
    bool conv = false;
    for(int iter = 0; iter < MatsMaxIter && !conv; iter++) {
      S.set_tstp_zero(-1);
      SC_gf2_solver.solve_Delta(-1, t0_func, G, S);
      SC_gf2_solver.solve_Sigma(-1, U_func, G, S);
      SC_gf2_solver.solve_Sigma_Fock(-1, U_func, G, Hmf);
      if(iter < eta_steps) { Hmf(-1, 0, 1) += eta; Hmf(-1, 1, 0) += eta; }
      conv = dyson.dyson_mat(G, mu, Hmf, S, false) < MatsMaxErr && iter > eta_steps + 5;
    }
    if(!conv) { std::cerr << "SC_extend.x: Matsubara not converged" << std::endl; return 1; }
    G.initGMConvTensor(dlr);
    // bootstrap t = 0..k (time-translation invariant start)
    for(int t = 0; t <= k; t++) Hmf.get_map(t) = Hmf.get_map(-1);
    h_nessi::ZMatrix rhoIC(size, size);
    G.density_matrix(-1, dlr, rhoIC);
    dyson.green_from_H_dm(G, mu, Hmf.get_map(-1), rhoIC, h, k);
    conv = false;
    for(int iter = 0; iter < BootstrapMaxIter && !conv; iter++) {
      for(int t = 0; t <= k; t++) {
        S.set_tstp_zero(t);
        SC_gf2_solver.solve_Delta(t, t0_func, G, S);
        SC_gf2_solver.solve_Sigma(t, U_func, G, S);
      }
      conv = dyson.dyson_start(G, mu, Hmf, S, I, h) < BootstrapMaxErr;
    }
    if(!conv) { std::cerr << "SC_extend.x: bootstrap not converged" << std::endl; return 1; }
    // Sigma(t <= k) from the converged G, as in SC.cpp (where its observables re-evaluate it): SC_extend.x and SC.x
    // then follow the same trajectory bitwise, and either one's checkpoint can be continued by the other
    for(int t = 0; t <= k; t++) {
      S.set_tstp_zero(t);
      SC_gf2_solver.solve_Delta(t, t0_func, G, S);
      SC_gf2_solver.solve_Sigma(t, U_func, G, S);
    }
  }
  herm_matrix_hodlr &G = *G_p, &S = *S_p;
  h_nessi::dyson &dyson = *dyson_p;

  // ================================================================ time stepping
  // The objects are in the state "after time step t_start-1": rows 0..t_start-1 are final, the last k+1 of them are
  // still in the window (G.tstp() = t_start-1). This holds for the fresh start (t_start = k+1) and for the extension
  // (the checkpoint below is written in this state), so the loop is the same: every step begins with update_blocks.
  const int t_start = G.tstp() + 1;
  for(int tstp = t_start; tstp < nt; tstp++) {
    G.update_blocks(I);   // archive the oldest window row, free its slot for row tstp
    S.update_blocks(I);
    dyson.extrapolate(G, I);   // initial guess for row tstp
    for(int iter = 0; iter < CorrectorSteps; iter++) {
      SC_gf2_solver.solve_Sigma_Fock(tstp, U_func, G, Hmf);
      S.set_tstp_zero(tstp);
      SC_gf2_solver.solve_Delta(tstp, t0_func, G, S);
      SC_gf2_solver.solve_Sigma(tstp, U_func, G, S);
      if(dyson.dyson_timestep(tstp, G, mu, Hmf.ptr(0), S, I, h) < CorrectorMaxErr) break;
    }
    // Sigma and h consistent with the final G of this step (as SC.cpp after its observables)
    S.set_tstp_zero(tstp);
    SC_gf2_solver.solve_Delta(tstp, t0_func, G, S);
    SC_gf2_solver.solve_Sigma(tstp, U_func, G, S);
    SC_gf2_solver.solve_Sigma_Fock(tstp, U_func, G, Hmf);
  }

  // ================================================================ checkpoint: seed for the next extension
  // Written after the last step and BEFORE the flush below, so that the next extension keeps the TSVD state of the
  // unfinished blocks exactly (bitwise continuation). Replaced atomically (SC_checkpoint.hpp).
  sc_ckpt::atomic_write(ckpt_path, [&](h5e::File &f) {
    sc_ckpt::write_core(f, G, S, dyson, Hmf, run_params, nt - 1);
    sc_ckpt::mark_complete(f);
  });

  // ================================================================ flush the window, write the output
  for(int t = 0; t <= k; t++) {
    G.update_blocks(I);
    S.update_blocks(I);
  }
  h5e::File out(out_path, h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);
  G.write_to_hdf5(out, "G/");
  G.write_rho_to_hdf5(out, "/rho/", dlr);
  G.write_GR0_to_hdf5(out, "G");
  G.write_GL0_to_hdf5(out, "G");
  Hmf.write_to_hdf5(out, "hmf");
  std::cout << "SC_extend.x: nt = " << nt << " done, output " << out_path << ", checkpoint " << ckpt_path << std::endl;
  return 0;
}
