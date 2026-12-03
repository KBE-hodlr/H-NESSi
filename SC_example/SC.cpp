#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <csignal>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <complex>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <string>
#include <vector>


// contour library headers
#include "h_nessi/read_inputfile.hpp"
#include "h_nessi/herm_matrix_hodlr.hpp"
#include "h_nessi/dyson.hpp"
#include "h_nessi/integration.hpp"
#include "SC_gf2.hpp"
#include "SC_checkpoint.hpp"   // checkpoint format shared with SC_extend.cpp

void fill_t0_mat(h_nessi::function &phi_func, h_nessi::function &t0_func) {
  t0_func.set_zero();
  h_nessi::cplx I = h_nessi::cplx(0.,1.);
  for(int tstp = -1; tstp < t0_func.nt(); tstp++) {
    t0_func(tstp,0,0) = std::exp( I * phi_func(tstp,0,0));
    t0_func(tstp,1,1) = std::exp(-I * phi_func(tstp,0,0));
  }
}

//==============================================================================
//   checkpoint / restart helpers (example level; the checkpoint format itself is in SC_checkpoint.hpp)
//==============================================================================
namespace {

volatile std::sig_atomic_t g_stop_signal = 0;
extern "C" void sc_on_signal(int s) { g_stop_signal = s; }

// peak / current resident set size (kB) of this process, from /proc/self/status (0 if unavailable)
long proc_status_kb(const char *key) {
  std::ifstream s("/proc/self/status");
  std::string line;
  while(std::getline(s, line))
    if(line.rfind(key, 0) == 0) return std::atol(line.c_str() + std::strlen(key));
  return 0;
}

double now_epoch() {
  return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

}  // namespace


//==============================================================================
//         main program
//==============================================================================
int main(int argc, char *argv[]){

  // Hodlr parameters
  int nlvl;
  double svdtol;
  int nt;
  double h;
  int SolverOrder;

  if(argc < 4) {
    std::cerr << "usage: " << argv[0] << " input.inp output.h5 phi_input.h5 [checkpoint.h5]" << std::endl;
    std::cerr << "  with checkpoint.h5: restart from it if it exists, and write checkpoints to it (see README.txt)"
              << std::endl;
    return 1;
  }
  char* flin;
  flin=argv[1];
  find_param(flin,"__nlevel=",nlvl);
  find_param(flin,"__svdtol=",svdtol);
  // optional TSVD safety factor (WP-H, doc 12 §4.3): library default if the input file has no __svddelta= line
  double svddelta = h_nessi::herm_matrix_hodlr::default_svddelta;
  find_param_optional(flin,"__svddelta=",svddelta);
  find_param(flin,"__nt=",nt);
  find_param(flin,"__h=",h);
  find_param(flin,"__SolverOrder=",SolverOrder);
  // The bootstrap fills t = 0..SolverOrder, and the efield stencil and the Gregory weights of order k read k+1 grid
  // points, so at least SolverOrder+1 time steps are needed.
  if(nt <= SolverOrder) {
    std::cerr << "SC.x: __nt= " << nt << " must be > __SolverOrder= " << SolverOrder << std::endl;
    return 1;
  }

  // ---- checkpoint / stop control (all optional; without them the program behaves as before) ----
  //  __nt_stop=         propagate only time steps t < nt_stop (nt_stop <= nt; default nt). The HODLR geometry is the
  //                     one of __nt=, so a run with nt_stop < nt can later be extended up to nt from its checkpoint.
  //                     A run that ends at nt_stop < nt writes the observables (not G) to output.h5.
  //  __ckpt_interval=   seconds of wall time between periodic checkpoints (default 14400 = 4 h; 0 = none)
  //  __ckpt_lead=       seconds before the deadline (env HNESSI_DEADLINE or SLURM_JOB_END_TIME, epoch s) at which the
  //                     final checkpoint is written and the run stops with exit code 99 (default 900)
  //  __stop_tstp=       write the checkpoint after time step stop_tstp and exit 99 (deterministic; restart tests)
  //  __ckpt_keep_prev=  1: keep the previous checkpoint as <checkpoint>.prev (default 0: the new checkpoint is verified
  //                     before it atomically replaces the old one, so a second copy only guards against undetected damage)
  int nt_stop = nt, stop_tstp = -1, ckpt_keep_prev = 0;
  double ckpt_interval = 14400., ckpt_lead = 900.;
  find_param_optional(flin,"__nt_stop=",nt_stop);
  find_param_optional(flin,"__ckpt_interval=",ckpt_interval);
  find_param_optional(flin,"__ckpt_lead=",ckpt_lead);
  find_param_optional(flin,"__stop_tstp=",stop_tstp);
  find_param_optional(flin,"__ckpt_keep_prev=",ckpt_keep_prev);
  if(nt_stop <= SolverOrder || nt_stop > nt) {
    std::cerr << "SC.x: __nt_stop= " << nt_stop << " must satisfy SolverOrder < nt_stop <= nt = " << nt << std::endl;
    return 1;
  }
  const std::string ckpt_path = argc >= 5 ? std::string(argv[4]) : std::string();
  const bool use_ckpt = !ckpt_path.empty();
  std::string obs_path;   // observables snapshot written with every checkpoint: <checkpoint stem>_obs.h5
  if(use_ckpt) {
    std::string stem = ckpt_path;
    if(stem.size() > 3 && stem.compare(stem.size()-3, 3, ".h5") == 0) stem.resize(stem.size()-3);
    obs_path = stem + "_obs.h5";
  }
  double deadline = 0;   // epoch seconds; 0 = none
  if(const char *e = std::getenv("HNESSI_DEADLINE")) deadline = std::atof(e);
  else if(const char *e2 = std::getenv("SLURM_JOB_END_TIME")) deadline = std::atof(e2);
  if(use_ckpt) {   // without a checkpoint file the signals keep their default action (as before)
    std::signal(SIGUSR1, sc_on_signal);   // sbatch --signal=USR1@<lead> (or B:USR1 forwarded by the batch script)
    std::signal(SIGTERM, sc_on_signal);   // scancel / preemption: same path (Slurm sends SIGKILL after KillWait)
  }
  const auto t_prog_start = std::chrono::steady_clock::now();

  // DLR parameters
  double epsdlr, lambda, MatsMaxErr, beta;
  int MatsMaxIter, r;

  find_param(flin,"__epsdlr=",epsdlr);
  find_param(flin,"__lambda=",lambda);
  find_param(flin,"__MatsubaraMaxErr=",MatsMaxErr);
  find_param(flin,"__MatsubaraMaxIter=",MatsMaxIter);
  find_param(flin,"__beta=",beta);

  // Timestepping Parameters
  int BootstrapMaxIter, CorrectorSteps;
  double BootstrapMaxErr, CorrectorMaxErr;
  double phi0, U;
  int size = 2, size2 = 4, xi = -1;

  find_param(flin,"__BootstrapMaxIter=",BootstrapMaxIter);
  find_param(flin,"__BootstrapMaxErr=",BootstrapMaxErr);
  find_param(flin,"__CorrectorSteps=",CorrectorSteps);
  find_param(flin,"__CorrectorMaxErr=",CorrectorMaxErr);
  find_param(flin,"__phi0=",phi0);
  find_param(flin,"__U=",U);

  h_nessi::cplx cplxi = h_nessi::cplx(0.,1.);

  // Read the drive phi (argv[3]) before allocating anything large.
  // B24: phi(t) is read for t = 0..nt-1, so the file must hold at least nt entries
  h5e::File phi_file(argv[3]);
  h_nessi::DColVector phi_vec = h5e::load<h_nessi::DColVector>(phi_file, "phi");
  if(phi_vec.size() < nt) {
    std::cerr << "SC.x: the dataset \"phi\" in " << argv[3] << " has " << phi_vec.size()
              << " entries, but nt = " << nt << " needs at least nt entries (phi(t), t = 0..nt-1). "
              << "Reduce __nt= or provide a longer phi." << std::endl;
    return 1;
  }
  // the parameters of this run, as stored in a checkpoint (SC_checkpoint.hpp)
  sc_ckpt::params run_params;
  run_params.nt = nt; run_params.nlvl = nlvl; run_params.SolverOrder = SolverOrder;
  run_params.CorrectorSteps = CorrectorSteps; run_params.svdtol = svdtol; run_params.svddelta = svddelta;
  run_params.h = h; run_params.beta = beta; run_params.U = U; run_params.phi0 = phi0; run_params.epsdlr = epsdlr;
  run_params.lambda = lambda; run_params.CorrectorMaxErr = CorrectorMaxErr;
  run_params.phi_hash = sc_ckpt::drive_hash(phi_vec, nt);

  // Restart?
  const bool restart = use_ckpt && sc_ckpt::file_exists(ckpt_path);
  std::unique_ptr<h5e::File> ck_in;
  if(restart) {
    ck_in = std::make_unique<h5e::File>(ckpt_path, h5e::File::ReadOnly);
    // the checkpoint must be complete and belong to this calculation (all parameters that change the result; a
    // checkpoint of another nt / nlevel is continued by SC_extend.x, see README.txt)
    sc_ckpt::params ck;
    std::string why = "written with different parameters / drive";
    if(!ck.read(*ck_in, &why) || !ck.same_run(run_params)) {
      std::cerr << "SC.x: checkpoint " << ckpt_path << " is " << why << "; refusing to restart (move it away to start "
                << "fresh" << (ck.nt != nt || ck.nlvl != nlvl ? ", or continue it on the new grid with SC_extend.x" : "")
                << ")" << std::endl;
      return 1;
    }
  }

  // Dyson
  int rho_version = 1;
  h_nessi::dlr_info dlr(r, lambda, epsdlr, beta, size, xi);
  Integration::Integrator I(SolverOrder);
  std::unique_ptr<h_nessi::dyson> dyson_p = restart
      ? std::make_unique<h_nessi::dyson>(*ck_in, "dyson/", dlr)
      : std::make_unique<h_nessi::dyson>(nt, size, SolverOrder, dlr, rho_version, /*profile=*/true);
  h_nessi::dyson &dyson_sol = *dyson_p;


  // Initialize Green's function storage (restart: from the checkpoint)
  std::unique_ptr<h_nessi::herm_matrix_hodlr> G_p, DPS_p;
  if(restart) {
    G_p = std::make_unique<h_nessi::herm_matrix_hodlr>(*ck_in, "G/");
    DPS_p = std::make_unique<h_nessi::herm_matrix_hodlr>(*ck_in, "S/");
  } else {
    G_p = std::make_unique<h_nessi::herm_matrix_hodlr>(nt, r, nlvl, svdtol, size, size, xi, SolverOrder, svddelta);
    DPS_p = std::make_unique<h_nessi::herm_matrix_hodlr>(nt, r, nlvl, svdtol, size, size, xi, SolverOrder, svddelta);
    G_p->set_tstp_zero(-1);
    DPS_p->set_tstp_zero(-1);
  }
  h_nessi::herm_matrix_hodlr &G = *G_p;
  h_nessi::herm_matrix_hodlr &DeltaPlusSigma = *DPS_p;

  // Self Energy evaluator
  h_nessi::SC_gf2 SC_gf2_solver(dlr);

  // Time dependent hamiltonian storage
  double mu = 0;
  h_nessi::function Hmf(nt, size, size);
  h_nessi::function phi(nt, 1, 1);
  h_nessi::function U_func(nt, 1, 1);
  h_nessi::function t0_func(nt, size, size);
  // Observables: complex 1x1 functions, t = -1..nt-1 (t = -1 is not computed and stays 0). Nambu traces (= sum over
  // both spins). The conventions were fixed by energy conservation (WP8): with them
  //   energy_total(t) - energy_total(0) = energy_deposited(t)
  // holds to the discretisation error of the solver (O(h^{k+1}); see the ctest ScExampleEnergyBalance).
  //  current(t)          j(t) = Im Tr[sigma_z (Gamma_L - Gamma_R)](t), Gamma_{R/L}(t) = -i[G * Delta_{L/R}]^<(t,t)
  //                      (thesis Eqs. 6.14-6.15 = paper Eqs. 18-19, with their crossed R/L labels, which are intended).
  //                      Delta_R = 1/2 t0 s G s t0^*, Delta_L = 1/2 t0^* s G s t0 (SC_gf2.cpp, paper Eq. 13), so
  //                      current = Tr[sigma_z (-i)[G*(Delta_R - Delta_L)]^<]; physical value = IMAGINARY part.
  //  efield(t)           E_P(t) = d phi(t)/dt (pump field; phi = A is the Peierls phase of t0, Eqs. 14-15; same sign as the
  //                      dataset "E" = d phi/dt in phi_input.h5). Degree-k polynomial derivative on the time grid.
  //  energy_deposited(t) E^j(t) = int_0^t E_P(s) j(s) ds (thesis Eq. 6.17), Gregory quadrature of order k.
  //  energy_hf(t)        (1/2) Tr[rho(t) Sigma^HF(t)] = (1/2) Tr[rho(t) Hmf(t)] (Galitskii-Migdal HF part, thesis Eq. 4.29
  //                      with h = 0 in the impurity; the diagonal Hartree term is cancelled by mu at half filling and
  //                      omitted, as in Hmf).
  //  energy_corr(t)      (1/2) Im Tr[Sigma_2B * G]^<(t,t) (Galitskii-Migdal correlation part, thesis Eq. 4.29 with
  //                      Sigma~ = Sigma_2B).
  //  energy_hyb(t)       Im Tr[Delta * G]^<(t,t) WITHOUT a factor 1/2: Delta is the lattice hopping (one-body), whose
  //                      energy Tr[rho h_kin] enters Eq. 4.29 fully (1/2 Tr[rho(h+eps)]). Paper Eq. 20 prints 1/2.
  //  energy_total(t)     energy_hf + energy_corr + energy_hyb.
  // For the energies the physical value is the REAL part (Re Tr[-i X]^< = Im Tr[X]^<); efield, energy_deposited are real.
  h_nessi::function current(nt, 1, 1);
  h_nessi::function efield(nt, 1, 1);
  h_nessi::function energy_deposited(nt, 1, 1);
  h_nessi::function energy_hf(nt, 1, 1);
  h_nessi::function energy_corr(nt, 1, 1);
  h_nessi::function energy_hyb(nt, 1, 1);
  h_nessi::function energy_total(nt, 1, 1);
  h_nessi::ZMatrix Jintres(2,2);
  // per-step diagnostics (example level): corrector iterations and wall seconds of time step t (0 for t <= k)
  std::vector<int> diag_niter(nt, 0);
  std::vector<double> diag_step_seconds(nt, 0.);
  double wall_before = 0;   // wall seconds of the earlier pieces of a restarted run
  int n_restarts = 0;

  // Fill phi (phi0 * phi_vec), U, t0
  for(int t = 0; t < nt; t++) phi(t,0,0) = phi0 * phi_vec(t);
  phi(-1,0,0) = phi(0,0,0);
  fill_t0_mat(phi, t0_func);
  U_func.set_constant(U);

  int t_start = SolverOrder + 1;   // first time step of the time-stepping loop

  if(restart) {
    // state of the uninterrupted run after its time step tdone: G, Sigma (above), Hmf, the per-step observables and
    // the dyson object (timings; its LU cache is rebuilt lazily, bitwise identically). The step-matrix contract of
    // the dyson class (h(t), Sigma^R(t,t) final once step t is done) holds since Hmf and Sigma are restored exactly.
    Hmf = h_nessi::function(*ck_in, "hmf/");
    current = h_nessi::function(*ck_in, "obs/current/");
    energy_hyb = h_nessi::function(*ck_in, "obs/energy_hyb/");
    energy_corr = h_nessi::function(*ck_in, "obs/energy_corr/");
    diag_niter = ck_in->getDataSet("diag/niter").read<std::vector<int>>();
    diag_step_seconds = ck_in->getDataSet("diag/step_seconds").read<std::vector<double>>();
    wall_before = ck_in->getDataSet("meta/wall_seconds").read<double>();
    n_restarts = ck_in->getDataSet("meta/n_restarts").read<int>() + 1;
    const int tdone = ck_in->getDataSet("meta/tdone").read<int>();
    t_start = tdone + 1;
    if(G.tstpmk() + G.k() + 1 != t_start || DeltaPlusSigma.tstpmk() + DeltaPlusSigma.k() + 1 != t_start ||
       G.nt() != nt || G.nlvl() != nlvl) {
      std::cerr << "SC.x: inconsistent checkpoint (tdone = " << tdone << ", G window " << G.tstpmk() << ")" << std::endl;
      return 1;
    }
    ck_in.reset();   // close the checkpoint before it may be replaced
    std::cout << "Restart " << n_restarts << " from checkpoint " << ckpt_path << ": continuing at tstp = " << t_start
              << " (t = " << t_start * h << ")" << std::endl;
  } else {

  // Optional continuation seed (beta sweeps): env SC_SEED_MAT=<output.h5 of an earlier run with the same DLR lambda and
  // eps> starts the Matsubara iteration from its G^M (dataset /G/mat, values at the DLR nodes tau_i = beta x_i, which
  // depend only on lambda and eps, so a solution at a neighbouring beta is a valid starting point)
  if(const char *seed = std::getenv("SC_SEED_MAT")) {
    h5e::File sf(seed, h5e::File::ReadOnly);
    auto ds = sf.getDataSet("/G/mat");
    const auto dims = ds.getDimensions();
    if(dims.size() != 3 || (int)dims[0] != r || (int)dims[1] != size || (int)dims[2] != size) {
      std::cerr << "SC.x: SC_SEED_MAT " << seed << ": /G/mat has the wrong shape (DLR rank r = " << r << ")" << std::endl;
      return 1;
    }
    std::vector<double> m((size_t)r * size * size);
    ds.read_raw(m.data());
    std::copy(m.begin(), m.end(), G.matptr(0));
    std::cout << "Matsubara iteration seeded from " << seed << std::endl;
  }

  // Do Matsubara iterations
  bool matsubara_converged = false;
  double MatErr = 0;
  // symmetry-breaking seed added to the off-diagonal Fock term in the first eta_steps iterations (optional input
  // __eta= / __eta_steps=; near T_c the default seed can decay into the normal-state solution, see the beta sweep)
  double eta = 0.0001;
  int eta_steps = 5;
  find_param_optional(flin,"__eta=",eta);
  find_param_optional(flin,"__eta_steps=",eta_steps);
  for(int iter = 0; iter < MatsMaxIter; iter++) {
    // Reset Self-Energy
    DeltaPlusSigma.set_tstp_zero(-1);

    // Evaluate Delta
    SC_gf2_solver.solve_Delta(-1, t0_func, G, DeltaPlusSigma);

    // Evaluate Sigma
    SC_gf2_solver.solve_Sigma(-1, U_func, G, DeltaPlusSigma);

    // Evaluate Hmf
    SC_gf2_solver.solve_Sigma_Fock(-1, U_func, G, Hmf);
    if(iter < eta_steps) {
      Hmf(-1,0,1) += eta;
      Hmf(-1,1,0) += eta;
    }

    // Solve for G
    MatErr = dyson_sol.dyson_mat(G, mu, Hmf, DeltaPlusSigma, false);
    std::cout << "Matsubara Iteration: " << iter << " Error: " << MatErr << std::endl;

    if(MatErr < MatsMaxErr && iter > eta_steps + 5) {
      matsubara_converged = true;
      std::cout << "Matsubara Iteration Converged after " << iter << " iterations.  Error: " << MatErr << std::endl;
      break;
    }
  }
  if(!matsubara_converged) {
    std::cout << "Matsubara Iteration did not converge!  Final error was " << MatErr << std::endl;
    exit(1);
  }

  // Matsubara is converged, we set the convolution tensor
  G.initGMConvTensor(dlr);

  // Set hmf for first k timesteps.  This is done as we assume TTI
  for(int tstp = 0; tstp <= SolverOrder; tstp++) {
    Hmf.get_map(tstp) = Hmf.get_map(-1);
  }

  // Use hmf to calculate HF GF
  h_nessi::ZMatrix rhoIC(size, size);
  G.density_matrix(-1, dlr, rhoIC);
  dyson_sol.green_from_H_dm(G, mu, Hmf.get_map(-1), rhoIC, h, SolverOrder);

	// Self Consistency for bootstrapping
  bool bootstrap_converged = false;
  double boot_last_err = 0;
  for(int iter = 0; iter < BootstrapMaxIter; iter++) {

    // Evaluate Self-Energy
    // No need to do HF, as we assume TTI
    for(int tstp = 0; tstp <= SolverOrder; tstp++) {
    	DeltaPlusSigma.set_tstp_zero(tstp);
      SC_gf2_solver.solve_Delta(tstp, t0_func, G, DeltaPlusSigma);
      SC_gf2_solver.solve_Sigma(tstp, U_func, G, DeltaPlusSigma);
    }

    // Solve Dyson
    double err = dyson_sol.dyson_start(G, mu, Hmf, DeltaPlusSigma, I, h);

    std::cout << "Bootstrap iteration " << iter << " Error: " << err << std::endl;
    boot_last_err = err;

    if(err < BootstrapMaxErr) {
      std::cout << "Bootstrap Converged" << std::endl;
      bootstrap_converged = true;
      break;
    }
  }

  if(!bootstrap_converged) {
    std::cout << "Bootstrap did not converge in BootstrapMaxIter = " << BootstrapMaxIter << " iterations!  Final error was "
              << boot_last_err << " (BootstrapMaxErr = " << BootstrapMaxErr << ")" << std::endl;
    exit(1);
  }

  // Current (see the declaration of `current`): J = -i[G*(Delta_L - Delta_R)]^<, j = Im Tr[sigma_z (-J)]
  for(int tstp = 0; tstp <= SolverOrder; tstp++) {
    DeltaPlusSigma.set_tstp_zero(tstp);
    SC_gf2_solver.solve_Delta_LmR(tstp, t0_func, G, DeltaPlusSigma);
  }
  for(int tstp = 0; tstp <= SolverOrder; tstp++) {
    dyson_sol.gamma_integral(tstp, G, DeltaPlusSigma, h, I, Jintres.data());
    current(tstp,0,0) = Jintres(1,1) - Jintres(0,0);
  }

  // Hybridization energy: Delta only, Tr[-i(Delta*G)^<] (no factor 1/2)
  for(int tstp = 0; tstp <= SolverOrder; tstp++) {
    DeltaPlusSigma.set_tstp_zero(tstp);
    SC_gf2_solver.solve_Delta(tstp, t0_func, G, DeltaPlusSigma);
  }
  for(int tstp = 0; tstp <= SolverOrder; tstp++) {
    dyson_sol.gamma_integral(tstp, DeltaPlusSigma, G, h, I, Jintres.data());
    energy_hyb(tstp,0,0) = Jintres(0,0) + Jintres(1,1);
  }

  // Next add in Sigma_2B: correlation energy (1/2) Tr[-i(Sigma_2B*G)^<] = (1/2)(Tr[-i((Delta+Sigma_2B)*G)^<] - energy_hyb)
  for(int tstp = 0; tstp <= SolverOrder; tstp++) {
    SC_gf2_solver.solve_Sigma(tstp, U_func, G, DeltaPlusSigma);
  }
  for(int tstp = 0; tstp <= SolverOrder; tstp++) {
    dyson_sol.gamma_integral(tstp, DeltaPlusSigma, G, h, I, Jintres.data());
    energy_corr(tstp,0,0) = 0.5 * (Jintres(0,0) + Jintres(1,1) - energy_hyb(tstp,0,0));
  }

  }   // fresh start (Matsubara + bootstrap)

  // Pump field E_P = d phi/dt: derivative of the degree-k interpolating polynomial through k+1 grid points around t
  // (centred where possible). Depends only on phi: computed for all t up front (needed by the snapshots).
  {
    const int k = SolverOrder;
    for(int tstp = 0; tstp < nt; tstp++) {
      int start = std::min(std::max(tstp - k/2, 0), nt - 1 - k);
      double d = 0;
      for(int l = 0; l <= k; l++) d += I.poly_diff(tstp - start, l) * phi(start + l, 0, 0).real();
      efield(tstp,0,0) = d / h;
    }
  }
  // HF energy (1/2) Tr[rho(t) Hmf(t)], total energy and the deposited energy E^j(t) = int_0^t E_P j (Gregory weights of
  // order k) for t = 0..tlast (all rows t <= tlast must be done). Same formulas as before the restart support.
  auto compute_derived = [&](int tlast) {
    h_nessi::ZMatrix rho_t(size, size);
    for(int tstp = 0; tstp <= tlast; tstp++) {
      G.density_matrix(tstp, dlr, rho_t);
      energy_hf(tstp,0,0) = 0.5 * (rho_t * Hmf.get_map(tstp)).trace();
      energy_total(tstp,0,0) = energy_hf(tstp,0,0) + energy_corr(tstp,0,0) + energy_hyb(tstp,0,0);
    }
    const int k = SolverOrder;
    for(int tstp = 0; tstp <= tlast; tstp++) {
      double e = 0;
      for(int j = 0; j <= std::max(tstp, k); j++)
        e += I.gregory_weights(tstp, j) * efield(j,0,0).real() * current(j,0,0).imag();
      energy_deposited(tstp,0,0) = h * e;
    }
  };
  // rho(t) for t = -1..tlast as (tlast+2) x 2 x 2 (index 0 = Matsubara, t = -1), the layout of write_rho_to_hdf5
  auto write_rho_upto = [&](h5e::File &f, const std::string &label, int tlast) {
    std::vector<h_nessi::cplx> buf((size_t)(tlast + 2) * size * size);
    h_nessi::ZMatrix rho(size, size);
    for(int i = -1; i <= tlast; i++) {
      G.density_matrix(i, dlr, rho);
      h_nessi::ZMatrixMap(buf.data() + (size_t)(i+1)*size*size, size, size) = rho;
    }
    std::array<size_t, 3> shape = {(size_t)(tlast + 2), (size_t)size, (size_t)size};
    h_nessi::detail::h5create<h_nessi::cplx>(f, label, shape).write_raw(buf.data());
  };
  // first tlast+2 entries (t = -1..tlast) of a 1x1 function as a complex vector
  auto fvec = [&](h_nessi::function &fn, int tlast) {
    std::vector<h_nessi::cplx> v((size_t)(tlast + 2));
    for(int t = -1; t <= tlast; t++) v[t+1] = fn(t,0,0);
    return v;
  };
  auto wall_now = [&]() {
    return wall_before + std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prog_start).count();
  };
  // Observables snapshot for analysis while the run is going (rho(t), energies, current, field, diagnostics up to tlast)
  auto write_observables = [&](h5e::File &f, int tlast) {
    compute_derived(tlast);
    write_rho_upto(f, "/rho", tlast);
    h_nessi::detail::h5dump(f, "/tdone", tlast);
    h_nessi::detail::h5dump(f, "/h", h);
    h_nessi::detail::h5dump(f, "/nt", nt);
    h_nessi::detail::h5dump(f, "/phi0", phi0);
    h_nessi::detail::h5dump(f, "/current", fvec(current, tlast));
    h_nessi::detail::h5dump(f, "/efield", fvec(efield, tlast));
    h_nessi::detail::h5dump(f, "/energy_deposited", fvec(energy_deposited, tlast));
    h_nessi::detail::h5dump(f, "/energy_hf", fvec(energy_hf, tlast));
    h_nessi::detail::h5dump(f, "/energy_corr", fvec(energy_corr, tlast));
    h_nessi::detail::h5dump(f, "/energy_hyb", fvec(energy_hyb, tlast));
    h_nessi::detail::h5dump(f, "/energy_total", fvec(energy_total, tlast));
    h_nessi::detail::h5dump(f, "/phi", fvec(phi, tlast));
    h_nessi::detail::h5dump(f, "/diag/niter", std::vector<int>(diag_niter.begin(), diag_niter.begin() + tlast + 1));
    h_nessi::detail::h5dump(f, "/diag/step_seconds",
                            std::vector<double>(diag_step_seconds.begin(), diag_step_seconds.begin() + tlast + 1));
    h_nessi::detail::h5dump(f, "/diag/wall_seconds", wall_now());
    h_nessi::detail::h5dump(f, "/diag/n_restarts", n_restarts);
    h_nessi::detail::h5dump(f, "/diag/mem_G_GB", G.get_memory_usage(false));
    h_nessi::detail::h5dump(f, "/diag/mem_S_GB", DeltaPlusSigma.get_memory_usage(false));
    h_nessi::detail::h5dump(f, "/diag/VmHWM_kB", proc_status_kb("VmHWM:"));
  };
  // Checkpoint after time step tdone: everything the next time step reads
  auto write_checkpoint = [&](int tdone) {
    const auto c0 = std::chrono::steady_clock::now();
    sc_ckpt::atomic_write(ckpt_path, [&](h5e::File &f) {
      sc_ckpt::write_core(f, G, DeltaPlusSigma, dyson_sol, Hmf, run_params, tdone);   // what SC_extend.x reads
      current.write_checkpoint_hdf5(f, "obs/current/");
      energy_hyb.write_checkpoint_hdf5(f, "obs/energy_hyb/");
      energy_corr.write_checkpoint_hdf5(f, "obs/energy_corr/");
      h_nessi::detail::h5dump(f, "diag/niter", diag_niter);
      h_nessi::detail::h5dump(f, "diag/step_seconds", diag_step_seconds);
      h_nessi::detail::h5dump(f, "meta/wall_seconds", wall_now());
      h_nessi::detail::h5dump(f, "meta/n_restarts", n_restarts);
      sc_ckpt::mark_complete(f);   // last dataset: a file without it is never used
    }, ckpt_keep_prev != 0);
    const double c_ckpt = std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
    sc_ckpt::atomic_write(obs_path, [&](h5e::File &f) { write_observables(f, tdone); }, false);
    const double c_all = std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
    std::cout << "CHECKPOINT tstp " << tdone << " (t = " << tdone * h << ") written to " << ckpt_path << " in " << c_ckpt
              << " s (+ observables " << c_all - c_ckpt << " s); wall " << wall_now() << " s; VmHWM "
              << proc_status_kb("VmHWM:") / 1024 << " MB" << std::endl;
  };

  // Here is timestepping
  auto last_ckpt = std::chrono::steady_clock::now();
  int t_end = nt_stop;   // first time step NOT done
	for(int tstp = t_start; tstp < nt_stop; tstp++) {
    const auto s0 = std::chrono::steady_clock::now();
		G.update_blocks(I);
    DeltaPlusSigma.update_blocks(I);

    dyson_sol.extrapolate(G, I);

    bool corrector_converged = false;
    double corrector_last_err = 0;
    int niter = 0;
    for(int iter = 0;  iter < CorrectorSteps; iter++) {
      // HF
      SC_gf2_solver.solve_Sigma_Fock(tstp, U_func, G, Hmf);

      // 2b
    	DeltaPlusSigma.set_tstp_zero(tstp);
      SC_gf2_solver.solve_Delta(tstp, t0_func, G, DeltaPlusSigma);
      SC_gf2_solver.solve_Sigma(tstp, U_func, G, DeltaPlusSigma);

      // step
      double err = dyson_sol.dyson_timestep(tstp, G, mu, Hmf.ptr(0), DeltaPlusSigma, I, h);
      std::cout << "tstp " << tstp << "  iter " << iter << "  Err = " << err << '\n';   // P1: no flush per iteration
      corrector_last_err = err;
      niter = iter + 1;

      if(err < CorrectorMaxErr) { corrector_converged = true; break; }
    }
    // E11 (WP9): the run continues with the last iterate, but say so
    if(!corrector_converged)
      std::cerr << "WARNING: corrector loop at tstp = " << tstp << " reached CorrectorSteps = " << CorrectorSteps
                << " without converging: last Err = " << corrector_last_err << " >= CorrectorMaxErr = " << CorrectorMaxErr
                << std::endl;

    // Current: J = -i[G*(Delta_L - Delta_R)]^<, j = Im Tr[sigma_z (-J)] (see the declaration of `current`)
    DeltaPlusSigma.set_tstp_zero(tstp);
    SC_gf2_solver.solve_Delta_LmR(tstp, t0_func, G, DeltaPlusSigma);
    dyson_sol.gamma_integral(tstp, G, DeltaPlusSigma, h, I, Jintres.data());
    current(tstp,0,0) = Jintres(1,1) - Jintres(0,0);

    // Hybridization energy Tr[-i(Delta*G)^<]
    DeltaPlusSigma.set_tstp_zero(tstp);
    SC_gf2_solver.solve_Delta(tstp, t0_func, G, DeltaPlusSigma);
    dyson_sol.gamma_integral(tstp, DeltaPlusSigma, G, h, I, Jintres.data());
    energy_hyb(tstp,0,0) = Jintres(0,0) + Jintres(1,1);

    // Next add in Sigma_2B: correlation energy (1/2) Tr[-i(Sigma_2B*G)^<]
    SC_gf2_solver.solve_Sigma(tstp, U_func, G, DeltaPlusSigma);
    dyson_sol.gamma_integral(tstp, DeltaPlusSigma, G, h, I, Jintres.data());
    energy_corr(tstp,0,0) = 0.5 * (Jintres(0,0) + Jintres(1,1) - energy_hyb(tstp,0,0));

    // Finally reevaluate HF component to be consistent with DeltaPlusSigma
    SC_gf2_solver.solve_Sigma_Fock(tstp, U_func, G, Hmf);

    const auto s1 = std::chrono::steady_clock::now();
    diag_niter[tstp] = niter;
    diag_step_seconds[tstp] = std::chrono::duration<double>(s1 - s0).count();

    // checkpoint control (time step tstp is complete here)
    if(use_ckpt && tstp + 1 < nt_stop) {
      const bool sig = g_stop_signal != 0;
      const bool dead = deadline > 0 && now_epoch() > deadline - ckpt_lead;
      const bool det = stop_tstp >= 0 && tstp == stop_tstp;
      const bool periodic = ckpt_interval > 0 && std::chrono::duration<double>(s1 - last_ckpt).count() >= ckpt_interval;
      if(sig || dead || det || periodic) {
        write_checkpoint(tstp);
        last_ckpt = std::chrono::steady_clock::now();
        if(sig || dead || det) {
          std::cout << "STOPPING after tstp " << tstp << " ("
                    << (sig ? "signal " + std::to_string((int)g_stop_signal) : dead ? "deadline" : "__stop_tstp=")
                    << "); restart with the same command line" << std::endl;
          std::cout.flush();
          return sc_ckpt::EXIT_CHECKPOINTED;
        }
      }
    }
	}

  if(nt_stop < nt) {
    // Truncated run (t < nt_stop): no full-grid output is possible (the writers of G need all nt rows). Write the
    // final checkpoint (so that the run can be extended later), and observables up to nt_stop-1 to output.h5.
    if(use_ckpt) write_checkpoint(nt_stop - 1);
    h5e::File out_file(argv[2], h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);
    dyson_sol.write_timing(out_file);
    write_observables(out_file, nt_stop - 1);
    std::cout << "Done: propagated t < nt_stop = " << nt_stop << " (t_max = " << (nt_stop - 1) * h << ")" << std::endl;
    return 0;
  }

  // Final checkpoint at tdone = nt-1, BEFORE the last blocks are flushed: the state from which the run can be
  // continued on a longer time grid (SC_extend.x; bitwise for a doubled __nt= with __nlevel= + 1)
  if(use_ckpt) write_checkpoint(nt - 1);

  // Timestepping is done.  Update last of blocks
  for( int t = 0; t <= SolverOrder; t++) {
    G.update_blocks(I);
    DeltaPlusSigma.update_blocks(I);
  }

  // HF energy, total energy and deposited energy for all t
  compute_derived(nt - 1);
  if(use_ckpt) sc_ckpt::atomic_write(obs_path, [&](h5e::File &f) { write_observables(f, nt - 1); }, false);

  h5e::File out_file(argv[2], h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);

  dyson_sol.write_timing(out_file);

  G.write_to_hdf5(out_file, "G/");
  G.write_rho_to_hdf5(out_file, "/rho/", dlr);
  G.write_GR0_to_hdf5(out_file, "G");
  G.write_GL0_to_hdf5(out_file, "G");
  G.write_rank_to_hdf5(out_file, "G");

  Hmf.write_to_hdf5(out_file, "hmf");
  // observables, each with a "description" attribute giving its formula
  auto write_obs = [&](h_nessi::function &f, const std::string &name, const std::string &desc) {
    f.write_to_hdf5(out_file, name);
    out_file.getGroup(name).createAttribute<std::string>("description", desc);
  };
  write_obs(current, "current",
    "j(t) = Im Tr[sigma_z (Gamma_L - Gamma_R)](t), Gamma_{R/L} = -i[G*Delta_{L/R}]^<(t,t) (thesis Eqs. 6.14-6.15, paper "
    "Eqs. 18-19, crossed labels intended); stored Tr[sigma_z (-i)[G*(Delta_R-Delta_L)]^<], physical value = imaginary part");
  write_obs(efield, "efield",
    "pump field E_P(t) = d phi/dt (phi = Peierls phase A of t0, paper Eqs. 14-15); degree-k polynomial derivative; real");
  write_obs(energy_deposited, "energy_deposited",
    "E^j(t) = int_0^t E_P j (thesis Eq. 6.17), j = Im(current); Gregory quadrature of order k; real");
  write_obs(energy_hf, "energy_hf",
    "(1/2) Tr[rho(t) Sigma^HF(t)] = (1/2) Tr[rho Hmf] (Galitskii-Migdal, thesis Eq. 4.29; Hartree diagonal omitted, "
    "cancelled by mu at half filling); Nambu trace; physical value = real part");
  write_obs(energy_corr, "energy_corr",
    "(1/2) Im Tr[Sigma_2B*G]^<(t,t) = (1/2) Re Tr[(-i)[Sigma_2B*G]^<] (Galitskii-Migdal, thesis Eq. 4.29); Nambu trace; "
    "physical value = real part");
  write_obs(energy_hyb, "energy_hyb",
    "Im Tr[Delta*G]^<(t,t) = Re Tr[(-i)[Delta*G]^<] (lattice hopping energy, no factor 1/2; paper Eq. 20 prints 1/2); "
    "Nambu trace; physical value = real part");
  write_obs(energy_total, "energy_total",
    "energy_hf + energy_corr + energy_hyb; energy_total(t) - energy_total(0) = energy_deposited(t) up to the "
    "discretisation error; physical value = real part");
  phi.write_to_hdf5(out_file, "phi");
  t0_func.write_to_hdf5(out_file, "t0");
  {
    std::vector<int> niter_out(diag_niter);
    h_nessi::detail::h5dump(out_file, "diag/niter", niter_out);
    h_nessi::detail::h5dump(out_file, "diag/step_seconds", diag_step_seconds);
    h_nessi::detail::h5dump(out_file, "diag/n_restarts", n_restarts);
  }

  return 0;
}
