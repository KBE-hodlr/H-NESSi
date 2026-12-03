#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

#include "h_nessi/mpi_comm.hpp"
#include "h_nessi/mpi_comm_utils.hpp"
#include "h_nessi/read_inputfile.hpp"
#include "lattice.hpp"
#include "kpoint.hpp"
#include "Hubb_2B.hpp"
#include "observables.hpp"


using namespace h_nessi;

// Restart: copy jxt_iter[iter][ti] for ti < t0 from the checkpointed observables (rows beyond either size stay as they are).
static void restore_iter_rows(std::vector<std::vector<double>> &dst, const std::vector<std::vector<double>> &src, int t0) {
  size_t nrows = std::min(dst.size(), src.size());
  for(size_t iter = 0; iter < nrows; iter++) {
    size_t ncols = std::min({dst[iter].size(), src[iter].size(), static_cast<size_t>(t0)});
    for(size_t ti = 0; ti < ncols; ti++) dst[iter][ti] = src[iter][ti];
  }
}

// Optional input parameters: find_param_optional(file, flag, x) for numbers is in read_inputfile.hpp (WP-H; x keeps
// its default when no line contains the flag). As there, everything from '#' on is a comment.
static std::string uncommented(const std::string &line) {
  return line.substr(0, line.find('#'));
}
// Optional one-word string value.
static bool find_param_optional(char *file, const char *flag, std::string &x) {
  std::ifstream in(file);
  std::string line;
  while(std::getline(in, line)) {
    line = uncommented(line);
    size_t pos = line.find(flag);
    if(pos != std::string::npos) {
      std::istringstream rest(line.substr(pos + std::strlen(flag)));
      if(!(rest >> x)) throw std::runtime_error(std::string("missing value for input flag ") + flag);
      return true;
    }
  }
  return false;
}

// Restart: copy the energy-bookkeeping observables for ti < t0 from obs_checkpoint.h5 (absent in pre-WP8b checkpoints:
// then they stay as computed, i.e. zero for ti < t0; main() warns about this once at the restart).
static void restore_energy_rows(h5e::File &f, int t0, std::vector<double> &current_x, std::vector<double> &energy_band,
                                std::vector<double> &energy_corr) {
  auto restore = [&](const char *name, std::vector<double> &dst) {
    if(!f.exist(name)) return;
    std::vector<double> src = f.getDataSet(name).read<std::vector<double>>();
    for(int ti = 0; ti < t0 && ti < (int)src.size() && ti < (int)dst.size(); ti++) dst[ti] = src[ti];
  };
  restore("current_x", current_x);
  restore("energy_band", energy_band);
  restore("energy_corr", energy_corr);
}

int main(int argc, char *argv[]) {

  std::string output_dir;
  bool write_GS, write_tops;
  bool checkpoint_exists;
  double time_limit, mem_limit;

  int SolverOrder = 5;

  int Nt, L;
  int nlvl, xi, r;

  double mu, beta, dt, J, U, Amax, Ainitx;

  double svdtol; // HODLR
  double dlrlambda, epsdlr; //dlr parameters
  int MatsMaxIter, BootMaxIter, StepMaxIter, tstpPrint;
  double MatsMaxErr, BootMaxErr, StepMaxErr;

  int tstp;
  int size = 1;
  int mpi_rank,mpi_size,mpi_root;

  //============================================================================
  //                             MPI INITIALIZATION
  //============================================================================

  // The time loop calls the mpi_comm *_nospawn routines, which call MPI from thread 0 of an OpenMP
  // parallel region: this needs at least MPI_THREAD_FUNNELED.
  int mpi_thread_provided = MPI_THREAD_SINGLE;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &mpi_thread_provided);
  MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
  MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
  if(mpi_thread_provided < MPI_THREAD_FUNNELED){
    if(mpi_rank==0){
      std::cerr << "Error: MPI provides thread level " << mpi_thread_provided
                << " < MPI_THREAD_FUNNELED, which this program needs (MPI calls from inside OpenMP regions)\n";
    }
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  mpi_root=0;
  if(mpi_rank==mpi_root){
    std::cout << "mpi_size = " << mpi_size << "\n";
  }

  //============================================================================
  //                               SET THREADS
  //=============================================================================

  Eigen::setNbThreads(1);
  char *env = getenv("SLURM_CPUS_PER_TASK");
  int nthreads = env ? atoi(env) : 1;
  nthreads = omp_get_max_threads();
  if(mpi_rank==mpi_root){
    std::cout << "nthreads = " << nthreads << "\n";
  }  
  omp_set_num_threads(nthreads);

  double start, end, start_tot, end_tot;
  if(mpi_rank==mpi_root){
    std::cout << "Hubbard 2D SOPT" << "\n";
    start_tot = MPI_Wtime();
    std::cout << "reading input file ..." << "\n";
  }

  //============================================================================
  //                           READ INPUT
  //============================================================================

  if (argc<4) {
    // Tell the user how to run the program
    if(mpi_rank==mpi_root) std::cerr << "usage: " << argv[0] << " input.inp output_dir/ checkpoint_dir/" << "\n";
    MPI_Finalize();
    return 1;
  }

  char* flin;
  flin=argv[1];
  char* flout;
  flout=argv[2];
  output_dir=flout;

  char* flcheck;
  flcheck=argv[3];
  std::string checkpoint_dir = flcheck;

  // Check if output_dir exists
  if(!std::filesystem::exists(output_dir)) {
    std::cerr << "Error: output directory '" << output_dir << "' does not exist!\n";
    return 1;
  }
  
  // Check if checkpoint_dir exists
  if(!std::filesystem::exists(checkpoint_dir)) {
    std::cerr << "Error: checkpoint directory '" << checkpoint_dir << "' does not exist!\n";
    return 1;
  }

  // Ensure output_dir ends with '/'
  if(!output_dir.empty() && output_dir.back() != '/') {
    output_dir += '/';
  }

  if(mpi_rank==mpi_root) std::cout << "input file: " << flin << "\n";
  if(mpi_rank==mpi_root) std::cout << "output dir: " << output_dir << "\n";
  if(mpi_rank==mpi_root) std::cout << "checkpoint dir: " << checkpoint_dir << "\n";

  find_param(flin,"__checkpoint=",checkpoint_exists);
  if(mpi_rank==mpi_root) std::cout << "checkpoint_exists = " << checkpoint_exists << "\n";
  find_param(flin,"__time_limit=",time_limit);
  if(mpi_rank==mpi_root) std::cout << "time_limit = " << time_limit << "\n";
  find_param(flin,"__memory_limit=",mem_limit);
  if(mpi_rank==mpi_root) std::cout << "mem_limit = " << mem_limit << "\n";
  find_param(flin,"__write_GS=",write_GS);
  if(mpi_rank==mpi_root) std::cout << "write_GS = " << write_GS << "\n";
  find_param(flin,"__write_tops=",write_tops);
  if(mpi_rank==mpi_root) std::cout << "write_tops = " << write_tops << "\n";
  // Optional (WP9): write the checkpoint and stop after time step __stop_tstp= (deterministic, unlike __time_limit=;
  // used by the restart ctest). Default -1: no such stop.
  int stop_tstp = -1;
  find_param_optional(flin,"__stop_tstp=",stop_tstp);
  if(mpi_rank==mpi_root) std::cout << "stop_tstp = " << stop_tstp << "\n";
  // Optional: also write the checkpoint after the last time step Nt-1 (before the final update_blocks flush). It is the
  // seed for extending the run to a larger __Nt= (restart with __checkpoint= true and the new __Nt= / __nlevel=; the
  // G's and Sigma's are re-gridded, doc 12 §6.5). Default 0.
  int final_checkpoint = 0;
  find_param_optional(flin,"__final_checkpoint=",final_checkpoint);
  if(mpi_rank==mpi_root) std::cout << "final_checkpoint = " << final_checkpoint << "\n";

  // // system parameters
  find_param(flin,"__L=",L);
  if(mpi_rank==mpi_root) std::cout << "L = " << L << "\n";
  find_param(flin,"__HoppingJ=",J);
  if(mpi_rank==mpi_root) std::cout << "J = " << J << "\n";
  find_param(flin,"__HubbardU=",U);
  if(mpi_rank==mpi_root) std::cout << "U = " << U << "\n";
  find_param(flin,"__MuChem=",mu);
  if(mpi_rank==mpi_root) std::cout << "mu = " << mu << "\n";
  find_param(flin,"__beta=",beta);
  if(mpi_rank==mpi_root) std::cout << "beta = " << beta << "\n";
  find_param(flin,"__Amax=",Amax);
  if(mpi_rank==mpi_root) std::cout << "Amax = " << Amax << "\n";
  find_param(flin,"__Ainitx=",Ainitx);
  if(mpi_rank==mpi_root) std::cout << "Ainitx = " << Ainitx << "\n";
  // Shape of A(t) (optional, WP8b): "step" (default, A_x = +Amax for t >= 0) or "smooth" (contained pulse
  // A_x = Amax sin^npow(pi (t - pulse_tstart)/pulse_T) sin(pulse_omega (t - pulse_tstart)), npow = __pulse_npow= (default
  // 2), lattice.cpp).
  std::string pulse = "step";
  double pulse_tstart = 0.0, pulse_T = 0.0, pulse_omega = 0.0;
  int pulse_npow = 2;
  find_param_optional(flin,"__pulse=",pulse);
  if(pulse != "step" && pulse != "smooth") {
    if(mpi_rank==mpi_root) std::cerr << "Error: __pulse= must be step or smooth, got '" << pulse << "'\n";
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  if(pulse == "smooth") {
    find_param(flin,"__pulse_tstart=",pulse_tstart);
    find_param(flin,"__pulse_T=",pulse_T);
    find_param(flin,"__pulse_omega=",pulse_omega);
    find_param_optional(flin,"__pulse_npow=",pulse_npow);
    if(pulse_npow < 2) {
      if(mpi_rank==mpi_root) std::cerr << "Error: __pulse_npow= must be >= 2 (E = -dA/dt continuous)\n";
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
  }
  if(mpi_rank==mpi_root) std::cout << "pulse = " << pulse << " (tstart, T, omega, npow) = (" << pulse_tstart << ", "
                                   << pulse_T << ", " << pulse_omega << ", " << pulse_npow << ")\n";
  
  // solver parameters
  find_param(flin,"__Nt=",Nt);
  if(mpi_rank==mpi_root) std::cout << "Nt = " << Nt << "\n";
  // The bootstrap fills t = 0..SolverOrder, and the efield stencil and the Gregory weights of order k read k+1 grid
  // points, so at least SolverOrder+1 time steps are needed.
  if(Nt <= SolverOrder) {
    if(mpi_rank==mpi_root) std::cerr << "Error: __Nt= " << Nt << " must be > SolverOrder = " << SolverOrder << "\n";
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  find_param(flin,"__dt=",dt);
  if(mpi_rank==mpi_root) std::cout << "dt = " << dt << "\n";
  find_param(flin,"__MatsMaxIter=",MatsMaxIter);
  if(mpi_rank==mpi_root) std::cout << "MatsMaxIter = " << MatsMaxIter << "\n";
  find_param(flin,"__BootMaxIter=",BootMaxIter);
  if(mpi_rank==mpi_root) std::cout << "BootMaxIter = " << BootMaxIter << "\n";
  find_param(flin,"__StepMaxIter=",StepMaxIter);
  if(mpi_rank==mpi_root) std::cout << "StepMaxIter = " << StepMaxIter << "\n"; 
  find_param(flin,"__MatsMaxErr=",MatsMaxErr);
  if(mpi_rank==mpi_root) std::cout << "MatsMaxErr = " << MatsMaxErr << "\n";
  find_param(flin,"__BootMaxErr=",BootMaxErr);
  if(mpi_rank==mpi_root) std::cout << "BootMaxErr = " << BootMaxErr << "\n";
  find_param(flin,"__StepMaxErr=",StepMaxErr);
  if(mpi_rank==mpi_root) std::cout << "StepMaxErr = " << StepMaxErr << "\n";
    
  find_param(flin,"__nlevel=",nlvl);
  if(mpi_rank==mpi_root) std::cout << "nlvl = " << nlvl << "\n";
  find_param(flin,"__tstpPrint=",tstpPrint);
  if(mpi_rank==mpi_root) std::cout << "tstpPrint = " << tstpPrint << "\n";
  find_param(flin,"__svdtol=",svdtol);
  if(mpi_rank==mpi_root) std::cout << "svdtol = " << svdtol << "\n";
  // optional TSVD safety factor (WP-H, doc 12 §4.3): library default if the input file has no __svddelta= line
  double svddelta = h_nessi::herm_matrix_hodlr::default_svddelta;
  find_param_optional(flin,"__svddelta=",svddelta);
  if(mpi_rank==mpi_root) std::cout << "svddelta = " << svddelta << "\n";
  find_param(flin,"__dlrlambda=",dlrlambda);
  if(mpi_rank==mpi_root) std::cout << "dlrlambda = " << dlrlambda << "\n";
  find_param(flin,"__epsdlr=",epsdlr);
  if(mpi_rank==mpi_root) std::cout << "epsdlr = " << epsdlr << "\n";

  // ============================================================================
  //    INIT LATTICE, SELF-ENERGY SOLVER, AND OBSERVABLES
  // ============================================================================

  //lattice
  lattice_2d_ysymm lattice(L, Nt, dt, J, Amax, mu, size);
  lattice.Ainitx_ = Ainitx;   // vk and epsk_band use the same k - A(t) - Ainit as hk
  if(pulse == "smooth") lattice.smooth_pulse_afield(Nt, dt, Amax, pulse_tstart, pulse_T, pulse_omega, pulse_npow);
  int Nk = lattice.Nk_;
  if(mpi_rank==mpi_root) std::cout << "Total number of k-points Nk = " << Nk << "\n";

  // self-energy evaluator
  Hubb_2B se_eval(U,L,nthreads);

  // observables
  std::vector<double> density_k(Nk), jxt_local(Nt), jyt_local(Nt), Ekint_local(Nt), Navgt_local(Nt);
  std::vector<double> jxt_total(Nt), jyt_total(Nt), Ekint_total(Nt), Navgt_total(Nt);
  // Energy bookkeeping (WP8b, D-7; see the output section): current <j_x>(t) (Eq. 26, not divided by Amax), band energy
  // (Eq. 27 with eps_{k-A(t)}), correlation energy (1/2) Im Tr[Sigma_2B * G]^<(t,t). Rank-local k-sums, reduced like
  // the other observables; energy_hf/total, efield and energy_deposited are derived on the root at the end.
  std::vector<double> current_x_local(Nt), energy_band_local(Nt), energy_corr_local(Nt);
  std::vector<double> current_x_total(Nt), energy_band_total(Nt), energy_corr_total(Nt);
  // jxt_iter[iter][t]: current after bootstrap iteration iter (t <= SolverOrder) or corrector iteration iter (t > SolverOrder).
  // B17: the bootstrap loop runs iter = 0..BootMaxIter and the corrector loop iter = 0..StepMaxIter, so both bounds are needed.
  const int n_iter_rows = std::max(BootMaxIter, StepMaxIter) + 1;
  std::vector<std::vector<double>> jxt_iter_total(n_iter_rows,std::vector<double>(Nt));
  std::vector<std::vector<double>> jxt_iter_local(n_iter_rows,std::vector<double>(Nt));

  //convergance error
  std::vector<double> errk(Nk);

  // ==========================================================================================
  //         INIT DYSON SOLVERS, MPI COMMUNICATOR, GREEN'S FUNCTIONS, AND SELF-ENERGIES
  // ==========================================================================================

  // dyson solvers
  int rho_version = 1;
  xi = -1;
  bool profile = true;
  dlr_info dlr(r, dlrlambda, epsdlr, beta, size, xi);
  dyson dyson_sol(Nt, size, SolverOrder, dlr, rho_version, /*profile=*/true);
  Integration::Integrator I(SolverOrder);
  
  if(mpi_rank==mpi_root){
    std::cout << "Number of representative tau points r = " << r << "\n";
    dyson_sol.print_memory_usage();
  }

  std::vector<dlr_info> dlr_vec;
  dlr_vec.reserve(nthreads);
  for(int i = 0; i < nthreads; i++) dlr_vec.emplace_back(r, dlrlambda, epsdlr, beta, size, xi);

  std::vector<dyson> dyson_sol_vec;
  dyson_sol_vec.reserve(nthreads);
  for(int i=0; i<nthreads; i++){
    dyson_sol_vec.emplace_back(Nt, size, SolverOrder, dlr_vec[i], rho_version, profile);
  }

  //mpi communicatior
  mpi_comm comm(Nk, Nt, r, size);
  int Nk_rank = comm.Nk_per_rank[mpi_rank];

  //kpoint contains Gs and Sigmas
  std::vector<std::unique_ptr<kpoint>> corrK_rank;
  corrK_rank.resize(Nk_rank);

  //create kpoints either from scratch or from checkpoint
  if(!checkpoint_exists){
    #pragma omp parallel for
    for(int i=0;i<Nk_rank;i++){
      int global_k = comm.kindex_rank[i];
      corrK_rank[i] = std::make_unique<kpoint>(Nt,r,nlvl,svdtol,svddelta,size,beta,dt,SolverOrder,lattice.kpoints_[global_k],lattice,mu,Ainitx);
    }
  }
  else{
    // B16: assign by local index (corrK_rank already has Nk_rank slots); slot i holds global k-point comm.kindex_rank[i],
    // exactly as in the fresh start above and as the checkpoint writer names the files (GSigma<global k>.h5)
    // Extension: if the checkpoint has another Nt / nlevel than the input, the kpoint constructor re-grids G and Sigma
    // (the lattice, h_k(t), dyson solvers and observables above are already built for the new Nt).
    for(int i=0;i<Nk_rank;i++){
      int global_k = comm.kindex_rank[i];
      h5e::File checkpoint_file(checkpoint_dir+"GSigma" + std::to_string(global_k)+".h5", h5e::File::ReadOnly);
      herm_matrix_hodlr::resize_report rep;
      try {
        corrK_rank[i] = std::make_unique<kpoint>(Nt,r,nlvl,svdtol,svddelta,size,beta,dt,SolverOrder,lattice.kpoints_[global_k],lattice,mu,Ainitx,checkpoint_file,&rep);
      } catch(const h_nessi::precondition_error &e) {
        std::cerr << "Error: cannot restart from " << checkpoint_dir << "GSigma" << global_k << ".h5: " << e.what() << "\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
      }
      if(i == 0 && rep.tlast >= 0)
        std::cout << "rank " << mpi_rank << ": extension to Nt = " << Nt << ", nlevel = " << nlvl << ": "
                  << rep.copied_blocks << " blocks copied, " << rep.rebuilt_blocks << " rebuilt, "
                  << (rep.lossless ? "bitwise continuation" : "continuation accurate to O(svdtol)") << "\n";
    }
  }

  //create reference vector of G and Sigma - for passing between communicator
  std::vector<std::reference_wrapper<herm_matrix_hodlr>> Grefs;
  std::vector<std::reference_wrapper<herm_matrix_hodlr>> Srefs;
  for(int i=0;i<Nk_rank;i++){
    Grefs.push_back(corrK_rank[i]->G_);
    Srefs.push_back(corrK_rank[i]->Sigma_);
  }

  int t0;

  if(!checkpoint_exists){
    //============================================================================
    //                                MATSUBARA
    //============================================================================

    if(mpi_rank==mpi_root){
      std::cout << "---- MATSUBARA PHASE " << "\n";
    }

    start = MPI_Wtime();

    bool mats_converged = false;
    double mats_last_err = 0.0;
    for(int iter=0;iter<=MatsMaxIter;iter++){
      double err=0.0;
      double tot_err = 0.0;

      // Evaluate self-energy
      if(iter!=0){
        se_eval.Sigma_spawn(-1, comm, Grefs, Srefs, dlr);
      }

      // Solve Dyson
      for(int k=0; k<Nk_rank; k++){
        errk[k] = corrK_rank[k]->step_dyson(-1, SolverOrder, lattice, I, dyson_sol, dlr);
      }

      //Error estimation
      err = std::reduce(errk.begin(),errk.end());
      MPI_Allreduce(&err, &tot_err, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD); 
      if(mpi_rank==mpi_root) std::cout << "------ Matsubara Iteration: "  << iter << " tot err: " << tot_err << "\n";
      mats_last_err = tot_err;
      if((tot_err <= MatsMaxErr) && (iter!=0)) { mats_converged = true; break; }
    }
    if(!mats_converged && mpi_rank==mpi_root)
      std::cerr << "WARNING: Matsubara loop reached MatsMaxIter = " << MatsMaxIter << " without converging: last tot err = "
                << mats_last_err << " > MatsMaxErr = " << MatsMaxErr << "\n";

    end = MPI_Wtime();

    if(mpi_rank==mpi_root){
      double elapsed_seconds = end-start;
      std::cout << "------ Time [equilibrium calculation] = " << elapsed_seconds << "\n";
    }

    // Setting the convolution tensor
    for(int k=0; k<Nk_rank;k++){
      corrK_rank[k]->G_.initGMConvTensor(dlr);
      corrK_rank[k]->Sigma_.initGMConvTensor(dlr);
    }

    //============================================================================
    //           BOOTSTRAPPING PHASE
    //============================================================================

    if(mpi_rank==mpi_root){
      std::cout << "---- BOOTSTRAPPING PHASE \n";
    }

    start = MPI_Wtime();

    bool boot_converged = false;
    double boot_last_err = 0.0;
    for(int iter=0;iter<=BootMaxIter;iter++){
      
      double err=0.0;
      double tot_err = 0.0;

      // Evaluate self-energy
      if(iter!=0){
        for(int tstp = 0; tstp <= SolverOrder; tstp ++){
          se_eval.Sigma_spawn(tstp, comm, Grefs, Srefs, dlr);
        }
      }

      // Solve Dyson
      for(int k=0;k<Nk_rank;k++){
        errk[k] = corrK_rank[k]->step_dyson(SolverOrder, SolverOrder, lattice, I, dyson_sol, dlr);
      }
        
      // Error estimation
      err = std::reduce(errk.begin(),errk.end());

      // observables calculation
      for(int tstp = 0; tstp <= SolverOrder; tstp++){
        std::array<double, 4> obs = observables::get_obs_local(tstp, Nk_rank, lattice, comm.kindex_rank, corrK_rank);
        // jxtnorm = <j_x>(t)/Amax. Since A(t) = +Amax theta(t) (lattice.cpp, opposite to paper Eq. 29), this is
        // -sigma(t) of paper Eq. 30. Ekint is the two-spin kinetic energy with the bare eps_k (Eq. 27), Navgt the
        // density per spin (observables.cpp).
        jxt_local[tstp]=obs[0]/Amax;
        jyt_local[tstp]=obs[1]/Amax;
        Ekint_local[tstp]=obs[2];
        Navgt_local[tstp]=obs[3];
        current_x_local[tstp]=obs[0];
        energy_band_local[tstp]=observables::get_energy_band_local(tstp, Nk_rank, lattice, comm.kindex_rank, corrK_rank);

        jxt_iter_local[iter][tstp]=obs[0]/Amax;
      }

      MPI_Allreduce(&err, &tot_err, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);  

      if(mpi_rank==mpi_root) std::cout << "---- Bootstrap Iteration: "  << iter << " tot err: " << tot_err << "\n";
      boot_last_err = tot_err;
      if((tot_err <= BootMaxErr) && (iter!=0)) { boot_converged = true; break; }

    } // Bootstrap iteration loop
    if(!boot_converged && mpi_rank==mpi_root)
      std::cerr << "WARNING: bootstrap loop reached BootMaxIter = " << BootMaxIter << " without converging: last tot err = "
                << boot_last_err << " > BootMaxErr = " << BootMaxErr << "\n";

    // Correlation energy for t = 0..k: (1/2) sum_spins (1/N_k) sum_k Re(-i[Sigma_k * G_k]^<(t,t)) (Galitskii-Migdal)
    for(int tstp = 0; tstp <= SolverOrder; tstp++){
      double ec = 0.0;
      for(int k=0;k<Nk_rank;k++){
        cplx res;
        dyson_sol.gamma_integral(tstp, corrK_rank[k]->Sigma_, corrK_rank[k]->G_, dt, I, &res);
        ec += observables::bz_weight(comm.kindex_rank[k], lattice) * res.real();
      }
      energy_corr_local[tstp] = 0.5 * 2.0 * ec;   // 1/2 (Galitskii-Migdal) x 2 spins
    }

    end = MPI_Wtime();

    if(mpi_rank==mpi_root){
      double elapsed_seconds= end -start;
      std::cout << "------ Time [bootstrapping] = " << elapsed_seconds << "\n";
    }

  } //checkpoint if

  // ============================================================================
  //             TIME PROPAGATION
  // ============================================================================

  if(mpi_rank==mpi_root){std::cout << "----- TIME PROPAGATION PHASE \n";}

  //timing vectors
  std::vector<double> timing_upBlocks(Nt);
  std::vector<double> timing_Extrapolate(Nt);
  std::vector<double> timing_SE(Nt);
  std::vector<double> timing_dyson(Nt);

  start = MPI_Wtime();

  // initial time step
  if(checkpoint_exists){
    // B35: a rank may hold no k-points (more ranks than k-points), so t0 cannot be read from corrK_rank[0] on every
    // rank. Each rank with k-points takes it from its checkpointed G's (all must agree); the value is then shared.
    const int none = -1;
    int t0_lo = std::numeric_limits<int>::max(), t0_hi = none;
    for(int k = 0; k < Nk_rank; k++){
      int tk = corrK_rank[k]->G_.tstpmk() + corrK_rank[k]->G_.k() + 1;
      t0_lo = std::min(t0_lo, tk);
      t0_hi = std::max(t0_hi, tk);
    }
    int t0_min = 0, t0_max = 0;
    MPI_Allreduce(&t0_lo, &t0_min, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&t0_hi, &t0_max, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(t0_max == none || t0_min != t0_max){
      if(mpi_rank==mpi_root) std::cerr << "Error: the checkpoint files in " << checkpoint_dir << " are from different time "
                                       << "steps (restart t0 from " << t0_min << " to " << t0_max << ")\n";
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
    t0 = t0_max;
    if(mpi_rank==mpi_root) std::cout << "restart from checkpoint: t0 = " << t0 << "\n";
  } else{
    t0=SolverOrder+1;
  }

  // Restart (root): restore the per-step timings for t < t0 from obs_checkpoint.h5 (written since WP9; older
  // checkpoints leave them 0), and warn when the checkpoint predates the WP8b energy datasets.
  if(checkpoint_exists && mpi_rank==mpi_root){
    h5e::File f(output_dir + "obs_checkpoint.h5", h5e::File::ReadOnly);
    auto restore_timing = [&](const char *name, std::vector<double> &dst) {
      if(!f.exist(name)) return false;
      std::vector<double> src = f.getDataSet(name).read<std::vector<double>>();
      for(int ti = 0; ti < t0 && ti < (int)src.size() && ti < (int)dst.size(); ti++) dst[ti] = src[ti];
      return true;
    };
    bool have_timings = restore_timing("timing_updateBlocks", timing_upBlocks);
    have_timings = restore_timing("timing_Extrapolate", timing_Extrapolate) && have_timings;
    have_timings = restore_timing("timing_SelfEnergy", timing_SE) && have_timings;
    have_timings = restore_timing("timing_dyson", timing_dyson) && have_timings;
    if(!have_timings)
      std::cerr << "WARNING: obs_checkpoint.h5 has no timing_* datasets (checkpoint written before WP9): "
                << "timings_file.h5 stays 0 for t < " << t0 << "\n";
    std::vector<std::string> missing;
    for(const char *name : {"current_x", "energy_band", "energy_corr"}) if(!f.exist(name)) missing.push_back(name);
    if(!missing.empty()){
      std::cerr << "WARNING: obs_checkpoint.h5 predates the WP8b energy bookkeeping (missing:";
      for(auto &m : missing) std::cerr << " " << m;
      std::cerr << "): these datasets, and energy_total and energy_deposited derived from them, are not restored "
                << "(0 / wrong) for t < " << t0 << "\n";
    }
  }

  // conditions to stop time stepping
  int mem_stop_mess = 0; // memory limit reached
  int time_stop_mess = 0; // local time limit reached 
  int tot_mem_stop_mess = 0; // global memory limit reached
  int err_mess_tstp = 0; // convergance reached at time step
  double step_last_err = 0.0; // tot err of the last corrector iteration (thread 0)
  std::vector<double> ecorr_k(Nk_rank); // per local k: Re(-i[Sigma_k * G_k]^<(t,t)) at the current time step

#pragma omp parallel shared(comm, se_eval, time_stop_mess, tot_mem_stop_mess, mem_stop_mess, err_mess_tstp)
  {
    // split the local k-points over the threads of THIS team (example-side B21: not the max-threads value)
    int thread_id = omp_get_thread_num();
    int team_size = omp_get_num_threads();

    std::array<int,3> th_Nks_mpi_indxs = get_my_index(thread_id,team_size,Nk_rank,0);
    int th_my_init_k = th_Nks_mpi_indxs[0];
    int th_my_end_k = th_Nks_mpi_indxs[1];
    int th_my_Nk = th_Nks_mpi_indxs[2];

    for(int tstp=t0; tstp<Nt; tstp++){

      //check stopping conditions
      if(time_stop_mess == 1) continue;
      if(tot_mem_stop_mess >= 1) continue;

      //reset error message for time step
      err_mess_tstp = 0;
      if(mpi_rank==mpi_root && thread_id==0) std::cout << "---- Time step ti = " << tstp << std::endl;

      //update blocks of G and Sigma
      double start_upBlocks = MPI_Wtime();
      if(th_my_Nk != 0){
        for(int k=th_my_init_k;k<=th_my_end_k;k++){
          corrK_rank[k]->G_.update_blocks(I);
          corrK_rank[k]->Sigma_.update_blocks(I);
        }
      }
      double end_upBlocks = MPI_Wtime();
      if(thread_id==0) timing_upBlocks[tstp] = end_upBlocks-start_upBlocks;

      #pragma omp barrier

      //Extrapolation
      double start_Extrapolate = MPI_Wtime();
      if(th_my_Nk != 0){
        for(int k=th_my_init_k;k<=th_my_end_k;k++){
          dyson_sol_vec[thread_id].extrapolate(corrK_rank[k]->G_, I);
        }
      }
      double end_Extrapolate = MPI_Wtime();
      if(thread_id==0) timing_Extrapolate[tstp] = end_Extrapolate-start_Extrapolate;

      #pragma omp barrier

      for(int iter=0; iter<=StepMaxIter; iter++){

        //check convergance from previous iteration
        if(err_mess_tstp == 1) continue;

        //reset error for iteration
        double err=0.0;
        double tot_err = 0.0;

        double start_Sigma_tstp, end_Sigma_tstp;

        // Evaluate Self-Energy
        start_Sigma_tstp = MPI_Wtime();

        // Evaluate new version of self-energy
        se_eval.Sigma_nospawn(tstp, comm, Grefs, Srefs, dlr);

        if (thread_id == 0) {
            end_Sigma_tstp = MPI_Wtime();
            timing_SE[tstp] = end_Sigma_tstp-start_Sigma_tstp;
        }

        if(thread_id==0 && mpi_rank==mpi_root) std::cout << "Sigma took " << end_Sigma_tstp - start_Sigma_tstp << " seconds" << std::endl;

        #pragma omp barrier

        // Solve Dyson
        double start_dyson_tstp, end_dyson_tstp;
        if(th_my_Nk != 0){
          start_dyson_tstp = MPI_Wtime();
          for(int k=th_my_init_k;k<=th_my_end_k;k++){
            errk[k] = corrK_rank[k]->step_dyson(tstp, SolverOrder, lattice, I, dyson_sol_vec[thread_id], dlr_vec[thread_id]);
          }
          end_dyson_tstp = MPI_Wtime();
          timing_dyson[tstp] = end_dyson_tstp-start_dyson_tstp;
        }

        if(thread_id==0){
          if(mpi_rank==mpi_root) std::cout << "Dyson took " << end_dyson_tstp - start_dyson_tstp << " seconds" << std::endl;
        }

        #pragma omp barrier

        // Error estimation and observables calculation
        if(thread_id==0){
          err = std::reduce(errk.begin(),errk.end());
          MPI_Allreduce(&err, &tot_err, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

          std::array<double,4> obs = observables::get_obs_local(tstp,Nk_rank,lattice,comm.kindex_rank,corrK_rank);
          jxt_local[tstp]=obs[0]/Amax;
          jyt_local[tstp]=obs[1]/Amax;
          Ekint_local[tstp]=obs[2];
          Navgt_local[tstp]=obs[3];
          current_x_local[tstp]=obs[0];
          energy_band_local[tstp]=observables::get_energy_band_local(tstp,Nk_rank,lattice,comm.kindex_rank,corrK_rank);
          jxt_iter_local[iter][tstp]=obs[0]/Amax;

          if(mpi_rank==mpi_root) std::cout << "------ Time Stepping Iteration: "  << iter << ", tot err: " << tot_err << std::endl;
          step_last_err = tot_err;

          if((tot_err <= StepMaxErr) && (iter!=0)){
            err_mess_tstp = 1;
          }
        }
        #pragma omp barrier
      }
      if(thread_id==0 && mpi_rank==mpi_root && err_mess_tstp == 0)
        std::cerr << "WARNING: corrector loop at tstp = " << tstp << " reached StepMaxIter = " << StepMaxIter
                  << " without converging: last tot err = " << step_last_err << " > StepMaxErr = " << StepMaxErr << "\n";

      // Correlation energy at tstp (converged G; Sigma of the last corrector iteration): each thread its own k-points,
      // with its own dyson object (gamma_integral uses dyson scratch); thread 0 sums in k order (thread-count independent).
      // Unlike SC_example, Sigma is NOT re-evaluated from the converged G before this (that would cost one more
      // self-energy evaluation with its MPI exchange per step and would change the stored Sigma, i.e. the propagation).
      // Sigma is from the G of the previous corrector iteration; the difference is of the order of the last corrector
      // change of G, i.e. bounded by ~StepMaxErr (WP9 decision: documented, not changed).
      if(th_my_Nk != 0){
        for(int k=th_my_init_k;k<=th_my_end_k;k++){
          cplx res;
          dyson_sol_vec[thread_id].gamma_integral(tstp, corrK_rank[k]->Sigma_, corrK_rank[k]->G_, dt, I, &res);
          ecorr_k[k] = res.real();
        }
      }
      #pragma omp barrier

      //check for time and memory limits and perform checkpoint if needed
      if(thread_id==0){
        {
          double ec = 0.0;
          for(int k=0;k<Nk_rank;k++) ec += observables::bz_weight(comm.kindex_rank[k], lattice) * ecorr_k[k];
          energy_corr_local[tstp] = 0.5 * 2.0 * ec;   // 1/2 (Galitskii-Migdal) x 2 spins
        }

        double time_now = MPI_Wtime();
        double stop_time = time_now - start_tot;
        if(stop_time>time_limit){
          time_stop_mess = 1;
        }
        bool step_stop = (stop_tstp >= 0 && tstp >= stop_tstp && tstp < Nt-1);
        if(step_stop) time_stop_mess = 1;   // same value on every rank
        MPI_Bcast(&time_stop_mess,1,MPI_INT,mpi_root,MPI_COMM_WORLD);
        // final checkpoint (extension seed): written below like a stop checkpoint, but the run goes on to its output
        const bool final_ckpt = final_checkpoint && tstp == Nt-1;

        MemInfo mem = getMemoryInfo();
        if(mem.available<mem_limit){
          mem_stop_mess = 1;
        }

        MPI_Allreduce(&mem_stop_mess, &tot_mem_stop_mess, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        if(time_stop_mess==1 || tot_mem_stop_mess>=1 || final_ckpt){

          // 1. SAFELY CREATE DIRECTORIES (tops, output, checkpoint)
          if(mpi_rank == mpi_root) {
              if(!std::filesystem::exists(output_dir + "tops")){
                std::filesystem::create_directories(output_dir + "tops");
              }
              if(!std::filesystem::exists(checkpoint_dir)){
                std::filesystem::create_directories(checkpoint_dir);
              }
              if(!std::filesystem::exists(output_dir)){
                std::filesystem::create_directories(output_dir);
              }
          }
          // Ensure directories are created before other ranks proceed
          MPI_Barrier(MPI_COMM_WORLD); 

          // 2. WRITE TOP OUTPUT
          std::ostringstream filename;
          filename << output_dir << "tops/checkpoint_top_rank" << mpi_rank << ".txt";
          std::ofstream file(filename.str());
          FILE* topOutput = popen("top -b -n 1 -o %MEM", "r");
          char buffer[256];
          while (fgets(buffer, sizeof(buffer), topOutput)) {
            file << buffer;
          }
          pclose(topOutput);
          file.close();

          if(mpi_rank==mpi_root){
            if(step_stop) std::cout << "REACHED THE STOP TIME STEP __stop_tstp= " << stop_tstp << "\n";
            else if(final_ckpt && !time_stop_mess) std::cout << "FINAL CHECKPOINT after time step " << tstp << "\n";
            else if(time_stop_mess) std::cout << "REACHED THE TIME LIMIT\n";
          }

          if(mem_stop_mess && (mem.available<mem_limit)) {
              std::cout << "REACHED THE MEMORY LIMIT AT MPI RANK " << mpi_rank 
                        <<  " WITH AVAILABLE MEMORY = " << mem.available << "\n";
          }

          // 3. WRITE G AND SIGMA CHECKPOINTS
          for(int k = 0; k < Nk_rank; k++) {
              h5e::File checkpoint_file(checkpoint_dir + "GSigma" + std::to_string(comm.kindex_rank[k]) + ".h5", 
                                        h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);
              corrK_rank[k]->G_.write_checkpoint_hdf5(checkpoint_file, "G/");
              corrK_rank[k]->Sigma_.write_checkpoint_hdf5(checkpoint_file, "S/");
          }

          // 4. REDUCE OBSERVABLES
          MPI_Reduce(jxt_local.data(), jxt_total.data(), jxt_total.size(), MPI_DOUBLE, MPI_SUM, mpi_root, MPI_COMM_WORLD);
          MPI_Reduce(jyt_local.data(), jyt_total.data(), jyt_total.size(), MPI_DOUBLE, MPI_SUM, mpi_root, MPI_COMM_WORLD);
          MPI_Reduce(Ekint_local.data(), Ekint_total.data(), Ekint_total.size(), MPI_DOUBLE, MPI_SUM, mpi_root, MPI_COMM_WORLD);
          MPI_Reduce(Navgt_local.data(), Navgt_total.data(), Navgt_total.size(), MPI_DOUBLE, MPI_SUM, mpi_root, MPI_COMM_WORLD);
          MPI_Reduce(current_x_local.data(), current_x_total.data(), Nt, MPI_DOUBLE, MPI_SUM, mpi_root, MPI_COMM_WORLD);
          MPI_Reduce(energy_band_local.data(), energy_band_total.data(), Nt, MPI_DOUBLE, MPI_SUM, mpi_root, MPI_COMM_WORLD);
          MPI_Reduce(energy_corr_local.data(), energy_corr_total.data(), Nt, MPI_DOUBLE, MPI_SUM, mpi_root, MPI_COMM_WORLD);

          for(int iter=0; iter<n_iter_rows; iter++){
            MPI_Reduce(jxt_iter_local[iter].data(), jxt_iter_total[iter].data(), jxt_iter_total[iter].size(), MPI_DOUBLE, MPI_SUM, mpi_root, MPI_COMM_WORLD);
          }

          // 5. ROOT PROCESS HANDLES THE MASTER OBSERVABLES FILE
          if(mpi_rank==mpi_root){
            if(checkpoint_exists){
              // Read and update observables from previous checkpoint
              // The brackets ensure jcheckpoint_file closes before out_file opens
              {
                  h5e::File jcheckpoint_file(output_dir + "obs_checkpoint.h5", h5e::File::ReadOnly);
                  std::vector<double> jxtcheckpoint = jcheckpoint_file.getDataSet("jxtnorm").read<std::vector<double>>();
                  std::vector<double> jytcheckpoint = jcheckpoint_file.getDataSet("jytnorm").read<std::vector<double>>();
                  std::vector<double> Ekintcheckpoint = jcheckpoint_file.getDataSet("Ekint").read<std::vector<double>>();
                  std::vector<double> Navgtcheckpoint = jcheckpoint_file.getDataSet("Navgt").read<std::vector<double>>();
                  std::vector<std::vector<double>> jxt_iter_checkpoint = jcheckpoint_file.getDataSet("jxt_iter").read<std::vector<std::vector<double>>>();

                  for(int ti=0; ti<t0; ti++){
                    jxt_total[ti] = jxtcheckpoint[ti];
                    jyt_total[ti] = jytcheckpoint[ti];
                    Ekint_total[ti] = Ekintcheckpoint[ti];
                    Navgt_total[ti] = Navgtcheckpoint[ti];
                  }
                  restore_iter_rows(jxt_iter_total, jxt_iter_checkpoint, t0);
                  restore_energy_rows(jcheckpoint_file, t0, current_x_total, energy_band_total, energy_corr_total);
              }
            }

            // Write new checkpoint observables
            h5e::File out_file(output_dir + "obs_checkpoint.h5", h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);
            h_nessi::detail::h5dump<std::vector<double>>(out_file, "jxtnorm", jxt_total);
            h_nessi::detail::h5dump<std::vector<double>>(out_file, "jytnorm", jyt_total);
            h_nessi::detail::h5dump<std::vector<double>>(out_file, "Ekint", Ekint_total);
            h_nessi::detail::h5dump<std::vector<double>>(out_file, "Navgt", Navgt_total);
            h_nessi::detail::h5dump<std::vector<std::vector<double>>>(out_file, "jxt_iter", jxt_iter_total);
            h_nessi::detail::h5dump<std::vector<double>>(out_file, "current_x", current_x_total);
            h_nessi::detail::h5dump<std::vector<double>>(out_file, "energy_band", energy_band_total);
            h_nessi::detail::h5dump<std::vector<double>>(out_file, "energy_corr", energy_corr_total);
            // root's per-step timings (restored for t < t0 on the restart; written to timings_file.h5 at the end)
            h_nessi::detail::h5dump<std::vector<double>>(out_file, "timing_updateBlocks", timing_upBlocks);
            h_nessi::detail::h5dump<std::vector<double>>(out_file, "timing_Extrapolate", timing_Extrapolate);
            h_nessi::detail::h5dump<std::vector<double>>(out_file, "timing_SelfEnergy", timing_SE);
            h_nessi::detail::h5dump<std::vector<double>>(out_file, "timing_dyson", timing_dyson);
          }
        }// checkpoint
      }// thread_id==0
      #pragma omp barrier
    } // time propagation loop  
  }//omp
  // gather observables from all ranks
  MPI_Reduce(jxt_local.data(), jxt_total.data(), jxt_total.size(), MPI_DOUBLE, MPI_SUM, mpi_root, MPI_COMM_WORLD);
  MPI_Reduce(jyt_local.data(), jyt_total.data(), jyt_total.size(), MPI_DOUBLE, MPI_SUM, mpi_root, MPI_COMM_WORLD);
  MPI_Reduce(Ekint_local.data(), Ekint_total.data(), Ekint_total.size(), MPI_DOUBLE, MPI_SUM, mpi_root, MPI_COMM_WORLD);
  MPI_Reduce(Navgt_local.data(), Navgt_total.data(), Navgt_total.size(), MPI_DOUBLE, MPI_SUM, mpi_root, MPI_COMM_WORLD);
  MPI_Reduce(current_x_local.data(), current_x_total.data(), Nt, MPI_DOUBLE, MPI_SUM, mpi_root, MPI_COMM_WORLD);
  MPI_Reduce(energy_band_local.data(), energy_band_total.data(), Nt, MPI_DOUBLE, MPI_SUM, mpi_root, MPI_COMM_WORLD);
  MPI_Reduce(energy_corr_local.data(), energy_corr_total.data(), Nt, MPI_DOUBLE, MPI_SUM, mpi_root, MPI_COMM_WORLD);

  for(int iter=0; iter<n_iter_rows; iter++){
    MPI_Reduce(jxt_iter_local[iter].data(), jxt_iter_total[iter].data(), jxt_iter_total[iter].size(), MPI_DOUBLE, MPI_SUM, mpi_root, MPI_COMM_WORLD);
  }

  for(int t = 0; t <= SolverOrder; t++) {
    for(int k = 0; k < Nk_rank; k++) {
      corrK_rank[k]->G_.update_blocks(I);
      corrK_rank[k]->Sigma_.update_blocks(I);
    }
  }

  double local_mem_usage = 0.0;
  double total_mem_usage = 0.0;
  for(int k = 0; k < Nk_rank; k++) {
    local_mem_usage += corrK_rank[k]->G_.get_memory_usage(false) + corrK_rank[k]->Sigma_.get_memory_usage(false);
  }

  MPI_Reduce(&local_mem_usage, &total_mem_usage, 1, MPI_DOUBLE, MPI_SUM, mpi_root, MPI_COMM_WORLD);

  if(mpi_rank==mpi_root){
    std::cout << "Total memory usage G and Sigma across all ranks: " << total_mem_usage  << " GB\n";
  }
  end = MPI_Wtime();

  if(mpi_rank==mpi_root){
    double elapsed_seconds= end -start;
    std::cout << "Time [propagation] = " << elapsed_seconds << "\n";
  }

  if(mpi_rank==mpi_root){

    std::cout << "Writing output files...\n";
    // update observables from previous checkpoint
    if(checkpoint_exists){
      h5e::File jcheckpoint_file(output_dir + "obs_checkpoint.h5", h5e::File::ReadOnly);
      std::vector<double> jxtcheckpoint = jcheckpoint_file.getDataSet("jxtnorm").read<std::vector<double>>();
      std::vector<double> jytcheckpoint = jcheckpoint_file.getDataSet("jytnorm").read<std::vector<double>>();
      std::vector<double> Ekintcheckpoint = jcheckpoint_file.getDataSet("Ekint").read<std::vector<double>>();
      std::vector<double> Navgcheckpoint = jcheckpoint_file.getDataSet("Navgt").read<std::vector<double>>();
      std::vector<std::vector<double>> jxt_iter_checkpoint = jcheckpoint_file.getDataSet("jxt_iter").read<std::vector<std::vector<double>>>();

      for(int ti=0; ti<t0; ti++){
        jxt_total[ti] = jxtcheckpoint[ti];
        jyt_total[ti] = jytcheckpoint[ti];
        Ekint_total[ti] = Ekintcheckpoint[ti];
        Navgt_total[ti] = Navgcheckpoint[ti];
      }
      restore_iter_rows(jxt_iter_total, jxt_iter_checkpoint, t0);
      restore_energy_rows(jcheckpoint_file, t0, current_x_total, energy_band_total, energy_corr_total);
    }

    //write new observables
    h5e::File new_out_file(output_dir + "obs.h5", h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);
    h_nessi::detail::h5dump<std::vector<double>>(new_out_file, "jxtnorm", jxt_total);
    h_nessi::detail::h5dump<std::vector<double>>(new_out_file, "jytnorm", jyt_total);
    h_nessi::detail::h5dump<std::vector<double>>(new_out_file, "Ekint", Ekint_total);
    h_nessi::detail::h5dump<std::vector<double>>(new_out_file, "Navgt", Navgt_total);
    h_nessi::detail::h5dump<std::vector<std::vector<double>>>(new_out_file, "jxt_iter", jxt_iter_total);
    // descriptions of the pre-WP8b datasets (data unchanged)
    {
      auto describe = [&](const std::string &name, const std::string &desc){
        new_out_file.getDataSet(name).createAttribute<std::string>("description", desc);
      };
      describe("jxtnorm", "<j_x>(t)/Amax (paper Eq. 26, spin summed). A(t) = +Amax theta(t) here (paper Eq. 29: -Amax), "
                          "so jxtnorm = -sigma(t) of paper Eq. 30 for the default step");
      describe("jytnorm", "<j_y>(t)/Amax (paper Eq. 26, spin summed)");
      describe("Ekint", "(2/N_k) sum_k (eps_k - mu~) rho_k(t) with the BARE eps_k (no A(t)) and the input mu~ (paper Eq. 27 "
                        "as printed); not the band energy of the driven system: see energy_band. Deprecated (kept for "
                        "compatibility): use energy_band");
      describe("Navgt", "<n_s>(t) = (1/N_k) sum_k rho_k(t), density per spin (paper Eq. 28)");
      describe("jxt_iter", "jxtnorm after each bootstrap (t <= k) or corrector (t > k) iteration; rows = iterations");
    }

    // ---- Energy bookkeeping (WP8b; conventions D-7, the same as SC_example). Per lattice site, spin summed.
    // Hamiltonian (paper Eq. 25): H(t) = sum_{k,s} eps_{k-A(t)} n_{k,s} + U sum_i n_{i,up} n_{i,dn} - mu N, with
    // eps_k = -2J(cos kx + cos ky). The code solves HF + second Born with the Hartree shift absorbed into the input
    // chemical potential (__MuChem= is mu~ = mu - U<n_s>, paper below Eq. 25; Navgt = <n_s> is conserved).
    // Galitskii-Migdal (thesis Eq. 4.29): one-body terms count fully, interaction terms with 1/2:
    //   energy_band  = (2/N_k) sum_k eps_{k-A(t)} rho_k(t)                          (Eq. 27 with the driven eps)
    //   energy_hf    = (1/2) Tr[rho Sigma^H] = (1/2) sum_s <n_s> U <n_-s> = U Navgt^2  (Sigma^H_s = U <n_-s>; Fock = 0)
    //   energy_corr  = (1/2) (2/N_k) sum_k Im[Sigma_2B,k * G_k]^<(t,t)              (dyson::gamma_integral = -i[.*.]^<)
    //   energy_total = energy_band + energy_hf + energy_corr  ( = <H> + mu N; mu N is constant and omitted)
    //   current_x    = <j_x>(t) = (2/N_k) sum_k v_{k-A(t)} rho_k(t), v = d eps/dk     (Eq. 26; = Amax * jxtnorm)
    //   efield       = E_x(t) = -dA_x/dt (Eq. 29; degree-k polynomial derivative of the A_x grid values)
    //   energy_deposited = E^j(t) = int_0^t E_x j_x dt' (Gregory quadrature of order k)
    // dE/dt = <dH/dt> = sum v (-dA/dt) n = E j, so energy_total(t) - energy_total(0) = energy_deposited(t) up to the
    // discretisation error (ctest MpiExampleEnergyBalance, __pulse= smooth). For the default step A = +Amax theta(t)
    // the kick happens between t = -1 (equilibrium, A = 0) and t = 0: efield = energy_deposited = 0 on the grid
    // t >= 0, energy_total(t) stays constant, and energy_total(0) already contains the kick energy.
    std::vector<double> energy_hf_total(Nt), energy_total_total(Nt), efield_total(Nt), energy_deposited_total(Nt);
    for(int t = 0; t < Nt; t++){
      energy_hf_total[t] = U * Navgt_total[t] * Navgt_total[t];
      energy_total_total[t] = energy_band_total[t] + energy_hf_total[t] + energy_corr_total[t];
    }
    {
      const int k = SolverOrder;
      for(int t = 0; t < Nt; t++){
        int st = std::min(std::max(t - k/2, 0), Nt - 1 - k);
        double d = 0.0;
        for(int l = 0; l <= k; l++) d += I.poly_diff(t - st, l) * lattice.A_[st + l].x();
        efield_total[t] = -d / dt;
      }
      for(int t = 0; t < Nt; t++){
        double e = 0.0;
        for(int j = 0; j <= std::max(t, k); j++) e += I.gregory_weights(t, j) * efield_total[j] * current_x_total[j];
        energy_deposited_total[t] = dt * e;
      }
    }
    auto dump_described = [&](const std::string &name, const std::vector<double> &v, const std::string &desc){
      h_nessi::detail::h5dump<std::vector<double>>(new_out_file, name, v);
      new_out_file.getDataSet(name).createAttribute<std::string>("description", desc);
    };
    dump_described("current_x", current_x_total,
      "<j_x>(t) = -(2i/N_k) sum_k v_{k-A(t)} G^<_k(t,t), v = d eps/dk = 2J sin(k_x - A_x - Ainit) (paper Eq. 26), "
      "spin summed, per site; = Amax * jxtnorm. Sign: A(t) enters as eps_{k-A(t)}, E = -dA/dt (Eq. 29)");
    dump_described("energy_band", energy_band_total,
      "band energy (2/N_k) sum_k eps_{k-A(t)} rho_k(t) = -(2i/N_k) sum_k eps_{k-A(t)} G^<_k(t,t), eps_k = "
      "-2J(cos kx + cos ky) WITHOUT mu (paper Eq. 27 with the driven dispersion); one-body: Galitskii-Migdal factor 1. "
      "Not equal to Ekint (bare eps_k without A(t), includes -mu)");
    dump_described("energy_hf", energy_hf_total,
      "(1/2) Tr[rho Sigma^H] = U <n_s>^2 = U Navgt^2 per site (Galitskii-Migdal HF part, thesis Eq. 4.29; the Hartree "
      "shift U<n_s> is absorbed in the input mu~ = mu - U<n_s>, paper Eq. 25; Fock = 0 for on-site U)");
    dump_described("energy_corr", energy_corr_total,
      "(1/2) (2/N_k) sum_k Im[Sigma_2B,k * G_k]^<(t,t) = (1/2) sum_spins (1/N_k) sum_k Re(-i[Sigma*G]^<) "
      "(Galitskii-Migdal correlation part, thesis Eq. 4.29; dyson::gamma_integral per k-point). For t > k, G is the "
      "converged corrector iterate and Sigma that of the last corrector iteration (not re-evaluated from the final G as "
      "in SC_example); the difference is bounded by ~StepMaxErr");
    dump_described("energy_total", energy_total_total,
      "energy_band + energy_hf + energy_corr = <H(t)> + mu N of paper Eq. 25 (mu N conserved, omitted); "
      "energy_total(t) - energy_total(0) = energy_deposited(t) up to the discretisation error");
    dump_described("efield", efield_total,
      "E_x(t) = -dA_x/dt (paper Eq. 29), degree-k polynomial derivative of the A_x grid values; the default step "
      "A = +Amax theta(t) gives 0 for t >= 0 (the kick lies between t = -1 and t = 0)");
    dump_described("energy_deposited", energy_deposited_total,
      "E^j(t) = int_0^t E_x(t') <j_x>(t') dt' (paper Eq. 29 field, thesis Eq. 6.17) = int efield * current_x, "
      "Gregory quadrature of order k");

    //write timings
    h5e::File dyson_file(output_dir + "dyson_timings.h5", h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);
    dyson_sol_vec[0].write_timing(dyson_file);

    h5e::File time_file(output_dir + "timings_file.h5", h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);
    h_nessi::detail::h5dump<std::vector<double>>(time_file, "updateBlocks", timing_upBlocks);
    h_nessi::detail::h5dump<std::vector<double>>(time_file, "Extrapolate", timing_Extrapolate);
    h_nessi::detail::h5dump<std::vector<double>>(time_file, "SelfEnergy", timing_SE);
    h_nessi::detail::h5dump<std::vector<double>>(time_file, "dyson", timing_dyson);
  }

  if(write_GS==1){
    if(!std::filesystem::exists(output_dir + "GS")){
      std::filesystem::create_directories(output_dir + "GS");
      std::cout << "Created " << output_dir << "GS/ directory\n";
    }
    for(int k=0;k<Nk_rank;k++){
      {
        h5e::File out_file(output_dir + "GS/GSigma" + std::to_string(comm.kindex_rank[k]) + ".h5", h5e::File::Overwrite | h5e::File::ReadWrite | h5e::File::Create);
        corrK_rank[k]->G_.write_to_hdf5(out_file, "G/");
        corrK_rank[k]->Sigma_.write_to_hdf5(out_file, "S/");
      }
    }
  }

  // write top output for each rank for memory usage monitoring
  if(write_tops==1){
    if(!std::filesystem::exists(output_dir + "tops")){
      std::filesystem::create_directories(output_dir + "tops");
      std::cout << "Created " << output_dir << "tops/ directory\n";
    }

    std::ostringstream filename;
    filename << output_dir << "tops/top_rank" << mpi_rank << ".txt";

    std::ofstream file(filename.str());
    if (!file) {
        std::cerr << "Error opening file for rank " << mpi_rank << "\n";
        MPI_Finalize();
        return 1;
    }

    FILE* topOutput = popen("top -b -n 1 -o %MEM", "r");
    if (!topOutput) { // Check if popen() failed
        std::cerr << "Error running top command for rank " << mpi_rank << "\n";
        file << "Error: popen() failed\n";
        file.close();
        MPI_Finalize();
        return 1;
    }

    char buffer[256];
    while (fgets(buffer, sizeof(buffer), topOutput)) {
        file << buffer;
    }

    pclose(topOutput);
    file.close();
  }


  if(mpi_rank==mpi_root){
    end_tot = MPI_Wtime();
    double elapsed_seconds= end_tot -start_tot;
    std::cout << "Total Time = " << elapsed_seconds << "\n";    
  }


  MPI_Finalize();
  return 0;
}

