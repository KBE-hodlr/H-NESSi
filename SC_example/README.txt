To run this example, the program should be called as
/path/to/SC.x input.inp /path/to/output.h5 phi_input.h5

phi_input.h5 must contain a dataset "phi" with at least nt entries (the shipped file has 32768); the drive is
phi(t) = __phi0 * phi[t], t = 0..nt-1. The program stops with an error message if the file is too short.

Observables in output.h5 (complex 1x1 functions "<name>/data", shape {nt+1,1,1}, t = -1..nt-1; t = -1 is not computed).
All traces are Nambu traces (sum over both spins). The energy conventions are fixed by energy conservation:
energy_total(t) - energy_total(0) = energy_deposited(t) up to the discretisation error (checked by the ctest
ScExampleEnergyBalance).
  current           j(t) = Im Tr[sigma_z (Gamma_L - Gamma_R)](t), Gamma_{R/L} = -i[G*Delta_{L/R}]^<(t,t) (paper Eqs. 18-19;
                    the crossed R/L labels are intended). Physical value = IMAGINARY part.
  efield            pump field E_P(t) = d phi/dt (real; phi = __phi0 * phi[t] is the Peierls phase A(t)).
  energy_deposited  E^j(t) = int_0^t E_P(s) j(s) ds (real).
  energy_hf         (1/2) Tr[rho(t) Sigma^HF(t)]                    } Galitskii-Migdal interaction energy
  energy_corr       (1/2) Im Tr[Sigma_2B * G]^<(t,t)                 }
  energy_hyb        Im Tr[Delta * G]^<(t,t) (no factor 1/2: lattice hopping energy; paper Eq. 20 prints a 1/2)
  energy_total      energy_hf + energy_corr + energy_hyb (the constant Hartree/mu term at half filling is omitted)
For the energies the physical value is the REAL part. Each group carries a "description" attribute with its formula.
(Earlier versions wrote "current" with the opposite sign, "energy_kin" = energy_hyb and "energy_pot" = 2*energy_corr.)

Checkpoint / restart (optional 4th argument):
  /path/to/SC.x input.inp output.h5 phi_input.h5 checkpoint.h5
Without the 4th argument the program behaves exactly as before (no checkpoints, default signal handling); the
output has three additional datasets diag/niter (corrector iterations per time step), diag/step_seconds and
diag/n_restarts. With it:
  * if checkpoint.h5 exists, the run restarts from it (it must be complete and written with the same parameters and
    drive, otherwise SC.x refuses with a message) and continues after the checkpointed time step;
  * checkpoints are written to checkpoint.h5 (replaced atomically: written as checkpoint.h5.tmp, verified, renamed),
    together with an observables snapshot checkpoint_obs.h5 (rho, energies, current, ... up to the last finished step):
      - every __ckpt_interval= seconds of wall time (default 14400; 0 = never);
      - on SIGUSR1 or SIGTERM (e.g. sbatch --signal=USR1@600), or __ckpt_lead= seconds (default 900) before the
        deadline given in the environment (HNESSI_DEADLINE or SLURM_JOB_END_TIME, epoch seconds): checkpoint and exit
        with code 99, so that a job script can resubmit the same command line;
      - after time step __stop_tstp= (checkpoint, exit code 99; deterministic, used by the tests);
      - after the last time step, before the final block flush (the seed for a continuation, see SC_extend.x);
  * __nt_stop= (< __nt=) propagates only t < nt_stop on the HODLR grid of __nt=; the run writes its final checkpoint
    and the observables (not G) to output.h5. Rerunning with the same input minus __nt_stop= continues to __nt=.
  * __ckpt_keep_prev= 1 keeps the previous checkpoint as checkpoint.h5.prev.
A restart reproduces the uninterrupted run bitwise (ctest ScExampleRestart). Optional keys of the Matsubara start:
__eta= / __eta_steps= (symmetry-breaking seed, default 1e-4 for 5 iterations) and the environment variable
SC_SEED_MAT=<output.h5 of a run with the same DLR lambda/eps> (start from its G^M). The checkpoint format is in
SC_checkpoint.hpp (shared with SC_extend.x).

Continuing a run on a longer time grid: SC_extend.x (SC_extend.cpp, the same model without the observables)
  /path/to/SC_extend.x input.inp phi_input.h5 output.h5 checkpoint.h5
If checkpoint.h5 does not exist, the run starts from scratch; if it exists (written by an earlier SC_extend.x run, or
by SC.x with a checkpoint file, with a smaller __nt=), G and Sigma are re-gridded to the __nt= / __nlevel= of input.inp
and the time stepping continues after the last step of that run. A change of nt needs a dyson object for the new nt
(dyson requires G.nt() <= its nt): SC_extend.x builds it from the checkpoint with the new nt. Every run (re)writes
checkpoint.h5 after its last time step, so extensions can be chained (e.g. __nt= 64, then 128 with __nlevel= +1, then
256 with __nlevel= +2). Doubling nt and adding one level gives a result bitwise identical to an uninterrupted run (of
SC_extend.x and, for G, of SC.x); other choices agree to O(svdtol). __h=, __beta=, __U=, __phi0=, __SolverOrder=,
__epsdlr= and __lambda= must stay the same (svdtol/svddelta are taken from the checkpoint), and phi_input.h5 must
cover the new nt and agree with the drive of the checkpointed run. See agent_docs/12 §6.5 and the ctests
ScExtendExample, ScExampleRestart.
