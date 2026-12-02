#include "h_nessi/utils.hpp"
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include "h_nessi/checks.hpp"


namespace h_nessi {
	const bool RHO_DIAGONAL=true;
	const bool RHO_HORIZONTAL=false;

namespace {
	// BUGS B38: Eigen 3.4.0's BDCSVD (divide and conquer) returns a wrong factorisation for some matrices of size >= 16,
	// complex AND real, with orthonormal U and V (so nothing looks wrong); fixed upstream in Eigen 3.4.1 (commit
	// 9c193db5), but the library accepts Eigen >= 3.4. H-NESSi therefore never calls BDCSVD: every SVD in the library
	// is a JacobiSVD, which is accurate unconditionally. The SVDs here are small (block ranks): on the graded arrow
	// matrices of the HODLR blocks the real JacobiSVD is as fast as the former verified BDCSVD up to n ~ 100 and 1.4x /
	// 1.8x slower at n = 150 / 200.

	// Thin SVD of a general complex matrix (JacobiSVD; non-square input is reduced by column-pivoting QR first).
	void jacobi_svd(const ZMatrix &M, ZMatrix &U, ZMatrix &V, DColVector &S) {
		Eigen::JacobiSVD<ZMatrix> svd(M, Eigen::ComputeThinU | Eigen::ComputeThinV);
		U = svd.matrixU(); V = svd.matrixV(); S = svd.singularValues();
	}
}  // namespace

	void svd( ZMatrix &M,ZMatrix &U,ZMatrix &V,DColVector &S){
		HNESSI_ASSERT(M.size() > 0, "svd", HNESSI_KV(M.rows()), HNESSI_KV(M.cols()));   // UT-1 (tier 1)
		jacobi_svd(M, U, V, S);
	}

	int tsvd( ZMatrix &M,ZMatrix &U,ZMatrix &V,DColVector &S,double svdtol){
		HNESSI_ASSERT(M.size() > 0 && svdtol >= 0, "tsvd", HNESSI_KV(M.rows()), HNESSI_KV(M.cols()),
		              HNESSI_KV(svdtol));   // UT-2 (tier 1)
		ZMatrix Uf, Vf;
		DColVector Sf;
		jacobi_svd(M, Uf, Vf, Sf);
		int epsrank=(Sf.array() >= svdtol).count();
		V=Vf.leftCols(epsrank);
		U=Uf.leftCols(epsrank);
		S=Sf.head(epsrank);
		return epsrank;
	}

	void svd( ZMatrix &M,DColVector &S){
		HNESSI_ASSERT(M.size() > 0, "svd", HNESSI_KV(M.rows()), HNESSI_KV(M.cols()));   // UT-1 (tier 1)
		Eigen::JacobiSVD<ZMatrix> svd(M);   // singular values only (B38: never BDCSVD)
		S = svd.singularValues();
	}

	void arrow_svd(const DColVector &s, const ZRowVector &w, double beta, ZMatrix &U, ZMatrix &V, DColVector &S){
		const int r = s.size();
		const int n = r + 1;
		HNESSI_ASSERT(w.size() == r && beta >= 0 && (s.array() >= 0).all(), "arrow_svd", HNESSI_KV(r),
		              HNESSI_KV(w.size()), HNESSI_KV(beta));   // tier 1
		// K = [diag(s) 0; w beta] = P A P^H with the real arrow matrix A = [diag(s) 0; |w| beta] and the diagonal unitary
		// P = diag(p_0, ..., p_{r-1}, 1), p_i = conj(w_i)/|w_i| (1 if w_i = 0):
		//   (P A P^H)_{ii} = |p_i|^2 s_i = s_i,  (P A P^H)_{r i} = |w_i| conj(p_i) = w_i,  (P A P^H)_{r r} = beta.
		// With A = U_A S V_A^T:  K = (P U_A) S (P V_A)^H, so U = P U_A and V = P V_A (row i times p_i), and the
		// singular values (order included) are those of A.
		Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n, n);   // column-major: what JacobiSVD uses internally
		ZColVector p = ZColVector::Ones(n);
		for (int i = 0; i < r; i++) {
			A(i, i) = s(i);
			const double a = std::abs(w(i));
			A(r, i) = a;
			if (a > 0) p(i) = std::conj(w(i)) / a;
		}
		A(r, r) = beta;

		// B38: JacobiSVD for every size (never BDCSVD). A is square, so JacobiSVD applies no QR preconditioner.
		Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
		const Eigen::MatrixXd &UA = svd.matrixU(), &VA = svd.matrixV();
		S = svd.singularValues();
		// tier 1: the returned factorisation reproduces A (to 50 n eps ||A||_F)
		HNESSI_ASSERT((A - UA * S.asDiagonal() * VA.transpose()).norm()
		                  <= 50.0 * n * std::numeric_limits<double>::epsilon() * A.norm(), "arrow_svd",
		              HNESSI_KV(n), HNESSI_KV(A.norm()), HNESSI_KV((A - UA * S.asDiagonal() * VA.transpose()).norm()));
		U = p.asDiagonal() * UA.cast<cplx>();
		V = p.asDiagonal() * VA.cast<cplx>();
	}
}
