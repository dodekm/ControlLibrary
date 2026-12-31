/// @file
/// @brief Fixed-size Eigen finite-horizon Krylov matrices and pivot-rank diagnostics.
/// @ingroup cl_modeling
#pragma once
#include <control_library/arduino/fixed_state_space.hpp>
#if !defined(ARDUINO)
#include <Eigen/LU>
#endif
#include <limits.h>
#include <math.h>

namespace control_library { namespace arduino_profile {

/// @cond CONTROL_LIBRARY_EIGEN_KRYLOV_INTERNAL
namespace fixed_krylov_detail {
// Eigen's compile-time row/column and coefficient-count template parameters use
// int. Check the real representability requirement before multiplying; do not
// impose a board-specific algorithm/dimension cap. Runtime memory and actual
// target compiler limits are separate from mathematical dimension validity.
template<int States,int Channels,int Samples> struct shape {
    static_assert(States>0&&Channels>=0&&Samples>=0,"Invalid fixed Krylov dimensions");
    enum { extent_fits=Channels==0 || (Channels>0 && Samples<=INT_MAX/Channels),
           extent=extent_fits?Samples*Channels:0 };
    static_assert(extent_fits,"Fixed Krylov extent does not fit Eigen int dimension");
    static_assert(extent==0||States<=INT_MAX/extent,"Fixed Krylov coefficient count does not fit Eigen int dimension");
};
// Keep zero-channel or zero-horizon Eigen objects, but do not instantiate
// unsupported coefficient/block/product accesses into their null storage.
template<class R,int N,int M,int H,bool Nonempty=(M>0&&H>0)>
struct reach;
template<class R,int N,int M,int H> struct reach<R,N,M,H,true> {
    typedef Eigen::Matrix<R,N,shape<N,M,H>::extent> Result;
    static bool run(const Eigen::Matrix<R,N,N>& A,const Eigen::Matrix<R,N,M>& B,Result& dst) {
        Eigen::Matrix<R,N,M> block=B,next;
        for (int k=0;k<H;++k) {
            dst.template block<N,M>(0,k*M)=block;
            if (k+1<H) {
                next.noalias()=A*block;
                if (!fixed_eigen_detail::finite(next))return false;
                block=next;
            }
        }
        return true;
    }
};
template<class R,int N,int M,int H> struct reach<R,N,M,H,false> {
    typedef Eigen::Matrix<R,N,shape<N,M,H>::extent> Result;
    static bool run(const Eigen::Matrix<R,N,N>&,const Eigen::Matrix<R,N,M>&,Result&) {return true;}
};
template<class R,int N,int P,int H,bool Nonempty=(P>0&&H>0)>
struct observe;
template<class R,int N,int P,int H> struct observe<R,N,P,H,true> {
    typedef Eigen::Matrix<R,shape<N,P,H>::extent,N> Result;
    static bool run(const Eigen::Matrix<R,N,N>& A,const Eigen::Matrix<R,P,N>& C,Result& dst) {
        Eigen::Matrix<R,P,N> block=C,next;
        for (int k=0;k<H;++k) {
            dst.template block<P,N>(k*P,0)=block;
            if (k+1<H) {
                next.noalias()=block*A;
                if (!fixed_eigen_detail::finite(next))return false;
                block=next;
            }
        }
        return true;
    }
};
template<class R,int N,int P,int H> struct observe<R,N,P,H,false> {
    typedef Eigen::Matrix<R,shape<N,P,H>::extent,N> Result;
    static bool run(const Eigen::Matrix<R,N,N>&,const Eigen::Matrix<R,P,N>&,Result&) {return true;}
};
} // namespace fixed_krylov_detail
/// @endcond

/// @brief Fixed Eigen horizontal reachability block matrix type for H samples.
/// @tparam Real Native float or double scalar.
/// @tparam States Positive state dimension.
/// @tparam Inputs Nonnegative input dimension.
/// @tparam Samples Nonnegative compile-time horizon.
template<class Real,int States,int Inputs,int Samples>
using FixedReachabilityMatrix=Eigen::Matrix<Real,States,fixed_krylov_detail::shape<States,Inputs,Samples>::extent>;

/// @brief Fixed Eigen vertical observability block matrix type for H samples.
/// @tparam Real Native float or double scalar.
/// @tparam States Positive state dimension.
/// @tparam Outputs Nonnegative output dimension.
/// @tparam Samples Nonnegative compile-time horizon.
template<class Real,int States,int Outputs,int Samples>
using FixedObservabilityMatrix=Eigen::Matrix<Real,fixed_krylov_detail::shape<States,Outputs,Samples>::extent,States>;

/// @brief Form [B, AB, ..., A^(Samples-1)B] for a fixed discrete model.
/// @details Native genuine Eigen matrix products; no square powers formed.
/// Empty horizon/channel produces a fixed zero-column matrix. Direct
/// feedthrough and sample period do not multiply any block; the complete
/// model is still validated. Only successful computation writes the result.
/// @tparam Samples Nonnegative compile-time number of blocks.
/// @tparam Real Native scalar.
/// @tparam States Positive state dimension.
/// @tparam Inputs Nonnegative input dimension.
/// @tparam Outputs Nonnegative output dimension.
/// @param model Finite fixed discrete model with positive nominal period.
/// @param matrix Result in original state/input units, written only on success.
/// @return Success, invalid configuration, or numerical failure (nonfinite block).
template<int Samples,class Real,int States,int Inputs,int Outputs>
inline embedded::Status fixed_reachability_matrix(const FixedDiscreteStateSpace<Real,States,Inputs,Outputs>& model,
                                                    FixedReachabilityMatrix<Real,States,Inputs,Samples>& matrix) {
    const embedded::Status valid=validate_fixed_model(model);if (!embedded::succeeded(valid))return valid;
    FixedReachabilityMatrix<Real,States,Inputs,Samples> result;
    if (!fixed_krylov_detail::reach<Real,States,Inputs,Samples>::run(model.A,model.B,result))return embedded::Status::numerical_failure;
    fixed_eigen_detail::copy(matrix,result);return embedded::Status::ok;
}

/// @brief Form [C; CA; ...; CA^(Samples-1)] for a fixed discrete model.
/// @details Native genuine Eigen matrix products and one previous block.
/// Empty horizon/channel yields a fixed zero-row matrix; D excluded from the
/// state observability matrix. Nonfinite generated block leaves output alone.
/// @tparam Samples Nonnegative compile-time number of blocks.
/// @tparam Real Native scalar.
/// @tparam States Positive state dimension.
/// @tparam Inputs Nonnegative input dimension.
/// @tparam Outputs Nonnegative output dimension.
/// @param model Finite fixed discrete model with positive nominal period.
/// @param matrix Result in original output/state units, written only on success.
/// @return Success, invalid configuration, or numerical failure.
template<int Samples,class Real,int States,int Inputs,int Outputs>
inline embedded::Status fixed_observability_matrix(const FixedDiscreteStateSpace<Real,States,Inputs,Outputs>& model,
                                                    FixedObservabilityMatrix<Real,States,Outputs,Samples>& matrix) {
    const embedded::Status valid=validate_fixed_model(model);if (!embedded::succeeded(valid))return valid;
    FixedObservabilityMatrix<Real,States,Outputs,Samples> result;
    if (!fixed_krylov_detail::observe<Real,States,Outputs,Samples>::run(model.A,model.C,result))return embedded::Status::numerical_failure;
    fixed_eigen_detail::copy(matrix,result);return embedded::Status::ok;
}

/// @brief Native pivot-rank diagnostic (not a singular-value rank or certificate).
/// @tparam Real Native scalar shared by the supplied Eigen coefficient matrix.
template<class Real> struct FixedPivotRankResult {
    int rank; ///< Number of computed LU pivots satisfying the selected numerical tolerance.
    int rows; ///< Number of input matrix rows.
    int columns; ///< Number of input matrix columns.
    Real relative_pivot_tolerance; ///< Actual nonnegative multiplier of the largest computed pivot.
    Real normalization_scale; ///< Positive power of two not exceeding largest original coefficient magnitude (zero for empty/zero).
    Real largest_normalized_pivot; ///< Largest absolute pivot of normalized Eigen LU (zero for zero/empty matrix).
    /// @brief Initialize all diagnostic fields to zero; not a success sentinel.
    FixedPivotRankResult() noexcept : rank(0),rows(0),columns(0),relative_pivot_tolerance(Real(0)),normalization_scale(Real(0)),largest_normalized_pivot(Real(0)) {}
};

/// @cond CONTROL_LIBRARY_EIGEN_KRYLOV_INTERNAL
namespace fixed_krylov_detail {
template<class R,int Rows,int Cols,bool Nonempty=(Rows>0&&Cols>0)>
struct pivot_rank;
template<class R,int Rows,int Cols> struct pivot_rank<R,Rows,Cols,true> {
    typedef Eigen::Matrix<R,Rows,Cols> Matrix;
    static bool run(const Matrix& mat,FixedPivotRankResult<R>& result) {
        R peak=R(0);
        for (int col=0;col<Cols;++col)for (int row=0;row<Rows;++row) {
            const R mag=embedded::detail::magnitude(mat(row,col));if (mag>peak)peak=mag;
        }
        if (peak==R(0))return true;
        // Binary32/64 native double contains a binary32 float exactly, and
        // the represented scale itself is a power of two in the native range.
        int exponent=0;
        (void)::frexp(static_cast<double>(peak),&exponent);
        const R scale=static_cast<R>(::ldexp(1.0,exponent-1));
        if (!embedded::detail::finite(scale)||!(scale>R(0))||scale>peak)return false;
        result.normalization_scale=scale;
        Matrix normalized;
        for (int col=0;col<Cols;++col)for (int row=0;row<Rows;++row) {
            const R raw=mat(row,col),value=raw/scale;
            // Avoid an explicit reciprocal (which itself could overflow for
            // tiny scale). Dyadic division preserves represented values when
            // representable; verify by multiplying back to detect loss of a
            // nonzero direction OR low subnormal bits in normalization.
            if (!embedded::detail::finite(value)||value*scale!=raw)return false;
            normalized(row,col)=value;
        }
        Eigen::FullPivLU<Matrix> lu(normalized);
        const R maxpivot=lu.maxPivot();
        if (!fixed_eigen_detail::finite(lu.matrixLU())||!embedded::detail::finite(maxpivot)||!(maxpivot>R(0)))return false;
        result.largest_normalized_pivot=maxpivot;
        // No computed absolute pivot exceeds the largest pivot. Large finite
        // thresholds can therefore return zero without an overflowing product.
        if (result.relative_pivot_tolerance>=R(1))return true;
        lu.setThreshold(result.relative_pivot_tolerance);
        const Eigen::Index rank=lu.rank();
        if (rank<0||rank>Rows||rank>Cols)return false;
        result.rank=static_cast<int>(rank);return true;
    }
};
template<class R,int Rows,int Cols> struct pivot_rank<R,Rows,Cols,false> {
    static bool run(const Eigen::Matrix<R,Rows,Cols>&,FixedPivotRankResult<R>&) {return true;}
};
} // namespace fixed_krylov_detail
/// @endcond

/// @brief Estimate fixed real matrix rank with genuine Eigen full-pivot LU.
/// @details Normalize by a representable binary power not exceeding the largest
/// original coefficient magnitude, refusing a coefficient that cannot be
/// recovered by exact-native rescaling before computing LU. Uses Eigen LU
/// rank criterion: strict absolute computed pivot > largest absolute computed
/// pivot times the actual relative tolerance, in native precision. Any finite
/// negative tolerance requests Eigen's epsilon*min(rows,columns) default.
/// A zero/empty matrix has rank zero without instantiating computation on null
/// storage. A finite multiplier >=1 also gives zero numerical rank. This is
/// distinct from the existing desktop singular-value rank: finite cancellation,
/// conditioning and factorization errors can change numerical rank. No exact
/// rank, stability, controllability/observability or physical certification.
/// The adapter requests fixed-size matrices; actual Eigen evaluator storage,
/// allocation/assertion policy and feasible target execution are separate gates.
/// @tparam Real Native float or double scalar.
/// @tparam Rows Nonnegative compile-time row count.
/// @tparam Cols Nonnegative compile-time column count.
/// @param matrix Finite fixed Eigen coefficient matrix, unmodified.
/// @param relative_tolerance Finite multiplier (negative selects default).
/// @param result Diagnostic written only on success.
/// @return Success, invalid input, or numerical failure.
template<class Real,int Rows,int Cols>
inline embedded::Status fixed_pivot_rank(const Eigen::Matrix<Real,Rows,Cols>& matrix,
                                          Real relative_tolerance,FixedPivotRankResult<Real>& result) {
    static_assert(Rows>=0&&Cols>=0,"Fixed numerical rank requires fixed nonnegative dimensions");
    if (!embedded::detail::finite(relative_tolerance)||!fixed_eigen_detail::finite(matrix))return embedded::Status::invalid_input;
    FixedPivotRankResult<Real> next;next.rows=Rows;next.columns=Cols;
    const int diagonal=Rows<Cols?Rows:Cols;
    next.relative_pivot_tolerance=relative_tolerance<Real(0)?Eigen::NumTraits<Real>::epsilon()*static_cast<Real>(diagonal):relative_tolerance;
    if (!embedded::detail::finite(next.relative_pivot_tolerance)||next.relative_pivot_tolerance<Real(0))return embedded::Status::numerical_failure;
    if (!fixed_krylov_detail::pivot_rank<Real,Rows,Cols>::run(matrix,next))return embedded::Status::numerical_failure;
    result=next;return embedded::Status::ok;
}

/// @brief Estimate finite-horizon reachability pivot rank from its Krylov matrix.
/// @tparam Samples Nonnegative compile-time block count (States gives the full Kalman matrix).
/// @tparam Real Native scalar.
/// @tparam States Positive state dimension.
/// @tparam Inputs Nonnegative input dimension.
/// @tparam Outputs Nonnegative output dimension.
/// @param model Finite fixed discrete model.
/// @param relative_tolerance Finite pivot multiplier; negative selects LU default.
/// @param result Numerical diagnostic written only on success.
/// @return Success, invalid configuration/input, or numerical failure.
template<int Samples,class Real,int States,int Inputs,int Outputs>
inline embedded::Status fixed_reachability_rank(const FixedDiscreteStateSpace<Real,States,Inputs,Outputs>& model,
                                                  Real relative_tolerance,FixedPivotRankResult<Real>& result) {
    if (!embedded::detail::finite(relative_tolerance))return embedded::Status::invalid_input;
    FixedReachabilityMatrix<Real,States,Inputs,Samples> matrix;
    const embedded::Status status=fixed_reachability_matrix<Samples>(model,matrix);
    if (!embedded::succeeded(status))return status;
    return fixed_pivot_rank(matrix,relative_tolerance,result);
}

/// @brief Estimate finite-horizon observability pivot rank from its Krylov matrix.
/// @tparam Samples Nonnegative compile-time block count (States gives the full Kalman matrix).
/// @tparam Real Native scalar.
/// @tparam States Positive state dimension.
/// @tparam Inputs Nonnegative input dimension.
/// @tparam Outputs Nonnegative output dimension.
/// @param model Finite fixed discrete model.
/// @param relative_tolerance Finite pivot multiplier; negative selects LU default.
/// @param result Numerical diagnostic written only on success.
/// @return Success, invalid configuration/input, or numerical failure.
template<int Samples,class Real,int States,int Inputs,int Outputs>
inline embedded::Status fixed_observability_rank(const FixedDiscreteStateSpace<Real,States,Inputs,Outputs>& model,
                                                  Real relative_tolerance,FixedPivotRankResult<Real>& result) {
    if (!embedded::detail::finite(relative_tolerance))return embedded::Status::invalid_input;
    FixedObservabilityMatrix<Real,States,Outputs,Samples> matrix;
    const embedded::Status status=fixed_observability_matrix<Samples>(model,matrix);
    if (!embedded::succeeded(status))return status;
    return fixed_pivot_rank(matrix,relative_tolerance,result);
}

} } // namespace control_library::arduino_profile
