// SPDX-License-Identifier: MIT
#pragma once
// Private source-only prototype. This is a thin helper over genuine Eigen
// Matrix/Map types, not a substitute matrix implementation. Include the exact
// selected upstream Eigen adapter first (all TUs must use one profile).
#ifndef EIGEN_CORE_H
#error "Include the configured genuine Eigen Core/Arduino adapter first"
#endif
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <limits>

namespace control_library { namespace arduino_profile {

namespace detail {
// numeric_limits<Integer>::digits is an integer constant expression even on
// the existing stock AVR standard shim, whose min()/max() are not constexpr.
// Derive the largest nonnegative value using unsigned value bits only.
// The shift is always in [0,wide_digits-1] for a supported integer type.
template<typename Integer>
struct NativeIntegerMaximum {
    static_assert(std::numeric_limits<Integer>::is_specialized && std::numeric_limits<Integer>::is_integer,"native integer limits specialization required");
    static constexpr int digits=std::numeric_limits<Integer>::digits;
    static constexpr int wide_digits=std::numeric_limits<unsigned long long>::digits;
    static_assert(digits>0 && digits<=wide_digits,"native integer value width must fit unsigned long long");
    static constexpr int safe_shift=(digits>0 && digits<=wide_digits)?wide_digits-digits:0;
    static constexpr unsigned long long value=(~0ULL)>>safe_shift;
};
// Verify the actual C target limits for the standard types used by the stock
// default Eigen Index and storage byte extent. No assumption of sizeof(int)=4.
static_assert(NativeIntegerMaximum<size_t>::value==static_cast<unsigned long long>(SIZE_MAX),"native size_t C limit agreement");
static_assert(NativeIntegerMaximum<ptrdiff_t>::value==static_cast<unsigned long long>(PTRDIFF_MAX),"native ptrdiff_t C limit agreement");
static_assert(NativeIntegerMaximum<int>::value==static_cast<unsigned long long>(INT_MAX),"native int C limit agreement");
static_assert(NativeIntegerMaximum<long>::value==static_cast<unsigned long long>(LONG_MAX),"native long C limit agreement");
} // namespace detail

/// Checked resize/buffer validation result (no hardware, no actual allocation policy).
enum class StorageStatus { ok, negative_shape, exceeds_capacity, null_buffer };

/// Requirements for an Eigen-owned runtime-shape matrix with fixed maximum storage.
/// The maxima come from the caller; limits are representability, not arbitrary board sizes.
template<typename Scalar,int MaxRows,int MaxCols>
struct BoundedStorageLimits {
    static_assert(MaxRows>0 && MaxCols>0,"positive finite compile-time maximum dimensions required");
    static_assert(std::numeric_limits<Eigen::Index>::is_signed && sizeof(Eigen::Index)<=sizeof(unsigned long long),"signed supported Eigen Index required");
    static constexpr unsigned long long coefficients = MaxRows>0 && MaxCols>0 ? static_cast<unsigned long long>(MaxRows)*static_cast<unsigned long long>(MaxCols) : 0ULL;
    static_assert(coefficients<=static_cast<unsigned long long>(INT_MAX),"Eigen int template coefficient product must be representable");
    static_assert(coefficients<=detail::NativeIntegerMaximum<Eigen::Index>::value,"Eigen Index coefficient product must be representable");
    static_assert(coefficients<=detail::NativeIntegerMaximum<size_t>::value/sizeof(Scalar),"native storage byte extent must be representable");
#if defined(EIGEN_STACK_ALLOCATION_LIMIT) && EIGEN_STACK_ALLOCATION_LIMIT>0
    static_assert(coefficients<=static_cast<unsigned long long>(EIGEN_STACK_ALLOCATION_LIMIT)/sizeof(Scalar),"configured genuine Eigen static allocation limit");
#endif
};

/// Caller-chosen finite capacity using Eigen's own static max-size DenseStorage.
/// The returned type is genuine Eigen::Matrix, with dynamic dimensions but
/// a finite template maximum. Own storage, creation and checked resize do not
/// require dynamic allocation for ordinary real scalar storage. Expressions,
/// decompositions, custom Scalar constructors, stack/SRAM usage are separate.
template<typename Scalar,int MaxRows,int MaxCols,int Options=(MaxRows==1 && MaxCols!=1 ? Eigen::RowMajor : Eigen::ColMajor)>
struct BoundedMatrixType : BoundedStorageLimits<Scalar,MaxRows,MaxCols> {
    using type=Eigen::Matrix<Scalar,Eigen::Dynamic,Eigen::Dynamic,Options,MaxRows,MaxCols>;
};

/// Resize an already genuine finite-max Eigen matrix, only after shape checks.
/// Rejected shape leaves matrix unchanged. Successful resize follows ordinary
/// Eigen resize semantics (does not promise preservation of previous coefficients).
/// This helper never selects the unbounded dynamic DenseStorage specialization.
template<typename Scalar,int Options,int MaxRows,int MaxCols>
StorageStatus try_resize(Eigen::Matrix<Scalar,Eigen::Dynamic,Eigen::Dynamic,Options,MaxRows,MaxCols>& matrix,Eigen::Index rows,Eigen::Index cols) {
    static_assert(BoundedStorageLimits<Scalar,MaxRows,MaxCols>::coefficients>0,"finite maximum storage required");
    if(rows<0 || cols<0)return StorageStatus::negative_shape;
    if(rows>static_cast<Eigen::Index>(MaxRows) || cols>static_cast<Eigen::Index>(MaxCols))return StorageStatus::exceeds_capacity;
    // rows*cols is representable because the finite maximum product is proven.
    matrix.resize(rows,cols);
    return StorageStatus::ok;
}

/// Validate a caller-owned scalar buffer before constructing an Eigen::Map.
/// No allocation or dereference. Capacity is in scalar elements, not bytes.
/// Zero-size shapes are permitted and may have null data; never dereference.
/// Caller owns lifetime/alignment and must not read/write beyond this extent.
/// This does not promise that arbitrary later Eigen operations allocate nothing.
template<typename Scalar>
StorageStatus validate_map_buffer(const Scalar* data,size_t element_capacity,Eigen::Index rows,Eigen::Index cols) {
    static_assert(std::numeric_limits<Eigen::Index>::is_signed && sizeof(Eigen::Index)<=sizeof(unsigned long long),"signed supported Eigen Index required");
    if(rows<0 || cols<0)return StorageStatus::negative_shape;
    if(rows==0 || cols==0)return StorageStatus::ok;
    if(!data)return StorageStatus::null_buffer;
    unsigned long long limit=static_cast<unsigned long long>(element_capacity);
    const unsigned long long byte_limit=detail::NativeIntegerMaximum<size_t>::value/sizeof(Scalar);
    const unsigned long long index_limit=detail::NativeIntegerMaximum<Eigen::Index>::value;
    if(limit>byte_limit)limit=byte_limit;
    if(limit>index_limit)limit=index_limit;
    const unsigned long long r=static_cast<unsigned long long>(rows),c=static_cast<unsigned long long>(cols);
    if(c>limit/r)return StorageStatus::exceeds_capacity;
    return StorageStatus::ok;
}

}} // namespace control_library::arduino_profile
