#pragma once

#include <cmath>
#include <cstdint>
#include <limits>

#ifdef __CUDACC__
#define FILTER_MATH __host__ __device__ inline
#else
#define FILTER_MATH inline
#endif

// Fixed-size dense storage shared by the host trajectory driver and the CUDA
// kernels. Matrices are row-major; Matrix<S, R> is a column vector. read/write
// mirror the last two dims of a contiguous ATen tensor.
namespace filtering::fixed {

template <typename Scalar, int Rows, int Columns = 1>
struct Matrix {
    Scalar values[Rows][Columns]{};

    FILTER_MATH Scalar* operator[](int row) { return values[row]; }
    FILTER_MATH const Scalar* operator[](int row) const { return values[row]; }
};

template <int Rows, int Columns, typename Scalar>
FILTER_MATH Matrix<Scalar, Rows, Columns> read(const Scalar* buffer) {
    Matrix<Scalar, Rows, Columns> result;
    for (int row = 0; row < Rows; ++row) {
        for (int column = 0; column < Columns; ++column) {
            result[row][column] = buffer[row * Columns + column];
        }
    }
    return result;
}

template <typename S, int Rows, int Columns>
FILTER_MATH void write(S* buffer, const Matrix<S, Rows, Columns>& value) {
    for (int row = 0; row < Rows; ++row) {
        for (int column = 0; column < Columns; ++column) {
            buffer[row * Columns + column] = value[row][column];
        }
    }
}

template <typename S, int Size>
FILTER_MATH Matrix<S, Size, Size> identity() {
    Matrix<S, Size, Size> result;
    for (int index = 0; index < Size; ++index) {
        result[index][index] = 1;
    }
    return result;
}

template <typename S, int Rows, int Columns>
FILTER_MATH auto transpose(const Matrix<S, Rows, Columns>& source) {
    Matrix<S, Columns, Rows> result;
    for (int row = 0; row < Rows; ++row) {
        for (int column = 0; column < Columns; ++column) {
            result[column][row] = source[row][column];
        }
    }
    return result;
}

template <typename S, int Rows, int Inner, int Columns>
FILTER_MATH auto operator*(const Matrix<S, Rows, Inner>& left, const Matrix<S, Inner, Columns>& right) {
    Matrix<S, Rows, Columns> result;
    for (int row = 0; row < Rows; ++row) {
        for (int column = 0; column < Columns; ++column) {
            for (int inner = 0; inner < Inner; ++inner) {
                result[row][column] += left[row][inner] * right[inner][column];
            }
        }
    }
    return result;
}

// Accumulate scale * source into result without a temporary matrix. The in-place
// form keeps the device code free of register-heavy intermediate copies.
template <typename S, int Rows, int Columns>
FILTER_MATH void accumulate(Matrix<S, Rows, Columns>& result,
                            const Matrix<S, Rows, Columns>& source, S scale) {
    for (int row = 0; row < Rows; ++row) {
        for (int column = 0; column < Columns; ++column) {
            result[row][column] += scale * source[row][column];
        }
    }
}

template <typename S, int Rows, int Columns>
FILTER_MATH auto operator+(Matrix<S, Rows, Columns> left, const Matrix<S, Rows, Columns>& right) {
    accumulate(left, right, S(1));
    return left;
}

template <typename S, int Rows, int Columns>
FILTER_MATH auto operator-(Matrix<S, Rows, Columns> left, const Matrix<S, Rows, Columns>& right) {
    accumulate(left, right, S(-1));
    return left;
}

// result += scale * left * right^T for column vectors left (Rows) and right (Columns).
template <typename S, int Rows, int Columns>
FILTER_MATH void accumulate_outer(Matrix<S, Rows, Columns>& result,
                                  const Matrix<S, Rows>& left,
                                  const Matrix<S, Columns>& right, S scale) {
    for (int row = 0; row < Rows; ++row) {
        for (int column = 0; column < Columns; ++column) {
            result[row][column] += scale * left[row][0] * right[column][0];
        }
    }
}

// Average each off-diagonal pair; symmetrization removes the drift introduced by
// sequential covariance updates.
template <typename S, int Size>
FILTER_MATH auto symmetric(Matrix<S, Size, Size> value) {
    for (int row = 0; row < Size; ++row) {
        for (int column = 0; column < row; ++column) {
            value[row][column] = value[column][row] = (value[row][column] + value[column][row]) / 2;
        }
    }
    return value;
}

// In-place lower Cholesky factorization. Returns false when a pivot is not
// strictly positive, which is how a non-positive-definite covariance surfaces.
template <typename S, int Size>
FILTER_MATH bool cholesky(const Matrix<S, Size, Size>& value, Matrix<S, Size, Size>& lower) {
    for (int row = 0; row < Size; ++row) {
        for (int column = 0; column <= row; ++column) {
            auto pivot = value[row][column];
            for (int index = 0; index < column; ++index) {
                pivot -= lower[row][index] * lower[column][index];
            }
            if (row == column) {
                if (!(pivot > 0)) {
                    return false;
                }
                lower[row][column] = std::sqrt(pivot);
            } else {
                lower[row][column] = pivot / lower[column][column];
            }
        }
    }
    return true;
}

// Solve gain @ prior = cross, equivalently prior @ gain^T = cross^T, for gain
// (State x Measurement). The diagonal equilibration keeps the Cholesky factor
// well scaled when measurement units differ; forward/back substitution then
// solves one state component at a time.
template <typename S, int State, int Measurement>
FILTER_MATH bool solve_gain(const Matrix<S, Measurement, Measurement>& prior,
                            const Matrix<S, State, Measurement>& cross,
                            Matrix<S, State, Measurement>& gain) {
    S scales[Measurement];
    for (int axis = 0; axis < Measurement; ++axis) {
        scales[axis] = std::sqrt(prior[axis][axis]);
    }
    Matrix<S, Measurement, Measurement> equilibrated, lower;
    for (int row = 0; row < Measurement; ++row) {
        for (int column = 0; column < Measurement; ++column) {
            equilibrated[row][column] = prior[row][column] / (scales[row] * scales[column]);
        }
    }
    if (!cholesky(equilibrated, lower)) {
        return false;
    }
    for (int component = 0; component < State; ++component) {
        S solution[Measurement];
        for (int row = 0; row < Measurement; ++row) {
            auto value = cross[component][row] / scales[row];
            for (int column = 0; column < row; ++column) {
                value -= lower[row][column] * solution[column];
            }
            solution[row] = value / lower[row][row];
        }
        for (int row = Measurement - 1; row >= 0; --row) {
            auto value = solution[row];
            for (int column = row + 1; column < Measurement; ++column) {
                value -= lower[column][row] * solution[column];
            }
            solution[row] = value / lower[row][row];
            gain[component][row] = solution[row] / scales[row];
        }
    }
    return true;
}

}  // namespace filtering::fixed
