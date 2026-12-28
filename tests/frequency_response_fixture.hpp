#pragma once

#include <control_library/analysis.hpp>

#include <cmath>
#include <stdexcept>

namespace control_library::test_support {

struct ResonantResponseFixture {
    Matrix state, input, output, direct;
    Matrix modal_input, modal_output;
    Vector real_part, imaginary_part;
    double sample_time{0.125};
};

inline ResonantResponseFixture resonant_response_fixture(Eigen::Index n, Eigen::Index inputs,
                                                        Eigen::Index outputs, double damping,
                                                        bool discrete) {
    if (n < 2 || (n & (n - 1)) != 0)
        throw std::invalid_argument("Resonance fixture needs a power-of-two state dimension");
    Matrix mixing = Matrix::Ones(1, 1);
    for (Eigen::Index width = 1; width < n; width *= 2) {
        Matrix expanded(2 * width, 2 * width);
        expanded.topLeftCorner(width, width) = mixing;
        expanded.topRightCorner(width, width) = mixing;
        expanded.bottomLeftCorner(width, width) = mixing;
        expanded.bottomRightCorner(width, width) = -mixing;
        mixing.swap(expanded);
    }

    ResonantResponseFixture fixture;
    fixture.real_part.resize(n / 2);
    fixture.imaginary_part.resize(n / 2);
    Matrix modal = Matrix::Zero(n, n);
    for (Eigen::Index k = 0; k < n / 2; ++k) {
        const double loss = damping * (1.0 + 0.125 * (k % 7));
        const double frequency = 1.5 + 0.0625 * ((k * 11 + k * k * 7) % 41) + 0x1p-9 * k;
        const double real = discrete ? 0.0 : -loss;
        const double imaginary = discrete ? 1.0 - loss : frequency;
        fixture.real_part(k) = real;
        fixture.imaginary_part(k) = imaginary;
        modal.block<2, 2>(2 * k, 2 * k) << real, -2.0 * imaginary, 0.5 * imaginary, real;
    }
    fixture.modal_input.resize(n, inputs);
    fixture.modal_output.resize(outputs, n);
    fixture.direct.resize(outputs, inputs);
    for (Eigen::Index j = 0; j < inputs; ++j) {
        for (Eigen::Index i = 0; i < n; ++i)
            fixture.modal_input(i, j) = 0x1p-5 * (((i + 1) * (j + 3) + i * i) % 31 - 15);
        for (Eigen::Index i = 0; i < outputs; ++i)
            fixture.direct(i, j) = 0x1p-8 * ((i + 3 * j) % 7 - 3);
    }
    for (Eigen::Index j = 0; j < n; ++j)
        for (Eigen::Index i = 0; i < outputs; ++i)
            fixture.modal_output(i, j) = 0x1p-5 * (((i + 2) * (j + 1) + j * j) % 37 - 18);

    // The Sylvester matrix has integer entries and inverse W^T/n.
    // All coefficients are dyadic, so the dense fixture preserves the poles.
    fixture.state = (mixing * modal * mixing.transpose()) / static_cast<double>(n);
    fixture.input = mixing * fixture.modal_input;
    fixture.output = (fixture.modal_output * mixing.transpose()) / static_cast<double>(n);
    return fixture;
}

inline ComplexMatrix resonant_response_reference(const ResonantResponseFixture& fixture, Complex point) {
    ComplexMatrix response(fixture.modal_input.rows(), fixture.modal_input.cols());
    for (Eigen::Index k = 0; k < fixture.real_part.size(); ++k) {
        const Complex diagonal = point - fixture.real_part(k);
        const double imaginary = fixture.imaginary_part(k);
        const Complex pole_offset(0.0, imaginary);
        const Complex determinant = (diagonal - pole_offset) * (diagonal + pole_offset);
        response.row(2 * k) = (diagonal * fixture.modal_input.row(2 * k).cast<Complex>() -
                               2.0 * imaginary * fixture.modal_input.row(2 * k + 1).cast<Complex>()) /
                              determinant;
        response.row(2 * k + 1) = (0.5 * imaginary * fixture.modal_input.row(2 * k).cast<Complex>() +
                                   diagonal * fixture.modal_input.row(2 * k + 1).cast<Complex>()) /
                                  determinant;
    }
    return fixture.modal_output.cast<Complex>() * response + fixture.direct.cast<Complex>();
}

} // namespace control_library::test_support
