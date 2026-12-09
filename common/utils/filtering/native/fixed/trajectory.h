#pragma once

#include <cstdint>

#include "fixed/rotation.h"
#include "fixed/schedule.h"

// Per-track trajectory driver shared by the CPU and CUDA launch paths. One call
// owns one track: a forward pass over all frames, then an optional RTS smoothing
// pass over the same history buffer.
namespace filtering::fixed {

// Row 0 is position, row 1 velocity, row 2 acceleration; columns are x/y/z. The
// 3x3 covariance is shared by the three axes of one track. `transition` is the
// per-step CA transition reused as the smoother link.
template <typename S>
struct PositionFrame {
    Matrix<S, 3, 3> state;
    Matrix<S, 3, 3> covariance;
    Matrix<S, 3, 3> predicted;
    Matrix<S, 3, 3> prior;
    Matrix<S, 3, 3> transition;
};

// One constant-acceleration Kalman step. `dt` is seconds, qv/qa are the
// continuous velocity/acceleration noise densities for this transition, and a
// null measurement performs prediction only.
template <typename S>
FILTER_MATH void position_step(PositionFrame<S>& frame, const PositionFrame<S>& previous,
                               const S* measurement, S noise, double dt, S qv, S qa) {
    auto square = dt * dt;
    auto cube = square * dt;
    auto fourth = cube * dt;
    auto fifth = fourth * dt;
    frame.transition = {{{1, S(dt), S(square / 2)}, {0, 1, S(dt)}, {0, 0, 1}}};
    Matrix<S, 3, 3> velocity{{{S(cube / 3), S(square / 2), 0},
                             {S(square / 2), S(dt), 0}, {0, 0, 0}}};
    Matrix<S, 3, 3> acceleration{{{S(fifth / 20), S(fourth / 8), S(cube / 6)},
                                 {S(fourth / 8), S(cube / 3), S(square / 2)},
                                 {S(cube / 6), S(square / 2), S(dt)}}};
    Matrix<S, 3, 3> noise_covariance;
    accumulate(noise_covariance, velocity, qv);
    accumulate(noise_covariance, acceleration, qa);
    frame.predicted = frame.transition * previous.state;
    frame.prior = symmetric(frame.transition * previous.covariance * transpose(frame.transition) +
                            noise_covariance);
    frame.state = frame.predicted;
    frame.covariance = frame.prior;
    if (measurement) {
        Matrix<S, 3> gain;
        Matrix<S, 3> residual;
        auto innovation = frame.prior[0][0] + noise;
        auto factor = identity<S, 3>();
        for (int axis = 0; axis < 3; ++axis) {
            gain[axis][0] = frame.prior[axis][0] / innovation;
            factor[axis][0] -= gain[axis][0];
            residual[axis][0] = measurement[axis] - frame.predicted[0][axis];
        }
        accumulate_outer(frame.state, gain, residual, S(1));
        frame.covariance = factor * frame.prior * transpose(factor);
        accumulate_outer(frame.covariance, gain, gain, noise);
        frame.covariance = symmetric(frame.covariance);
    }
}

// RTS step for the position model. `smoothed` holds the future smoothed state on
// entry and the current smoothed state on return.
template <typename S>
FILTER_MATH bool position_smooth(const PositionFrame<S>& frame, const PositionFrame<S>& next,
                                 PositionFrame<S>& smoothed) {
    Matrix<S, 3, 3> gain;
    if (!solve_gain(next.prior, frame.covariance * transpose(next.transition), gain)) {
        return false;
    }
    smoothed.state = frame.state + gain * (smoothed.state - next.predicted);
    smoothed.covariance = symmetric(frame.covariance +
        gain * (smoothed.covariance - next.prior) * transpose(gain));
    return true;
}

// Raw buffers for one trajectory batch. All arrays are row-major with `tracks`
// as the inner dimension; velocity and acceleration are indexed by the previous
// row, so they have `frames - 1` rows.
template <typename S>
struct Trajectory {
    const S* measurements;
    const double* seconds;
    const int64_t* steps;
    const S* noise;
    const S* velocity;
    const S* acceleration;
    S* output;
    S* variance;
    int64_t frames;
    int64_t tracks;
    S initial_velocity;
    S initial_acceleration;
};

// Position output: (frames, tracks, 3) values and one variance per track row.
template <typename S>
FILTER_MATH void publish(const PositionFrame<S>& frame, const Trajectory<S>& input, int64_t index) {
    for (int axis = 0; axis < 3; ++axis) {
        input.output[3 * index + axis] = frame.state[0][axis];
    }
    input.variance[index] = frame.covariance[0][0];
}

// Rotation output: (frames, tracks, 4) quaternions and a 3x3 covariance per row.
template <typename S>
FILTER_MATH void publish(const RotationFrame<S>& frame, const Trajectory<S>& input, int64_t index) {
    write(input.output + 4 * index, frame.state.quaternion);
    for (int axis = 0; axis < 3; ++axis) {
        for (int other = 0; other < 3; ++other) {
            input.variance[9 * index + 3 * axis + other] = frame.covariance[axis][other];
        }
    }
}

// Run the position model for one track. `history` is optional; when present it
// stores every forward frame and receives the smoothed states in place.
template <typename S>
FILTER_MATH Status position_track(const Trajectory<S>& input, int64_t track, PositionFrame<S>* history) {
    PositionFrame<S> state;
    for (int64_t row = 0; row < input.frames; ++row) {
        auto step = static_cast<Step>(input.steps[row]);
        if (step == Step::Unavailable) {
            continue;
        }
        auto index = row * input.tracks + track;
        const auto* measurement = input.measurements + 3 * index;
        PositionFrame<S> frame;
        if (step == Step::FirstObservation) {
            for (int axis = 0; axis < 3; ++axis) {
                frame.state[0][axis] = measurement[axis];
            }
            frame.covariance[0][0] = input.noise[index];
            frame.covariance[1][1] = input.initial_velocity;
            frame.covariance[2][2] = input.initial_acceleration;
        } else {
            position_step(frame, state, step == Step::Predicted ? nullptr : measurement, input.noise[index],
                          input.seconds[row] - input.seconds[row - 1],
                          input.velocity[index - input.tracks], input.acceleration[index - input.tracks]);
        }
        state = frame;
        if (history) {
            history[row] = frame;
        }
        publish(frame, input, index);
    }
    if (history) {
        for (auto row = input.frames - 1; row >= 0; --row) {
            if (static_cast<Step>(input.steps[row]) == Step::Unavailable) {
                continue;
            }
            if (row + 1 == input.frames) {
                state = history[row];
            } else {
                auto next = static_cast<Step>(input.steps[row + 1]);
                if (next == Step::Unavailable || next == Step::FirstObservation) {
                    state = history[row];
                } else if (!position_smooth(history[row], history[row + 1], state)) {
                    return Status::FactorizationFailed;
                }
            }
            publish(state, input, row * input.tracks + track);
        }
    }
    return Status::Ok;
}

// Run the SO(3) UKF for one track. A predicted row reuses the prior without a
// measurement update; smoothing runs only when `history` is present.
template <typename S>
FILTER_MATH Status rotation_track(const Trajectory<S>& input, int64_t track, RotationFrame<S>* history) {
    RotationFrame<S> state;
    for (int64_t row = 0; row < input.frames; ++row) {
        auto step = static_cast<Step>(input.steps[row]);
        if (step == Step::Unavailable) {
            continue;
        }
        auto index = row * input.tracks + track;
        RotationFrame<S> frame;
        if (step == Step::FirstObservation) {
            frame.state.quaternion = normalize(read<4, 1>(input.measurements + 4 * index));
            for (int axis = 0; axis < 3; ++axis) {
                frame.covariance[axis][axis] = input.noise[index];
                frame.covariance[axis + 3][axis + 3] = input.initial_velocity;
                frame.covariance[axis + 6][axis + 6] = input.initial_acceleration;
            }
        } else {
            auto previous = index - input.tracks;
            auto result = predict(state.state, state.covariance, S(input.seconds[row] - input.seconds[row - 1]),
                                  input.velocity[previous], input.acceleration[previous], frame);
            if (result != Status::Ok) {
                return result;
            }
            if (step == Step::Predicted) {
                frame.state = frame.predicted;
                frame.covariance = frame.prior;
            } else {
                result = update(normalize(read<4, 1>(input.measurements + 4 * index)), input.noise[index], frame);
                if (result != Status::Ok) {
                    return result;
                }
            }
        }
        state = frame;
        if (history) {
            history[row] = frame;
        }
        publish(frame, input, index);
    }
    if (history) {
        for (auto row = input.frames - 1; row >= 0; --row) {
            if (static_cast<Step>(input.steps[row]) == Step::Unavailable) {
                continue;
            }
            if (row + 1 == input.frames) {
                state = history[row];
            } else {
                auto next = static_cast<Step>(input.steps[row + 1]);
                if (next == Step::Unavailable || next == Step::FirstObservation) {
                    state = history[row];
                } else if (!smooth(history[row], history[row + 1], state.state, state.covariance)) {
                    return Status::FactorizationFailed;
                }
            }
            publish(state, input, row * input.tracks + track);
        }
    }
    return Status::Ok;
}

}  // namespace filtering::fixed
