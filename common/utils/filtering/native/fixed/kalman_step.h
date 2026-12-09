#pragma once

#include <cstdint>

#include "fixed/rotation.h"
#include "fixed/trajectory.h"

namespace filtering::fixed {

// Single-step kernel arguments for one track batch. State is (tracks, 9) for the
// position model and (tracks, 10) for rotation; covariance is (tracks, 3, 3) or
// (tracks, 9, 9). `link` is the position transition (3, 3) or the rotation
// cross-covariance (tracks, 9, 9). `status` is only allocated for rotation.
template <typename S>
struct KalmanStepPointers {
    const S* state;
    const S* covariance;
    const S* observed;
    const S* noise;
    const S* velocity;
    const S* acceleration;
    S* next;
    S* posterior;
    S* predicted;
    S* prior;
    S* link;
    int* status;
    double dt;

    FILTER_MATH void run_position(int64_t track) const {
        PositionFrame<S> previous, frame;
        auto offset = track * 9;
        previous.state = read<3, 3>(state + offset);
        previous.covariance = read<3, 3>(covariance + offset);
        position_step(frame, previous, observed ? observed + 3 * track : nullptr,
                      observed ? noise[track] : S(0), dt, velocity[track], acceleration[track]);
        write(next + offset, frame.state);
        write(posterior + offset, frame.covariance);
        write(predicted + offset, frame.predicted);
        write(prior + offset, frame.prior);
        if (!track) {
            write(link, frame.transition);
        }
    }

    FILTER_MATH void run_rotation(int64_t track) const {
        auto offset = track * 10;
        auto matrix_offset = track * 81;
        RotationState<S> previous{
            read<4, 1>(state + offset), read<3, 1>(state + offset + 4),
            read<3, 1>(state + offset + 7)
        };
        RotationFrame<S> frame;
        auto result = predict(previous, read<9, 9>(covariance + matrix_offset),
                              S(dt), velocity[track], acceleration[track], frame);
        if (result == Status::Ok) {
            if (observed) {
                result = update(normalize(read<4, 1>(observed + 4 * track)), noise[track], frame);
            } else {
                frame.state = frame.predicted;
                frame.covariance = frame.prior;
            }
        }
        status[track] = static_cast<int>(result);
        if (result != Status::Ok) {
            return;
        }
        write(next + offset, frame.state.quaternion);
        write(next + offset + 4, frame.state.velocity);
        write(next + offset + 7, frame.state.acceleration);
        write(predicted + offset, frame.predicted.quaternion);
        write(predicted + offset + 4, frame.predicted.velocity);
        write(predicted + offset + 7, frame.predicted.acceleration);
        write(posterior + matrix_offset, frame.covariance);
        write(prior + matrix_offset, frame.prior);
        write(link + matrix_offset, frame.cross);
    }
};

}  // namespace filtering::fixed
