#include <ATen/Parallel.h>
#include "decode.h"

namespace mano_lbs {
// A single full-mesh hand produces 2334 dot products. With multiple BLAS
// threads, scheduling them costs more than the work itself, so multiply on the
// calling thread. Batches, fingertip meshes and single-threaded runs keep
// at::mm.
static Tensor single_hand_mesh_product(const Tensor& features,
                                       const Tensor& basis) {
    const auto terms = basis.size(0);
    const auto coefficients = features.reshape({terms}).contiguous();
    auto output = at::zeros({1, basis.size(1)}, features.options());
    AT_DISPATCH_FLOATING_TYPES(features.scalar_type(), "mano_blend_single", [&] {
        const auto* input = coefficients.const_data_ptr<scalar_t>();
        const auto* directions = basis.const_data_ptr<scalar_t>();
        auto* result = output.mutable_data_ptr<scalar_t>();
        const auto width = basis.size(1);
        if (basis.stride(1) == 1) {
            // Row-major basis: walk rows so each direction row is contiguous.
            for (int64_t k = 0; k < terms; ++k) {
                const auto* row = directions + k * basis.stride(0);
                for (int64_t col = 0; col < width; ++col) {
                    result[col] += input[k] * row[col];
                }
            }
        } else {
            // Column-major basis: walk columns so each sum stays in one column.
            for (int64_t col = 0; col < width; ++col) {
                const auto* column = directions + col * basis.stride(1);
                scalar_t sum = 0;
                for (int64_t k = 0; k < terms; ++k) {
                    sum += input[k] * column[k * basis.stride(0)];
                }
                result[col] = sum;
            }
        }
    });
    return output;
}

static Tensor blend_product(const Tensor& features, const Tensor& basis) {
    const bool single_full_mesh =
        features.size(0) == 1 &&
        basis.size(1) == kFullMeshVertexCount * kPositionWidth;
    if (!single_full_mesh || at::get_num_threads() == 1) {
        return at::mm(features, basis);
    }
    return single_hand_mesh_product(features, basis);
}

// Fingertip skinning costs less per hand, so a coarser grain limits scheduling
// overhead. ATen partitions the batch according to the available threads.
constexpr int kMeshGrainSize = 1;
constexpr int kFingertipGrainSize = 16;

static void skin(const Tensor& pose, const Tensor& rest_joints,
                 const Tensor& parent_rest_joints,
                 const Tensor& pose_blended_vertices, const Tensor& weights,
                 Tensor& vertices, Tensor& skeleton) {
    const auto vertex_count = pose_blended_vertices.size(1);
    AT_DISPATCH_FLOATING_TYPES(pose.scalar_type(), "mano_skin_cpu", [&] {
        const auto* rotations = pose.const_data_ptr<scalar_t>();
        const auto* rest = rest_joints.const_data_ptr<scalar_t>();
        const auto* parent_rest = parent_rest_joints.const_data_ptr<scalar_t>();
        const auto* positions =
            pose_blended_vertices.const_data_ptr<scalar_t>();
        const auto* influences = weights.const_data_ptr<scalar_t>();
        auto* vertex_data = vertices.mutable_data_ptr<scalar_t>();
        auto* skeleton_data = skeleton.mutable_data_ptr<scalar_t>();
        // Keep FK transforms in MANO asset order to match the weight columns.
        at::parallel_for(
            0, pose.size(0),
            vertex_count >= kFullMeshVertexCount ? kMeshGrainSize
                                                 : kFingertipGrainSize,
            [&](int64_t begin, int64_t end) {
                for (auto b = begin; b < end; ++b) {
                    JointTransform<scalar_t> transforms[kJointCount];
                    const auto* rotation =
                        rotations + b * kJointCount * kRotationWidth;
                    const auto* rest_joint =
                        rest + b * kJointCount * kPositionWidth;
                    const auto* parent_rest_joint =
                        parent_rest + b * (kJointCount - 1) * kPositionWidth;
                    auto* skeleton_hand =
                        skeleton_data + b * kJointCount * kPositionWidth;
                    transform_joint(kRootJoint, kRootJoint, rotation,
                                    rest_joint, parent_rest_joint, transforms,
                                    skeleton_hand);
                    for (int finger = 0; finger < kFingerCount; ++finger) {
                        transform_finger(finger, rotation, rest_joint,
                                         parent_rest_joint, transforms,
                                         skeleton_hand);
                    }
                    for (int64_t v = 0; v < vertex_count; ++v) {
                        const auto offset =
                            (b * vertex_count + v) * kPositionWidth;
                        skin_vertex(positions + offset,
                                    influences + v * kJointCount, transforms,
                                    vertex_data + offset);
                    }
                }
            });
    });
}
}  // namespace mano_lbs

TORCH_LIBRARY(mano_lbs, m) {
    // The schemas live only here; cuda.cu registers CUDA implementations, so
    // the loader must load this library first.
    m.def("full(Tensor pose, Tensor beta, Tensor base, Tensor basis, Tensor regressor, "
          "Tensor posedirs, Tensor weights, Tensor parents, bool centered) -> (Tensor, Tensor)");
    m.def("joints(Tensor pose, Tensor beta, Tensor joint_template, Tensor joint_basis, "
          "Tensor tip_template, Tensor tip_basis, Tensor posedirs, Tensor weights, "
          "Tensor parents, bool centered) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(mano_lbs, CPU, m) {
    m.impl("full", mano_lbs::full);
    m.impl("joints", mano_lbs::joints);
}
