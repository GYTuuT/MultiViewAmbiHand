#pragma once

#include <ATen/ATen.h>
#include <ATen/TensorIndexing.h>
#include <torch/library.h>

#include "geometry.h"

namespace mano_lbs {
using at::Tensor;
using Result = std::tuple<Tensor, Tensor>;

// MANO linear blend skinning operators shared by the CPU and CUDA backends.
//
// Inputs follow ManoBasic's registered buffers:
//   pose      (B, 16, 3, 3) row-major joint rotations; joint 0 is the root.
//   beta      (B, 10) shape coefficients.
//   templates (N, 3), shape bases (N, 3, 10), regressor (16, N) for the full
//   path, posedirs (135, N * 3), weights (N, 16), and parents (16,), where
//   parents[j] is the parent of joint j.
//   centered  equals set_root_as_origin: subtract rest joint 0 from both the
//   shape-blended vertices and the rest joints before posing.
//
// Outputs are vertices (B, N, 3) and skeleton (B, 16, 3) on pose's device.
//
// Stage order follows common/kinematics/mano/model.py::_linear_blend_skinning.
// full and joints perform shape blend and joint regression (steps 1-2), then
// pose_and_skin performs root centring (3), pose-dependent deformation (4),
// forward kinematics (5) and skinning (6). transform_joint fuses the FK chain
// with the re-anchoring in model.py::_apply_lbs_weights. Keep these stages
// aligned with the Python reference; the parity test is the check.
//
// Each backend implements skin (FK and LBS). ATen sends dense shape and pose
// products to the BLAS implementation for the input device and precision.
static void skin(const Tensor& pose, const Tensor& rest_joints,
                 const Tensor& parent_rest_joints,
                 const Tensor& pose_blended_vertices, const Tensor& weights,
                 Tensor& vertices, Tensor& skeleton);
static Tensor blend_product(const Tensor& features, const Tensor& basis);

// Flatten the point and coordinate axes of the (N, 3, 10) shape basis.
// beta multiplies the resulting (10, N * 3) transposed view.
static Tensor shape_blend(const Tensor& beta, const Tensor& base,
                          const Tensor& basis) {
    return base + blend_product(beta, basis.flatten(0, 1).t())
                      .reshape({beta.size(0), -1, 3});
}

// Steps 3-6: apply pose-dependent deformation, forward kinematics and LBS to
// shape-blended vertices and their regressed rest joints.
static Result pose_and_skin(const Tensor& pose, Tensor rest_joints,
                            Tensor shaped_vertices, const Tensor& posedirs,
                            const Tensor& weights, const Tensor& parents,
                            bool centered) {
    const auto batch = pose.size(0);
    if (centered) {
        // Both the mesh and the skeleton must share the root origin, or the FK
        // translations and the vertices end up in different frames.
        const auto root = rest_joints.slice(1, 0, 1);
        shaped_vertices = shaped_vertices - root;
        rest_joints = rest_joints - root;
    }
    // MANO pose offsets use R - I for the 15 local finger rotations (135
    // coefficients). FK applies the root rotation to the whole hand.
    const auto pose_feature =
        (pose.slice(1, 1) - at::eye(kRotationColumns, pose.options()))
            .reshape({batch, (kJointCount - 1) * kRotationWidth});
    const auto pose_offsets =
        blend_product(pose_feature, posedirs).reshape({batch, -1, 3});
    const auto pose_blended_vertices =
        (shaped_vertices + pose_offsets).reshape({batch, -1, 3}).contiguous();
    const auto vertex_count = pose_blended_vertices.size(1);
    const auto parent_rest_joints =
        rest_joints.index({at::indexing::Slice(), parents.slice(0, 1)});

    // The reshapes and contiguous copies provide fixed-width rows for the
    // kernels. Callers supply the axis order, including weights indexed by
    // vertex first and joint second.
    TORCH_CHECK(rest_joints.device() == pose.device() &&
                    pose_blended_vertices.device() == pose.device() &&
                    weights.device() == pose.device(),
                "MANO skinning buffers must share a device");
    auto vertices = at::empty_like(pose_blended_vertices);
    auto skeleton = at::empty({batch, kJointCount, kPositionWidth},
                              rest_joints.options());
    skin(pose.reshape({batch, kJointCount, kRotationColumns, kRotationColumns})
             .contiguous(),
         rest_joints.reshape({batch, kJointCount, kPositionWidth}).contiguous(),
         parent_rest_joints
             .reshape({batch, kJointCount - 1, kPositionWidth})
             .contiguous(),
         pose_blended_vertices,
         weights.reshape({vertex_count, kJointCount}).contiguous(), vertices,
         skeleton);
    return {vertices, skeleton};
}

// Steps 1-2: shape-blend the template, then regress the 16 rest joints from the
// shape-blended vertices, as the reference does.
static Result full(const Tensor& pose, const Tensor& beta, const Tensor& base,
                   const Tensor& basis, const Tensor& regressor,
                   const Tensor& posedirs, const Tensor& weights,
                   const Tensor& parents, bool centered) {
    const auto shaped_vertices = shape_blend(beta, base, basis);
    const auto rest_joints =
        at::einsum("bvk,jv->bjk", {shaped_vertices, regressor});
    return pose_and_skin(pose, rest_joints, shaped_vertices, posedirs, weights,
                         parents, centered);
}

// Steps 1-2 on pre-regressed bases: joint_template and joint_basis already fold
// the J_regressor into the shape blend, so only the fingertip vertices take the
// vertex path.
static Result joints(const Tensor& pose, const Tensor& beta,
                     const Tensor& joint_template, const Tensor& joint_basis,
                     const Tensor& tip_template, const Tensor& tip_basis,
                     const Tensor& posedirs, const Tensor& weights,
                     const Tensor& parents, bool centered) {
    return pose_and_skin(pose, shape_blend(beta, joint_template, joint_basis),
                         shape_blend(beta, tip_template, tip_basis), posedirs,
                         weights, parents, centered);
}
}  // namespace mano_lbs
