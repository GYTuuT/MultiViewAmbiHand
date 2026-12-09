#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include "decode.h"

namespace mano_lbs {
static Tensor blend_product(const Tensor& features, const Tensor& basis) {
    return at::mm(features, basis);
}

// One block per hand. Thread 0 builds the root transform, five threads build one
// finger chain each (a chain depends only on the root), then all threads skin
// vertices. The skeleton copy broadcasts the shared FK positions.
template <typename T>
__global__ void skin_hand(const T* rotations, const T* rest_joints,
                          const T* parent_rest_joints,
                          const T* pose_blended_vertices, const T* weights,
                          int64_t vertex_count, T* vertices, T* skeleton) {
    __shared__ JointTransform<T> transforms[kJointCount];
    __shared__ T skeleton_positions[kJointCount * kPositionWidth];
    const int64_t b = blockIdx.x;
    const auto* rotation = rotations + b * kJointCount * kRotationWidth;
    const auto* rest_joint = rest_joints + b * kJointCount * kPositionWidth;
    const auto* parent_rest_joint =
        parent_rest_joints + b * (kJointCount - 1) * kPositionWidth;
    if (threadIdx.x == 0) {
        transform_joint(kRootJoint, kRootJoint, rotation, rest_joint,
                        parent_rest_joint, transforms, skeleton_positions);
    }
    __syncthreads();
    if (threadIdx.x < kFingerCount) {
        transform_finger(threadIdx.x, rotation, rest_joint, parent_rest_joint,
                         transforms, skeleton_positions);
    }
    __syncthreads();
    for (int k = threadIdx.x; k < kJointCount * kPositionWidth;
         k += blockDim.x) {
        skeleton[b * kJointCount * kPositionWidth + k] = skeleton_positions[k];
    }
    for (int64_t v = threadIdx.x; v < vertex_count; v += blockDim.x) {
        const auto offset = (b * vertex_count + v) * kPositionWidth;
        skin_vertex(pose_blended_vertices + offset, weights + v * kJointCount,
                    transforms, vertices + offset);
    }
}

// The full mesh needs the wider block; the fingertip path has at most a few
// dozen vertices, so 64 threads already cover it.
constexpr int kMeshSkinThreads = 256;
constexpr int kFingertipSkinThreads = 64;

static void skin(const Tensor& pose, const Tensor& rest_joints,
                 const Tensor& parent_rest_joints,
                 const Tensor& pose_blended_vertices, const Tensor& weights,
                 Tensor& vertices, Tensor& skeleton) {
    const c10::cuda::CUDAGuard guard(pose.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(pose.get_device());
    const auto vertex_count = pose_blended_vertices.size(1);
    const int threads = vertex_count >= kFullMeshVertexCount
                            ? kMeshSkinThreads
                            : kFingertipSkinThreads;
    AT_DISPATCH_FLOATING_TYPES(pose.scalar_type(), "mano_skin_cuda", [&] {
        skin_hand<<<pose.size(0), threads, 0, stream>>>(
            pose.const_data_ptr<scalar_t>(),
            rest_joints.const_data_ptr<scalar_t>(),
            parent_rest_joints.const_data_ptr<scalar_t>(),
            pose_blended_vertices.const_data_ptr<scalar_t>(),
            weights.const_data_ptr<scalar_t>(), vertex_count,
            vertices.mutable_data_ptr<scalar_t>(),
            skeleton.mutable_data_ptr<scalar_t>());
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace mano_lbs

TORCH_LIBRARY_IMPL(mano_lbs, CUDA, m) {
    m.impl("full", mano_lbs::full);
    m.impl("joints", mano_lbs::joints);
}
