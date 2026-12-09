#pragma once

#ifdef __CUDACC__
#define MANO_INLINE __host__ __device__ inline
#else
#define MANO_INLINE inline
#endif

namespace mano_lbs {

// The MANO asset stores the root, then three joints per finger in index,
// middle, pinky, ring, thumb order. ManoBasic appends fingertips and reorders
// the result into its natural 21-joint output.
constexpr int kJointCount = 16;
constexpr int kFingerCount = 5;
constexpr int kJointsPerFinger = 3;
constexpr int kRootJoint = 0;
constexpr int kFirstFingerJoint = 1;

constexpr int kPositionWidth = 3;
constexpr int kRotationColumns = 3;
constexpr int kRotationWidth = kRotationColumns * kRotationColumns;

// Vertex count of the full MANO template. Only the CPU single-hand fast path
// and the backend launch tuning branch on it; the joints-only path passes the
// fingertip vertices, so its vertex count is smaller.
constexpr int kFullMeshVertexCount = 778;

static_assert(
    kJointCount == kFirstFingerJoint + kFingerCount * kJointsPerFinger,
    "the MANO asset skeleton has one root and three joints per finger");

// One joint's accumulated pose transform. rotation is the global rotation in
// row-major order. translation is the FK position re-anchored at the joint's
// rest position, matching model.py::_apply_lbs_weights, so skinning maps a rest
// vertex as v' = R * v + translation.
template <typename T>
struct JointTransform {
    T rotation[kRotationWidth];
    T translation[kPositionWidth];
};

// Accumulates joint j in its finger chain: G_j = G_parent * [R_j, J_j - J_parent].
// The stored translation is t_j - R_j * J_j, where t_j is the FK position and
// R_j the accumulated rotation, so skin_vertex can apply it to rest vertices.
template <typename T>
MANO_INLINE void transform_joint(int joint, int parent, const T* pose,
                                 const T* rest_joints,
                                 const T* parent_rest_joints,
                                 JointTransform<T>* transforms, T* skeleton) {
    const T* local_rotation = pose + kRotationWidth * joint;
    const T* joint_rest = rest_joints + kPositionWidth * joint;
    JointTransform<T>& transform = transforms[joint];
    for (int row = 0; row < kRotationColumns; ++row) {
        T position;
        if (joint == kRootJoint) {
            // The root has no parent: its local rotation is the global rotation
            // and its rest position seeds the FK origin.
            const T* local_row = local_rotation + kRotationColumns * row;
            for (int col = 0; col < kRotationColumns; ++col) {
                transform.rotation[kRotationColumns * row + col] = local_row[col];
            }
            position = joint_rest[row];
        } else {
            const T* parent_row =
                transforms[parent].rotation + kRotationColumns * row;
            for (int col = 0; col < kRotationColumns; ++col) {
                transform.rotation[kRotationColumns * row + col] =
                    parent_row[0] * local_rotation[col] +
                    parent_row[1] * local_rotation[kRotationColumns + col] +
                    parent_row[2] * local_rotation[2 * kRotationColumns + col];
            }
            // Row j - 1 holds the rest position of kintree_table[j] because
            // parent_rest_joints has one row per child, starting at joint 1.
            const T* parent_rest =
                parent_rest_joints + kPositionWidth * (joint - 1);
            position = parent_row[0] * (joint_rest[0] - parent_rest[0]) +
                       parent_row[1] * (joint_rest[1] - parent_rest[1]) +
                       parent_row[2] * (joint_rest[2] - parent_rest[2]) +
                       skeleton[kPositionWidth * parent + row];
        }
        skeleton[kPositionWidth * joint + row] = position;
        const T* rotation_row = transform.rotation + kRotationColumns * row;
        transform.translation[row] =
            position - (rotation_row[0] * joint_rest[0] +
                        rotation_row[1] * joint_rest[1] +
                        rotation_row[2] * joint_rest[2]);
    }
}

// Walks one finger's chain from its first joint to its tip joint.
template <typename T>
MANO_INLINE void transform_finger(int finger, const T* pose,
                                  const T* rest_joints,
                                  const T* parent_rest_joints,
                                  JointTransform<T>* transforms, T* skeleton) {
    int parent = kRootJoint;
    const int first_joint = kFirstFingerJoint + kJointsPerFinger * finger;
    for (int joint = first_joint; joint < first_joint + kJointsPerFinger;
         ++joint) {
        transform_joint(joint, parent, pose, rest_joints, parent_rest_joints,
                        transforms, skeleton);
        parent = joint;
    }
}

// Blends the 16 joint transforms by the vertex's LBS weights, then applies the
// result to a rest vertex: v' = (sum_j w_j R_j) * v + sum_j w_j t_j.
template <typename T>
MANO_INLINE void skin_vertex(const T* vertex, const T* weights,
                             const JointTransform<T>* transforms, T* out) {
    T blended_rotation[kRotationWidth] = {};
    T blended_translation[kPositionWidth] = {};
    for (int joint = 0; joint < kJointCount; ++joint) {
        const T weight = weights[joint];
        for (int k = 0; k < kRotationWidth; ++k) {
            blended_rotation[k] += weight * transforms[joint].rotation[k];
        }
        for (int k = 0; k < kPositionWidth; ++k) {
            blended_translation[k] +=
                weight * transforms[joint].translation[k];
        }
    }
    for (int row = 0; row < kRotationColumns; ++row) {
        const T* rotation_row = blended_rotation + kRotationColumns * row;
        out[row] = rotation_row[0] * vertex[0] + rotation_row[1] * vertex[1] +
                   rotation_row[2] * vertex[2] + blended_translation[row];
    }
}

}  // namespace mano_lbs
