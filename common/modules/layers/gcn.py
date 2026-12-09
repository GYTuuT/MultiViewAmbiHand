"""
Semantic Graph Convolutional Networks for 3D Human Pose Regression.

Reference: https://github.com/garyzhao/SemGCN (CVPR 2019)

This module implements semantic graph convolution with learnable edge weights
and separate transformations for self-connections and neighbor connections.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def get_hand_skeleton_connections(include_palm_connections: bool = True) -> Tensor:
    """Define anatomical skeleton structure for a 21-joint hand model.

    Joint indices:
        - 0: Wrist
        - 1-4: Thumb (MCP, PIP, DIP, Tip)
        - 5-8: Index finger (MCP, PIP, DIP, Tip)
        - 9-12: Middle finger (MCP, PIP, DIP, Tip)
        - 13-16: Ring finger (MCP, PIP, DIP, Tip)
        - 17-20: Pinky finger (MCP, PIP, DIP, Tip)

    Parameters
    ----------
    include_palm_connections : bool, optional
        If True, includes connections from wrist to finger bases.
        If False, only includes intra-finger connections. Default: True.

    Returns
    -------
    torch.Tensor
        Undirected edge connections. Shape: (num_edges, 2).
        Each row contains indices of two connected joints.
        Dtype: torch.long.

    Raises
    ------
    None
        This function does not raise any exceptions.
    """
    # Define finger bone connections (within each finger)
    intra_finger_edges = [
        # Thumb chain: MCP -> PIP -> DIP -> Tip
        [1, 2],
        [2, 3],
        [3, 4],
        # Index finger chain: MCP -> PIP -> DIP -> Tip
        [5, 6],
        [6, 7],
        [7, 8],
        # Middle finger chain: MCP -> PIP -> DIP -> Tip
        [9, 10],
        [10, 11],
        [11, 12],
        # Ring finger chain: MCP -> PIP -> DIP -> Tip
        [13, 14],
        [14, 15],
        [15, 16],
        # Pinky finger chain: MCP -> PIP -> DIP -> Tip
        [17, 18],
        [18, 19],
        [19, 20],
    ]

    # Define palm connections (wrist to finger bases)
    palm_to_finger_edges = [
        [0, 1],  # Wrist to Thumb MCP
        [0, 5],  # Wrist to Index MCP
        [0, 9],  # Wrist to Middle MCP
        [0, 13],  # Wrist to Ring MCP
        [0, 17],  # Wrist to Pinky MCP
    ]

    # Combine edges based on configuration
    if include_palm_connections:
        all_edges = intra_finger_edges + palm_to_finger_edges
    else:
        all_edges = intra_finger_edges

    return torch.tensor(all_edges, dtype=torch.long)


def get_body_skeleton_connections(skeleton_type: str = "smpl") -> Tensor:
    """Define anatomical skeleton structure for human body models.

    Parameters
    ----------
    skeleton_type : str, optional
        Type of body skeleton. Supported values:
        - "smpl": SMPL model with 24 joints
        - "coco": COCO pose format with 17 joints (not yet implemented).
        Default: "smpl".

    Returns
    -------
    torch.Tensor
        Undirected edge connections. Shape: (num_edges, 2).
        Each row contains indices of two connected joints.
        Dtype: torch.long.

    Raises
    ------
    NotImplementedError
        If `skeleton_type` is "coco" (not yet implemented).
    ValueError
        If `skeleton_type` is not in the supported list.
    """
    if skeleton_type.lower() == "smpl":
        return _get_smpl_skeleton_connections()
    elif skeleton_type.lower() == "coco":
        raise NotImplementedError("COCO skeleton format not yet implemented")
    else:
        raise ValueError(
            f"Unsupported skeleton type: {skeleton_type}. "
            f"Supported types: ['smpl', 'coco']"
        )


def _get_smpl_skeleton_connections() -> Tensor:
    """Define SMPL body skeleton edges following the kinematic chain."""
    # SMPL standard joint connections
    smpl_edges = [
        # Left leg chain: Pelvis -> Left Hip -> Left Knee -> Left Ankle -> Left Foot
        [0, 1],
        [1, 4],
        [4, 7],
        [7, 10],
        # Right leg chain: Pelvis -> Right Hip -> Right Knee -> Right Ankle -> Right Foot
        [0, 2],
        [2, 5],
        [5, 8],
        [8, 11],
        # Spine chain: Pelvis -> Spine1 -> Spine2 -> Spine3 -> Neck -> Head
        [0, 3],
        [3, 6],
        [6, 9],
        [9, 12],
        [12, 15],
        # Left arm chain: Spine3 -> Left Collar -> Left Shoulder -> Left Elbow -> Left Wrist -> Left Hand
        [9, 13],
        [13, 16],
        [16, 18],
        [18, 20],
        [20, 22],
        # Right arm chain: Spine3 -> Right Collar -> Right Shoulder -> Right Elbow -> Right Wrist -> Right Hand
        [9, 14],
        [14, 17],
        [17, 19],
        [19, 21],
        [21, 23],
    ]

    return torch.tensor(smpl_edges, dtype=torch.long)


def compute_adjacency_matrix_from_skeleton(
    num_joints: int,
    skeleton_edges: Tensor,
    normalization_type: str = "symmetric",
    add_self_loops: bool = True,
    device: torch.device | None = None,
) -> Tensor:
    """Construct adjacency matrix from skeleton edge connections for GCN operations.

    This function creates an adjacency matrix suitable for graph convolutional
    networks with optional normalization schemes commonly used in graph learning.

    Parameters
    ----------
    num_joints : int
        Total number of joints/nodes in the skeleton graph. Must be positive.
    skeleton_edges : torch.Tensor
        Skeleton connections. Shape: (num_edges, 2).
        Each row contains indices of two connected joints. Dtype: torch.long.
    normalization_type : str, optional
        Matrix normalization type. Supported values:
        - "none": No normalization (returns binary adjacency)
        - "symmetric": D^(-1/2) @ A @ D^(-1/2) normalization
        - "random_walk": D^(-1) @ A normalization.
        Default: "symmetric".
    add_self_loops : bool, optional
        Whether to add self-connections (diagonal entries). Default: True.
    device : torch.device, optional
        Device to place the resulting tensor. If None, uses skeleton_edges device
        or CPU if skeleton_edges is empty. Default: None.

    Returns
    -------
    torch.Tensor
        Adjacency matrix. Shape: (num_joints, num_joints). Dtype: torch.float32.

    Raises
    ------
    TypeError
        If `skeleton_edges` is not a torch.Tensor.
    ValueError
        If `num_joints` is not positive.
        If `skeleton_edges` does not have shape (num_edges, 2).
        If `skeleton_edges` contains negative indices.
        If `skeleton_edges` contains indices >= num_joints.
        If `normalization_type` is not one of ["none", "symmetric", "random_walk"].
    """
    # Input validation
    if not isinstance(skeleton_edges, Tensor):
        raise TypeError(
            f"Expected skeleton_edges to be torch.Tensor, got {type(skeleton_edges)}"
        )

    if num_joints <= 0:
        raise ValueError(f"num_joints must be positive, got {num_joints}")

    if skeleton_edges.numel() > 0:  # Check non-empty tensor
        if skeleton_edges.ndim != 2 or skeleton_edges.shape[1] != 2:
            raise ValueError(
                f"skeleton_edges must have shape [num_edges, 2], got {skeleton_edges.shape}"
            )

        if skeleton_edges.min() < 0:
            raise ValueError(
                f"skeleton_edges contains negative indices: {skeleton_edges.min()}"
            )

        if skeleton_edges.max() >= num_joints:
            raise ValueError(
                f"skeleton_edges contains indices >= num_joints ({num_joints}): {skeleton_edges.max()}"
            )

    valid_normalizations = ["none", "symmetric", "random_walk"]
    if normalization_type not in valid_normalizations:
        raise ValueError(
            f"normalization_type must be one of {valid_normalizations}, got '{normalization_type}'"
        )

    # Create adjacency matrix on specified device
    if device is None:
        device = (
            skeleton_edges.device
            if skeleton_edges.numel() > 0
            else torch.device("cpu")
        )

    adjacency_matrix = torch.zeros(
        num_joints, num_joints, dtype=torch.float32, device=device
    )

    # Add edges (create undirected graph)
    if skeleton_edges.numel() > 0:
        edges = skeleton_edges.to(device)
        adjacency_matrix[edges[:, 0], edges[:, 1]] = 1.0
        adjacency_matrix[edges[:, 1], edges[:, 0]] = 1.0  # Ensure symmetry

    # Add self-loops if requested
    if add_self_loops:
        adjacency_matrix.fill_diagonal_(1.0)

    # Apply normalization
    if normalization_type == "none":
        return adjacency_matrix

    elif normalization_type == "symmetric":
        # Symmetric normalization: D^(-1/2) @ A @ D^(-1/2)
        degree_vector = torch.sum(adjacency_matrix, dim=1)
        # Add small epsilon for numerical stability
        degree_inv_sqrt = torch.pow(degree_vector + 1e-12, -0.5)
        degree_matrix_inv_sqrt = torch.diag(degree_inv_sqrt)
        normalized_adj = (
            degree_matrix_inv_sqrt @ adjacency_matrix @ degree_matrix_inv_sqrt
        )
        return normalized_adj

    elif normalization_type == "random_walk":
        # Random walk normalization: D^(-1) @ A
        degree_vector = torch.sum(adjacency_matrix, dim=1)
        # Handle isolated nodes (degree = 0)
        degree_inv = torch.where(degree_vector > 0, 1.0 / degree_vector, 0.0)
        degree_matrix_inv = torch.diag(degree_inv)
        normalized_adj = degree_matrix_inv @ adjacency_matrix
        return normalized_adj

    else:
        # This should never be reached due to earlier validation
        raise RuntimeError(f"Unexpected normalization_type: {normalization_type}")


class SemanticGraphConvolution(nn.Module):
    """Semantic graph convolution layer with learnable edge weights.

    This layer performs graph convolution with two key features:
    1. Learnable edge weights that are normalized via softmax
    2. Separate weight matrices for self-connections and neighbor connections

    The computation follows: H' = A_self @ H @ W_self + A_neighbor @ H @ W_neighbor
    where A_self and A_neighbor are derived from the learnable adjacency matrix.

    Attributes
    ----------
    input_features : int
        Number of input features per node.
    output_features : int
        Number of output features per node.
    num_nodes : int
        Number of nodes in the graph.
    weight : nn.Parameter
        Weight matrices for self and neighbor transformations. Shape: (2, input_features, output_features).
    bias : nn.Parameter or None
        Optional bias term. Shape: (output_features,).
    edge_weights : nn.Parameter
        Learnable weights for each edge. Shape: (num_edges,).
    edge_dropout : nn.Dropout or None
        Dropout layer for edge regularization.

    Examples
    --------
    >>> adj = torch.eye(21)  # Identity adjacency for 21 nodes
    >>> gcn = SemanticGraphConvolution(128, 64, adj)
    >>> x = torch.randn(2, 21, 128)
    >>> out = gcn(x)
    >>> print(out.shape)
    torch.Size([2, 21, 64])
    """

    adjacency_structure: Tensor
    nonzero_indices: Tensor
    self_loop_mask: Tensor

    def __init__(
        self,
        input_features: int,
        output_features: int,
        adjacency_matrix: Tensor,
        use_bias: bool = True,
        dropout_rate: float = 0.0,
    ) -> None:
        """Initialize the SemanticGraphConvolution layer.

        Parameters
        ----------
        input_features : int
            Number of input features per node. Must be positive.
        output_features : int
            Number of output features per node. Must be positive.
        adjacency_matrix : torch.Tensor
            Initial adjacency matrix defining graph structure. Shape: (N, N).
            Must be 2D and square.
        use_bias : bool, optional
            Whether to use bias term. Default: True.
        dropout_rate : float, optional
            Dropout rate for edge weights to help with overfitting.
            Must be in [0, 1). Default: 0.0.

        Raises
        ------
        ValueError
            If `adjacency_matrix` is not 2D or not square.
        """
        super().__init__()

        # Validate adjacency matrix
        if not (
            adjacency_matrix.ndim == 2
            and adjacency_matrix.shape[0] == adjacency_matrix.shape[1]
        ):
            raise ValueError(
                f"Adjacency matrix must be 2D and square, got shape {adjacency_matrix.shape}"
            )

        self.input_features = input_features
        self.output_features = output_features
        self.num_nodes = adjacency_matrix.shape[0]

        # Learnable weight matrices: [0] for self-connections, [1] for neighbor connections
        self.weight = nn.Parameter(torch.empty(2, input_features, output_features))

        # Bias term
        if use_bias:
            self.bias = nn.Parameter(torch.empty(output_features))
        else:
            self.register_parameter("bias", None)

        # Learnable edge weights for non-zero entries in adjacency matrix
        nonzero_indices = adjacency_matrix.nonzero(as_tuple=False)
        num_edges = nonzero_indices.size(0)
        self.edge_weights = nn.Parameter(torch.empty(num_edges))

        # Edge dropout for regularization
        self.edge_dropout = nn.Dropout(dropout_rate) if dropout_rate > 0 else None

        # Register buffers (non-learnable but part of state)
        self.register_buffer("adjacency_structure", adjacency_matrix.bool())
        self.register_buffer("nonzero_indices", nonzero_indices)
        self.register_buffer(
            "self_loop_mask", torch.eye(self.num_nodes, dtype=torch.bool)
        )

        self._initialize_parameters()

    def _initialize_parameters(self) -> None:
        """Initialize learnable parameters with proper scaling."""
        # Xavier initialization for weight matrices
        nn.init.xavier_uniform_(self.weight, gain=math.sqrt(2.0))

        # Initialize bias
        if self.bias is not None:
            bound = 1 / math.sqrt(self.output_features)
            nn.init.uniform_(self.bias, -bound, bound)

        # Initialize edge weights to promote uniform attention initially
        nn.init.normal_(self.edge_weights, mean=0.0, std=0.1)

    def forward(self, node_features: Tensor) -> Tensor:
        """Forward pass of semantic graph convolution.

        Parameters
        ----------
        node_features : torch.Tensor
            Input node features. Shape: (batch, num_nodes, input_features).

        Returns
        -------
        torch.Tensor
            Output node features. Shape: (batch, num_nodes, output_features).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        batch_size = node_features.size(0)

        # Construct learnable adjacency matrix
        adjacency_matrix = self._build_adjacency_matrix()

        # Apply edge dropout during training
        if self.training and self.edge_dropout is not None:
            adjacency_matrix = self.edge_dropout(adjacency_matrix)

        # Split adjacency matrix into self-connections and neighbor connections
        self_adj = adjacency_matrix * self.self_loop_mask.float()
        neighbor_adj = adjacency_matrix * (~self.self_loop_mask).float()

        # Compute transformations
        # Self-connections: A_self @ X @ W_self
        self_features = node_features @ self.weight[0]  # (B, N, out_feat)
        self_output = self_adj @ self_features  # (B, N, out_feat)

        # Neighbor connections: A_neighbor @ X @ W_neighbor
        neighbor_features = node_features @ self.weight[1]  # (B, N, out_feat)
        neighbor_output = neighbor_adj @ neighbor_features  # (B, N, out_feat)

        # Combine outputs
        output = self_output + neighbor_output

        # Add bias
        if self.bias is not None:
            output = output + self.bias

        return output

    def _build_adjacency_matrix(self) -> Tensor:
        """Build learnable adjacency matrix from edge weights with softmax normalization."""
        # Create adjacency matrix filled with very negative values
        adjacency = torch.full(
            (self.num_nodes, self.num_nodes),
            fill_value=-1e9,
            device=self.edge_weights.device,
            dtype=self.edge_weights.dtype,
        )

        # Set learnable weights for valid edges
        row_indices = self.nonzero_indices[:, 0]
        col_indices = self.nonzero_indices[:, 1]
        adjacency[row_indices, col_indices] = self.edge_weights

        # Apply softmax normalization row-wise
        adjacency = F.softmax(adjacency, dim=1)

        return adjacency

    def extra_repr(self) -> str:
        """Return string representation for debugging."""
        return (
            f"input_features={self.input_features}, "
            f"output_features={self.output_features}, "
            f"num_edges={self.edge_weights.size(0)}"
        )


class ResidualSemanticGraphBlock(nn.Module):
    """Residual block with two semantic graph convolution layers.

    Architecture: GCN -> Norm -> Activation -> Dropout -> GCN -> Norm -> Add -> Activation

    Attributes
    ----------
    num_features : int
        Number of input/output features.
    gcn1 : SemanticGraphConvolution
        First graph convolution layer.
    gcn2 : SemanticGraphConvolution
        Second graph convolution layer.
    norm1 : nn.Module
        Normalization layer after first GCN.
    norm2 : nn.Module
        Normalization layer after second GCN.
    activation : nn.Module
        Activation function.
    dropout : nn.Dropout
        Dropout layer for regularization.

    Examples
    --------
    >>> adj = compute_adjacency_matrix_from_skeleton(21, get_hand_skeleton_connections())
    >>> block = ResidualSemanticGraphBlock(64, adj)
    >>> x = torch.randn(2, 21, 64)
    >>> out = block(x)
    >>> print(out.shape)
    torch.Size([2, 21, 64])
    """

    def __init__(
        self,
        num_features: int,
        adjacency_matrix: Tensor,
        activation: type[nn.Module] = nn.ReLU,
        normalization: type[nn.Module] = nn.LayerNorm,
        dropout_rate: float = 0.1,
        edge_dropout_rate: float = 0.0,
    ) -> None:
        """Initialize the ResidualSemanticGraphBlock.

        Parameters
        ----------
        num_features : int
            Number of input/output features per node. Must be positive.
        adjacency_matrix : torch.Tensor
            Graph adjacency matrix. Shape: (num_nodes, num_nodes).
        activation : Type[nn.Module], optional
            Activation function class. Default: nn.ReLU.
        normalization : Type[nn.Module], optional
            Normalization layer class. Default: nn.LayerNorm.
        dropout_rate : float, optional
            Dropout rate for features. Must be in [0, 1). Default: 0.1.
        edge_dropout_rate : float, optional
            Dropout rate for graph edges. Must be in [0, 1). Default: 0.0.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()

        self.num_features = num_features

        # First GCN layer
        self.gcn1 = SemanticGraphConvolution(
            num_features,
            num_features,
            adjacency_matrix,
            dropout_rate=edge_dropout_rate,
        )
        self.norm1 = normalization(num_features)
        self.activation = activation(inplace=False)
        self.dropout = nn.Dropout(dropout_rate)

        # Second GCN layer
        self.gcn2 = SemanticGraphConvolution(
            num_features,
            num_features,
            adjacency_matrix,
            dropout_rate=edge_dropout_rate,
        )
        self.norm2 = normalization(num_features)

    def forward(self, node_features: Tensor) -> Tensor:
        """Forward pass through residual block.

        Parameters
        ----------
        node_features : torch.Tensor
            Input node features. Shape: (batch, num_nodes, features).

        Returns
        -------
        torch.Tensor
            Output node features. Shape: (batch, num_nodes, features).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        identity = node_features

        # First GCN sequence
        out = self.gcn1(node_features)
        out = self.norm1(out)
        out = self.activation(out)
        out = self.dropout(out)

        # Second GCN sequence
        out = self.gcn2(out)
        out = self.norm2(out)

        # Residual connection + activation
        out = self.activation(out + identity)

        return out


class SemanticGraphNetwork(nn.Module):
    """Complete semantic graph convolutional network with residual connections.

    Architecture: Input GCN -> Multiple Residual Blocks -> Output GCN

    Attributes
    ----------
    input_features : int
        Number of input features per node.
    hidden_features : int
        Number of hidden features in residual blocks.
    output_features : int
        Number of output features per node.
    input_projection : SemanticGraphConvolution
        Input projection layer.
    input_norm : nn.Module
        Normalization after input projection.
    input_activation : nn.Module
        Activation after input normalization.
    input_dropout : nn.Dropout
        Dropout after input activation.
    residual_blocks : nn.ModuleList
        List of residual semantic graph blocks.
    output_projection : SemanticGraphConvolution
        Output projection layer.

    Examples
    --------
    >>> adj = compute_adjacency_matrix_from_skeleton(21, get_hand_skeleton_connections())
    >>> model = SemanticGraphNetwork(128, 64, 32, adj, num_residual_blocks=4)
    >>> x = torch.randn(2, 21, 128)
    >>> out = model(x)
    >>> print(out.shape)
    torch.Size([2, 21, 32])
    """

    def __init__(
        self,
        input_features: int,
        hidden_features: int,
        output_features: int,
        adjacency_matrix: Tensor,
        num_residual_blocks: int = 4,
        activation: type[nn.Module] = nn.LeakyReLU,
        normalization: type[nn.Module] = nn.LayerNorm,
        dropout_rate: float = 0.1,
        edge_dropout_rate: float = 0.0,
    ) -> None:
        """Initialize the SemanticGraphNetwork.

        Parameters
        ----------
        input_features : int
            Number of input features per node. Must be positive.
        hidden_features : int
            Number of hidden features in residual blocks. Must be positive.
        output_features : int
            Number of output features per node. Must be positive.
        adjacency_matrix : torch.Tensor
            Graph adjacency matrix. Shape: (num_nodes, num_nodes).
        num_residual_blocks : int, optional
            Number of residual blocks. Must be non-negative. Default: 4.
        activation : Type[nn.Module], optional
            Activation function class. Default: nn.LeakyReLU.
        normalization : Type[nn.Module], optional
            Normalization layer class. Default: nn.LayerNorm.
        dropout_rate : float, optional
            Feature dropout rate. Must be in [0, 1). Default: 0.1.
        edge_dropout_rate : float, optional
            Edge dropout rate. Must be in [0, 1). Default: 0.0.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        super().__init__()

        self.input_features = input_features
        self.hidden_features = hidden_features
        self.output_features = output_features

        # Input projection layer
        self.input_projection = SemanticGraphConvolution(
            input_features,
            hidden_features,
            adjacency_matrix,
            dropout_rate=edge_dropout_rate,
        )
        self.input_norm = normalization(hidden_features)
        self.input_activation = activation(inplace=False)
        self.input_dropout = nn.Dropout(dropout_rate)

        # Residual blocks
        self.residual_blocks = nn.ModuleList(
            [
                ResidualSemanticGraphBlock(
                    hidden_features,
                    adjacency_matrix,
                    activation,
                    normalization,
                    dropout_rate,
                    edge_dropout_rate,
                )
                for _ in range(num_residual_blocks)
            ]
        )

        # Output projection layer
        self.output_projection = SemanticGraphConvolution(
            hidden_features,
            output_features,
            adjacency_matrix,
            dropout_rate=edge_dropout_rate,
        )

    def forward(self, node_features: Tensor) -> Tensor:
        """Forward pass through the complete network.

        Parameters
        ----------
        node_features : torch.Tensor
            Input node features. Shape: (batch, num_nodes, input_features).

        Returns
        -------
        torch.Tensor
            Output node features. Shape: (batch, num_nodes, output_features).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        # Input processing
        out = self.input_projection(node_features)
        out = self.input_norm(out)
        out = self.input_activation(out)
        out = self.input_dropout(out)

        # Pass through residual blocks
        for block in self.residual_blocks:
            out = block(out)

        # Output projection
        out = self.output_projection(out)

        return out

    def get_learnable_adjacency_matrices(self) -> list:
        """Return current learnable adjacency matrices for analysis.

        Parameters
        ----------
        None

        Returns
        -------
        list[torch.Tensor]
            List of adjacency matrices from all SemanticGraphConvolution layers.
            Each tensor has shape (num_nodes, num_nodes).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        matrices = []
        for module in self.modules():
            if isinstance(module, SemanticGraphConvolution):
                matrices.append(module._build_adjacency_matrix())
        return matrices


# ------------------------------
if __name__ == "__main__":
    # Example usage
    num_joints = 21
    input_features = 128
    output_features = 64
    adjacency_matrix = get_hand_skeleton_connections(include_palm_connections=True)
    adjacency_matrix = compute_adjacency_matrix_from_skeleton(
        num_joints, adjacency_matrix
    )

    model = SemanticGraphNetwork(
        input_features=input_features,
        hidden_features=64,
        output_features=output_features,
        adjacency_matrix=adjacency_matrix,
        num_residual_blocks=4,
        activation=nn.ReLU,
        normalization=nn.LayerNorm,
        dropout_rate=0.1,
        edge_dropout_rate=0.1,
    )

    # Dummy input tensor with shape [Batch, NumNodes, InputFeatures]
    dummy_input = torch.randn(2, num_joints, input_features)
    output = model(dummy_input)
    print(
        "Output shape:", output.shape
    )  # Should be [Batch, NumNodes, OutputFeatures]
