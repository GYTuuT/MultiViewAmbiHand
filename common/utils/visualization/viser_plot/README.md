# ViserPlot

`ViserPlot` is the single public entry point for browser-based interactive 3D
visualization in this package. It wraps the stock
[viser](https://github.com/viser-project/viser) Python API with consistent
array validation, scene transforms, length-unit conversion, camera fitting,
node updates, and export helpers.

Use it for interactive 3D inspection of meshes, point clouds, skeletons,
images, and calibrated camera rigs. It does not provide 2D plotting or a custom
browser renderer; all rendering features remain within stock viser.

## Requirements

Run examples from the repository root so the `common` package is importable.
Use the project Python environment, which must provide NumPy and Trimesh.
`ViserPlot` performs a strict runtime check for exactly `viser==1.0.30`:

```bash
python -m pip install "viser==1.0.30"
```

Import only the package-level facade:

```python
from common.utils.visualization.viser_plot import ViserPlot
```

The package intentionally exposes no public configuration, pose, style, or
node-handle classes.

## Quick start

```python
import numpy as np

from common.utils.visualization.viser_plot import ViserPlot

vertices = np.array(
    [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0]], dtype=np.float32
)
faces = np.array([[0, 1, 2]], dtype=np.int64)
points = np.array([[0.0, 0.0, 0.0], [0.1, 0.1, 0.15]])

with ViserPlot(label="3D inspection", preset="studio") as plot:
    plot.add_mesh(
        "/scene/surface", vertices, faces, color=(56, 189, 248, 255), roughness=0.6
    )
    plot.add_point_cloud("/scene/points", points, (251, 191, 36), point_size=0.008)
    plot.fit_camera()
    html_path = plot.save_html("outputs/scene.html")
    print(f"Standalone scene written to {html_path}")
```

Constructing `ViserPlot`, building the scene, and exporting HTML or `.viser`
recordings use only in-memory state. They do not open a port. The context
manager releases the recorder when work finishes.

## Online viewing

Start the HTTP/WebSocket server only when a live browser viewer is needed:

```python
with ViserPlot(label="3D inspection") as plot:
    plot.add_point_cloud("/scene/points", points, (251, 191, 36))
    plot.fit_camera()

    url = plot.start_server()
    print(f"Open {url}")
    plot.wait()
```

`start_server()` is idempotent: repeated calls return the same active URL.
`wait()`, `url`, and `capture_render()` require the server to have been started.
`wait()` blocks until `close()` is called; pressing Ctrl-C while waiting closes
the viewer.

The default host is `127.0.0.1`, which is appropriate for local and SSH tunnel
use. Binding to a non-loopback interface can expose the viewer to the network
and should be an explicit choice. If the requested port is unavailable, viser
may select another port; `plot.url` reports the actual one.

## Coordinates, units, and scene names

### Length units

`scale_to_meter` converts caller length units to meters for every metric input.
Leave it at `1.0` for meter-valued data or use `0.001` for millimeters:

```python
plot = ViserPlot(scale_to_meter=0.001)
plot.add_point_cloud(
    "/scene/points_mm",
    np.array([[0.0, 0.0, 0.0], [100.0, 50.0, 20.0]]),
    (255, 120, 80),
    point_size=2.0,
)
```

Positions, mesh vertices, point sizes, image-plane dimensions, frustum sizes,
frame axes, fog distances, scene-relative font heights, explicit camera-fit
bounds, and background depth all use caller length units. Node `scale` is
dimensionless. Line widths are stock-viser screen-space widths and are not
converted by `scale_to_meter`.

### Poses and transforms

Every scene-creation method accepts the same pose arguments:

- `position=(x, y, z)` in caller length units;
- `wxyz=(w, x, y, z)` as a real-first local-to-parent quaternion;
- `scale=s` or `scale=(sx, sy, sz)` as positive dimensionless scaling; or
- `transform=T` as a homogeneous local-to-parent rigid transform.

For a transform, points follow
`p_parent = T[:3, :3] @ p_local + T[:3, 3]`. The rotation must be orthonormal
with determinant `+1`, and the last row must be `[0, 0, 0, 1]`.
`transform` cannot be combined with `position` or `wxyz`, but it may be combined
with `scale`.

```python
camera_to_world = np.eye(4)
camera_to_world[:3, 3] = [0.3, -0.2, 0.5]

plot.add_frame("/scene/camera_frame", transform=camera_to_world, axes_length=0.08)
```

Set `up_direction` when constructing the plot. Supported values are `+x`,
`+y`, `+z`, `-x`, `-y`, and `-z`; the default is `+z`. For an OpenCV-style
world where image `y` points downward, `up_direction="-y"` is often useful.

### Scene names

Names are normalized to absolute slash-prefixed paths, so `scene/hand` and
`/scene/hand` identify the same node. Names must be unique. Viser interprets
slash-separated names as a scene tree, and node poses are local to their
parent. The `/__viser_plot__` subtree is reserved for viewer-owned lights and
the grid.

Node-control methods use names rather than handles. Keep stable names when a
node will be updated later.

## Rendering and environment

Choose one initial render preset with the `preset` constructor argument or
replace it later with `set_render_preset()`:

| Preset | Intended use | Stock-viser arrangement |
| --- | --- | --- |
| `analysis` | Geometry inspection | Default lights, no environment background |
| `studio` | General mesh viewing | Hidden studio HDR lighting and cast shadows |
| `pbr` | Authored material inspection | Visible warehouse HDR environment |

The default is `studio`. `show_grid=True` adds the preset-owned reference grid.
Changing the preset replaces viewer-owned lights, environment, fog state, and
grid. Apply custom environment and fog settings after the final preset change.

### Built-in HDR environments

`set_environment()` accepts only the HDR environments bundled by viser 1.0.30:

`apartment`, `city`, `dawn`, `forest`, `lobby`, `night`, `park`, `studio`,
`sunset`, and `warehouse`.

```python
plot.set_environment(
    "forest",
    background=True,
    background_blurriness=0.2,
    background_intensity=0.7,
    environment_intensity=0.8,
)
```

Pass `None` to disable the environment map. Custom `.hdr` or `.exr` uploads are
not supported by this facade because stock viser 1.0.30 exposes no such Python
API.

### Fog

```python
plot.set_fog(near=0.5, far=4.0, color=(225, 230, 240))
plot.clear_fog()
```

Fog distances use caller length units. `far` must be greater than `near`.

## Static PBR meshes and GLB assets

### Build a PBR mesh from arrays

Use `add_mesh()` for ordinary static triangle meshes:

```python
plot.add_mesh(
    "/scene/hand",
    vertices,
    faces,
    color=(56, 189, 248, 255),
    metallic=0.0,
    roughness=0.55,
    double_sided=True,
    cast_shadow=True,
    receive_shadow=True,
    transform=object_to_world,
)
```

Vertices have shape `(V, 3)` and faces are integer indices with shape `(F, 3)`.
The RGBA color uses display-space bytes in `[0, 255]`; RGB is converted to the
linear base-color factor required by glTF. This convenience path creates an
opaque material. Use an authored GLB when textures or more specialized material
behavior are required.

### Load a PBR asset

`add_pbr_asset()` accepts a `.glb` path, GLB bytes, or a `trimesh.Trimesh`:

```python
plot.add_pbr_asset(
    "/scene/object", "assets/object.glb", transform=object_to_world, scale=1.0
)
```

GLB files must be self-contained glTF 2.0 binaries. External buffer or image
URIs are rejected, and `.gltf` paths are not accepted. A supplied Trimesh is
copied before it crosses the viser boundary, so the caller's mesh is not
mutated.

Static PBR geometry is replaced as a whole when its geometry or material must
change. Use a dynamic mesh for frequent vertex updates.

## Dynamic meshes, points, lines, and skeletons

### Dynamic mesh

`add_dynamic_mesh()` uses viser's simple-mesh path and keeps the topology fixed:

```python
plot.add_dynamic_mesh(
    "/scene/deforming_hand",
    vertices,
    faces,
    color=(90, 200, 255),
    material="standard",
    flat_shading=False,
    side="double",
)

updated_vertices = vertices + np.array([0.0, 0.0, 0.01])
plot.update_mesh_vertices("/scene/deforming_hand", updated_vertices)
```

Updates must preserve the creation-time vertex count. The face array, style,
and material remain unchanged. Colors can be one RGB value or per-vertex RGB
values with shape `(V, 3)`.

### Point clouds and line segments

```python
plot.add_point_cloud(
    "/scene/cloud",
    points,
    colors=(255, 80, 80),
    point_size=0.005,
    point_shape="circle",
)

segments = np.array(
    [[[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]], [[0.0, 0.0, 0.0], [0.0, 0.1, 0.0]]]
)
plot.add_line_segments(
    "/scene/axes_lines", segments, colors=(255, 255, 255), line_width=2.0
)
```

Point arrays have shape `(N, 3)`. Independent segments have shape `(N, 2, 3)`.
Colors may be a single RGB value or values aligned with the respective point or
segment endpoint array.

### Skeletons

```python
joints = np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.09, 0.02, 0.0]])
edges = np.array([[0, 1], [1, 2]], dtype=np.int64)

plot.add_skeleton(
    "/scene/pose",
    joints,
    edges,
    color=(251, 191, 36),
    line_width=3.0,
    point_size=0.006,
)
```

Joints have shape `(J, 3)` and edges are valid integer joint pairs with shape
`(E, 2)`. The method creates `/scene/pose/bones` and `/scene/pose/joints`; it
does not create a renderable node at `/scene/pose`. Address the two child names
when changing visibility, pose, callbacks, or removal after creation.

## Images

### Image plane in the 3D scene

```python
image = np.zeros((480, 640, 3), dtype=np.uint8)

plot.add_image_plane(
    "/scene/reference_image", image, width=0.32, position=(0.0, 0.0, 0.4)
)

replacement = np.full_like(image, 160)
plot.update_image("/scene/reference_image", replacement)
```

Images have shape `(H, W, 3)` or `(H, W, 4)`. Integer images use `[0, 255]`;
floating images use `[0, 1]`. The plane lies in local XY. If `height` is
omitted, the source aspect ratio is preserved. An update must keep the original
shape.

### Viewport background

```python
background = np.zeros((480, 640, 3), dtype=np.uint8)
depth = np.full((480, 640), 1.5, dtype=np.float32)

plot.set_background_image(background, depth=depth)
plot.set_background_image(None)
```

Background images must be RGB. Optional depth has shape `(H, W)`, must be
finite and non-negative, and uses caller length units. Clear the background by
passing `None`; depth must also be `None` in that call.

## Cameras, frames, and labels

### Camera frustum from OpenCV intrinsics

```python
intrinsics = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
camera_to_world = np.eye(4)

plot.add_camera_frustum(
    "/scene/cameras/cam0",
    intrinsics,
    image_size=(480, 640),
    frustum_scale=0.15,
    transform=camera_to_world,
)
```

`image_size` is `(height, width)`. It can be omitted when `image=` is supplied,
in which case the image shape defines the size. If both are supplied, they must
match.

Stock viser exposes only a symmetric vertical field of view and one aspect
ratio. The facade therefore uses `fy` and image aspect; it cannot represent
`fx` or principal-point offsets.

### Frames and labels

```python
plot.add_frame("/scene/world", axes_length=0.1, axes_radius=0.004)
plot.add_label("/scene/world/label", "World origin", position=(0.0, 0.02, 0.0))
```

Labels can use screen-relative or scene-relative sizing. Node `scale` does not
change label font size; use `font_screen_scale` or `font_scene_height`.

## Node control and interaction

All node operations use the normalized scene name:

```python
plot.set_node_visible("/scene/object", False)

plot.set_node_pose(
    "/scene/object", position=(0.1, 0.0, 0.0), wxyz=(1.0, 0.0, 0.0, 0.0), scale=1.2
)


def report_click(event):
    print(event)


plot.on_node_click("/scene/object", report_click)
plot.remove_node("/scene/object")
```

`set_node_pose()` replaces the complete pose. Omitted position and quaternion
values reset to identity, and the default scale is `1.0`. Click callbacks
receive viser's native pointer event and require a connected browser.

Type-specific updates are available for dynamic-mesh vertices and image-plane
pixels. Updating a node by the wrong type raises `TypeError`; unknown or removed
names raise `KeyError`.

## Camera fitting

Call `fit_camera()` after adding geometry:

```python
plot.fit_camera(view_direction=(1.0, -1.0, 0.75), margin=1.25)
```

With no explicit bounds, the method unions visible bounded nodes owned by the
plot. Static meshes, dynamic meshes, point clouds, line segments, and image
planes contribute bounds. Frames, labels, and camera frustums do not.

Automatic bounds apply each node's own pose, but they do not resolve
transformed ancestors. For nested kinematic trees, or when cameras should be
included in the fit, pass explicit world-space bounds with shape `(2, 3)` in
caller length units:

```python
scene_bounds = np.array([[-0.4, -0.3, -0.2], [0.6, 0.5, 0.8]])
plot.fit_camera(scene_bounds, view_direction=(1.0, -1.0, 1.0))
```

The method updates the initial camera and all clients connected at call time.
Its `fov` argument is a vertical field of view in radians.

## Capture and export

### Capture a browser render

```python
render = plot.capture_render(width=1280, height=720)
```

Rendering happens in a connected browser, not in the Python process. Capture
requires `start_server()` and fails when no client is connected. When multiple
clients are connected, pass the desired `client_id` because each browser owns
its camera.

### Export the scene

```python
html_path = plot.save_html("outputs/scene")
recording_path = plot.save_viser("outputs/scene.viser")
```

Missing parent directories are created, and the expected suffix is appended
when omitted. Neither export method starts a server. HTML keeps stock-client
camera interaction but cannot retain Python callbacks or future live updates.
The `.viser` output uses viser's native recording format.

## Public API summary

| Area | Methods |
| --- | --- |
| Rendering | `set_render_preset`, `set_environment`, `set_fog`, `clear_fog` |
| Static geometry | `add_mesh`, `add_pbr_asset` |
| Dynamic geometry | `add_dynamic_mesh`, `update_mesh_vertices` |
| Primitives | `add_point_cloud`, `add_line_segments`, `add_skeleton` |
| Images | `add_image_plane`, `update_image`, `set_background_image` |
| Cameras and annotation | `add_camera_frustum`, `add_frame`, `add_label` |
| Node control | `set_node_pose`, `set_node_visible`, `on_node_click`, `remove_node` |
| Camera | `fit_camera` |
| Online and lifetime | `start_server`, `url`, `wait`, `capture_render`, `close` |
| Export | `save_html`, `save_viser` |

Only `ViserPlot` is part of the package-level public API. Importing the package
and constructing the class do not start a server.

## Common errors and limitations

- **Version error:** use exactly `viser==1.0.30`.
- **Duplicate node:** every normalized scene name must be unique.
- **Reserved node:** do not create nodes under `/__viser_plot__`.
- **Mixed pose inputs:** do not combine `transform` with `position` or `wxyz`.
- **Invalid geometry:** use finite arrays and the exact shapes documented above;
  face and edge indices must be in range.
- **Dynamic topology change:** vertex updates must keep the original count.
- **Image shape change:** image-plane updates must keep the original shape.
- **No camera-fit geometry:** pass explicit bounds when no visible bounded node
  exists.
- **GLB external resources:** embed buffers and textures in one `.glb` file.
- **Server not started:** call `start_server()` before `url`, `wait()`, or
  `capture_render()`.
- **No capture client:** open the viewer in a browser before capture.
- **Preset reset:** changing render presets replaces environment and fog state.
- **No custom HDR upload:** select one of viser's built-in environments.
- **Frustum approximation:** `fx` and principal-point offsets are not represented.
- **No Python behavior in HTML:** callbacks and live updates require the server.

## Complete repository example

See
[`scene_adapter.py`](../../../../MultiViewOptimization/benchmark_knownExtr_realBbox/evaluation/visualization/scene_adapter.py)
for a calibrated RealBbox scene containing predicted and GroundTruth hands,
objects, source images on camera frustums, and explicit camera fitting. Its
resolved scene is written by the shared
[`rendering.py`](../../../../MultiViewOptimization/visualization/rendering.py).
