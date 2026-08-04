# WebPlot

`WebPlot` builds self-contained, interactive Plotly figures for images,
Cartesian 2D data, and 3D geometry. A figure is organized as a grid of panels;
each plotting call creates its target panel when needed or adds a trace to the
compatible panel already at that position.

## Quick start

```python
import numpy as np

from common.utils.visualization.web_plot import WebPlot

image = np.zeros((480, 640, 3), dtype=np.uint8)
keypoints = np.array([[120, 80], [220, 160], [310, 240]])
points_world = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.2]])

plot = WebPlot(rows=1, cols=2, title="Frame inspection")
plot.add_image(image, pos=(1, 1), panel_title="Image")
plot.add_points2d(keypoints, pos=(1, 1), space="image", name="Keypoints")
plot.add_points3d(points_world, pos=(1, 2), panel_title="World", name="Points")

plot.write_html("outputs/frame_inspection.html")
```

Grid positions are one-based `(row, column)` tuples. `write_html()` creates
missing parent directories and writes an interactive HTML file that can be
opened without a Python process. Keep the generated `plotly.min.js` beside the
HTML file when moving the output.

## Panels and layout

Construct the grid with `WebPlot(rows=..., cols=...)`. The default is a single
panel. A plotting call creates its panel automatically, so there is no separate
subplot setup step.

The first trace at a position determines the panel type:

- `add_image()` and `add_heatmap()` create an image panel.
- 2D primitives create a Cartesian panel by default. Pass `space="image"` to
  make the first 2D primitive create an image panel instead.
- 3D primitives create a 3D scene.
- `add_skeleton()` selects a 2D or 3D panel from the point dimension. For a 2D
  image overlay, pass `space="image"`.

Later calls at the same position reuse the panel and must be compatible with
its type. For example, an image can be followed by 2D points, lines, segments,
or a skeleton in image space, but not by 3D points. Conversely, a Cartesian 2D
panel cannot later receive an image.

`panel_title` and `colspan` configure a panel when it is first created. A
`colspan` reserves adjacent grid cells, and a later call cannot create another
panel in those cells. The requested span must stay inside the declared grid.

```python
plot = WebPlot(rows=2, cols=3)
plot.add_points3d(points_world, pos=(1, 1), colspan=2, panel_title="Wide scene")
plot.add_image(image, pos=(1, 3), panel_title="Camera")
plot.add_line2d(np.array([[0.0, 0.0], [1.0, 1.0]]), pos=(2, 1))
```

## Images and heatmaps

Images may have shape `(H, W)`, `(H, W, 1)`, `(H, W, 3)`, or `(H, W, 4)`.
Three- and four-channel arrays are interpreted as RGB and RGBA data. Image
panels use a top-left origin: `x` increases to the right and `y` increases
downward.

```python
plot = WebPlot(rows=1, cols=2)
plot.add_image(image, pos=(1, 1), name="RGB")
plot.add_heatmap(np.random.rand(48, 64), pos=(1, 2), name="Score")
```

All raster content in one image panel must have the same height and width.
This keeps image-space overlays aligned.

## 2D primitives

Use the following methods with points represented as `(N, 2)` arrays:

| Method | Input | Result |
| --- | --- | --- |
| `add_points2d(points)` | `(N, 2)` | Markers |
| `add_line2d(points)` | `(N, 2)` | One connected polyline |
| `add_segments2d(segments)` | `(N, 2, 2)` | Independent line segments |

Each method accepts `space="xy"` or `space="image"`. Cartesian space is the
default for a new panel and uses the usual upward-increasing `y` axis. Image
space uses the downward-increasing `y` axis and is intended for raster
overlays.

```python
outline = np.array([[20, 30], [100, 30], [100, 90], [20, 90], [20, 30]])
segments = np.array([[[20, 30], [100, 90]], [[100, 30], [20, 90]]])

plot = WebPlot()
plot.add_line2d(outline, space="image", name="Box", color="#ff7f0e")
plot.add_segments2d(segments, space="image", name="Diagonals")
```

## 3D primitives

Three-dimensional points use `(N, 3)` arrays and segments use `(N, 2, 3)`
arrays:

| Method | Input | Result |
| --- | --- | --- |
| `add_points3d(points)` | `(N, 3)` | Markers |
| `add_line3d(points)` | `(N, 3)` | One connected polyline |
| `add_segments3d(segments)` | `(N, 2, 3)` | Independent line segments |
| `add_mesh3d(vertices, faces)` | `(V, 3)`, `(F, 3)` | Triangular mesh |

Point clouds can be capped with `max_points`. If the input is larger, WebPlot
selects evenly spaced samples in input order; the result is deterministic.

```python
vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
faces = np.array([[0, 1, 2]])

plot = WebPlot()
plot.add_mesh3d(
    vertices,
    faces,
    opacity=1.0,
    flat_shading=True,
    lighting={"facenormalsepsilon": 0.0},
    name="Surface",
)
plot.add_points3d(vertices, size=5.0, name="Vertices")
```

`flat_shading=False` uses smooth vertex normals, while `True` uses one normal
per triangle. The optional `lighting` mapping accepts Plotly Mesh3d lighting
fields, including `vertexnormalsepsilon` and `facenormalsepsilon`. Normal
epsilon values are evaluated after Plotly scales the complete 3D scene, so
small meshes displayed beside a large camera rig may require an explicit
scale-appropriate value.

Transparent Mesh3d surfaces do not provide reliable per-triangle depth sorting.
For geometry inspection, prefer `opacity=1.0`; represent a comparison surface
with lines or points instead of overlapping two transparent solid meshes.

## Skeletons

`add_skeleton(points, joint_pairs)` accepts either `(J, 2)` or `(J, 3)` points.
`joint_pairs` is an iterable of zero-based `(start_joint, end_joint)` indices.
The method draws bones and joints as separate traces.

```python
joints = np.array([[80, 60], [120, 100], [150, 150]])
bones = [(0, 1), (1, 2)]

plot = WebPlot()
plot.add_image(image)
plot.add_skeleton(
    joints,
    bones,
    space="image",
    name="Hand",
    line_color="#2ca02c",
    point_color="#d62728",
)
```

Joint indices must be valid for the supplied point array. Empty `(0, 2)` and
`(0, 3)` arrays are supported; their second dimension still determines the
panel type.

## Camera frustums

`add_camera_frustum()` adds a camera pyramid and image-plane rectangle to a 3D
panel. It accepts a world-to-camera transform, OpenCV-style intrinsics, and the
source image size as `(height, width)`.

```python
world_to_camera = np.eye(4)
intrinsics = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])

plot = WebPlot()
plot.add_camera_frustum(
    world_to_camera, intrinsics, image_size=(480, 640), depth=0.25, name="Camera 0"
)
plot.add_points3d(points_world, name="World points")
```

The transform must be a homogeneous `(4, 4)` rigid transform whose rotation is
orthonormal with determinant `+1`. Intrinsics must be an invertible `(3, 3)`
OpenCV matrix with positive focal lengths and last row `[0, 0, 1]`. Image
dimensions must be positive, and `depth` must be greater than zero. WebPlot
inverts the world-to-camera transform to display the frustum in world
coordinates.

## Output

`WebPlot` offers three output paths:

- `to_figure()` returns the assembled `plotly.graph_objects.Figure` for further
  Plotly customization.
- `write_html(path)` writes an interactive HTML file and returns the output
  `Path`. The `.html` suffix is added when omitted. Plotly.js is stored as a
  shared `plotly.min.js` file in the same directory.
- `show()` opens the figure with Plotly's browser renderer.

```python
figure = plot.to_figure()
figure.update_layout(showlegend=False)

output_path = plot.write_html("outputs/result")  # outputs/result.html
plot.show()
```

`show()` requires a usable browser in the current environment. For headless or
remote runs, prefer `write_html()` and open the resulting file elsewhere.

## Styling

Most primitives accept `name`, `color`, and size or width arguments. Meshes
also accept `opacity`, `flat_shading`, a Plotly `lighting` mapping, and optional
per-vertex RGB or RGBA colors; heatmaps accept a Plotly colorscale.
`WebPlot.colors` provides the eight-color default palette used by the plotting
helpers.

## Common errors

- **Panel type conflict:** do not mix image/Cartesian and 3D content at one
  position. For 2D raster overlays, use `space="image"` consistently.
- **Overlapping panels:** do not target a cell already covered by another
  panel's `colspan`.
- **Position outside the grid:** positions are one-based and must fit within
  `rows` and `cols`.
- **Mismatched image dimensions:** all images and heatmaps in one image panel
  must share `(height, width)`.
- **Invalid array shape:** use the exact point, segment, face, transform, and
  intrinsic shapes shown above.
- **Invalid skeleton edge:** every index in `joint_pairs` must refer to an
  existing joint.
- **No traces:** add at least one primitive before calling `to_figure()`,
  `write_html()`, or `show()`.
- **Invalid output suffix:** pass a path with an `.html` suffix or no suffix.

Only `WebPlot` is part of the public `web_plot` package API. Panel and theme
implementation details are private and should not be imported directly.
