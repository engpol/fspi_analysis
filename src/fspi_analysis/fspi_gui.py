import napari
import numpy as np
from skimage import data, io, filters, color, util, transform
from magicgui.widgets import PushButton, Container, FloatSlider, IntSlider, Label, FloatSpinBox, ComboBox, FileEdit
import pathlib
from qtpy.QtWidgets import QMessageBox
import traceback
import pandas as pd
from datetime import datetime
import json
import tifffile
import dask.array as da
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize
from vispy.color import Colormap
from dask import delayed

_WORK_SIZE = 1000


def _to_gray_float(image_2d):
    img = np.asarray(image_2d)
    if img.ndim == 3 and img.shape[-1] in (3, 4):
        img = color.rgb2gray(util.img_as_float(img[..., :3]))
    else:
        img = util.img_as_float(img).astype(float)
    # Stretch to 0-1 so the parameters behave the same for 8 and 16 bit data
    lo, hi = np.percentile(img, (0.5, 99.5))
    if hi > lo:
        img = np.clip((img - lo) / (hi - lo), 0, 1)
    return img


def _best_path(energy, max_step):
    """Column-by-column path through `energy` maximising the summed energy,
    moving at most `max_step` rows between neighbouring columns."""
    h, w = energy.shape
    acc = np.empty_like(energy)
    back = np.empty((h, w), dtype=np.int64)
    acc[:, 0] = energy[:, 0]
    rows = np.arange(h)
    offsets = np.arange(-max_step, max_step + 1)
    for x in range(1, w):
        prev = acc[:, x - 1]
        # candidates[k, y] = prev[y + offsets[k]] (out of range -> -inf)
        idx = rows[None, :] + offsets[:, None]
        valid = (idx >= 0) & (idx < h)
        cand = np.where(valid, prev[np.clip(idx, 0, h - 1)], -np.inf)
        k = np.argmax(cand, axis=0)
        back[:, x] = rows + offsets[k]
        acc[:, x] = energy[:, x] + cand[k, rows]
    path = np.empty(w, dtype=np.int64)
    path[-1] = int(np.argmax(acc[:, -1]))
    for x in range(w - 1, 0, -1):
        path[x - 1] = back[path[x], x]
    return path, float(acc[path[-1], -1])


def estimate_surface_boundary(image_2d, n_nodes=25, polarity="auto",
                              smoothing=2.0, max_slope=1.0, margin=0.02,
                              return_debug=False):
    """Estimate the water/sediment surface as an equally spaced polyline.

    Parameters
    ----------
    image_2d : array (H, W) or (H, W, 3/4)
        One image (a single slice for stacks). Water should be at the top.
    n_nodes : int
        Number of polyline nodes, equally spaced across the full width
        (first node at column 0, last at column W-1).
    polarity : {"auto", "dark_above", "bright_above"}
        Whether the water is darker or brighter than the sediment.
    smoothing : float
        Gaussian sigma, in work-image pixels, applied before the Scharr filter.
    max_slope : float
        Largest vertical move per column allowed for the traced line
        (in work-image pixels per pixel, i.e. 1.0 = 45 degrees).
    margin : float
        Fraction of the height ignored at the very top and bottom, so the
        frame edges of the photo are never picked.

    Returns
    -------
    nodes : ndarray (n_nodes, 2)
        (row, col) coordinates in full-resolution pixels, ready to be used as
        a napari 'path' shape.
    """
    n_nodes = int(max(2, n_nodes))
    gray = _to_gray_float(image_2d)
    H, W = gray.shape

    scale = min(1.0, _WORK_SIZE / max(H, W))
    work = transform.rescale(gray, scale, anti_aliasing=True) if scale < 1 else gray
    h, w = work.shape

    work = filters.gaussian(work, sigma=smoothing)
    # scharr_h: horizontal edges; positive where intensity increases downwards
    grad = filters.scharr_h(work)
    m = max(1, int(round(margin * h)))
    grad[:m] = 0
    grad[-m:] = 0

    candidates = []
    if polarity in ("auto", "dark_above"):
        candidates.append(("dark_above", np.clip(grad, 0, None)))
    if polarity in ("auto", "bright_above"):
        candidates.append(("bright_above", np.clip(-grad, 0, None)))

    max_step = max(1, int(round(max_slope)))
    best = None
    for name, energy in candidates:
        norm = np.percentile(energy, 99.9)
        if norm > 0:
            energy = np.clip(energy / norm, 0, 1)
        path, score = _best_path(energy, max_step)
        if best is None or score > best[1]:
            best = (path, score, name)
    path_work, _, chosen = best

    # Back to full-resolution coordinates
    path_cols = (np.arange(w) + 0.5) / scale - 0.5
    path_rows = (path_work + 0.5) / scale - 0.5

    node_cols = np.linspace(0, W - 1, n_nodes)
    half = (W - 1) / (n_nodes - 1) / 2.0
    node_rows = np.empty(n_nodes)
    for i, c in enumerate(node_cols):
        sel = np.abs(path_cols - c) <= half
        if not np.any(sel):
            sel = np.argmin(np.abs(path_cols - c))
        node_rows[i] = np.median(path_rows[sel])
    node_rows = np.clip(node_rows, 0, H - 1)

    nodes = np.column_stack([node_rows, node_cols])
    if return_debug:
        return nodes, {"path_rows": path_rows, "path_cols": path_cols,
                       "polarity": chosen}
    return nodes


class ImageAnalysisApp:
    AUTO_BOUNDARY_EDGE_WIDTH = 10  # line width of the auto-estimated surface path

    def __init__(self, viewer):
        self.viewer = viewer
        
        # State variables
        self.mode = "Single Image"
        self.last_loaded_directory = None
        self.last_loaded_stem = None
        self.saved_paths = {} # Dictionary to store paths per Z-slice {z_index: np.ndarray}
        self.current_z = 0
        self.confirmed_y_depth = None
        
        # Build UI
        self.setup_ui()
        self.connect_events()

    def setup_ui(self):
        # UI Elements
        self.status_label = Label(value="Welcome! Load an image/stack to start.")
        
        # --- Mode Selectors ---
        self.mode_selector = ComboBox(choices=["Single Image", "Image Stack", "Single Image (RGB)", "Image Stack (RGB)"], label="Mode:")
        self.spi_mode_selector = ComboBox(choices=["fSPI", "SPI"], label="SPI Mode:")
        
        # Explicit Load Buttons
        self.load_image_path = FileEdit(label="Choose File:", mode="r")
        self.load_image_btn = PushButton(text="Load Selected Image")
        
        # Automatic surface boundary guess (separate from alignment preview)
        self.boundary_nodes_widget = IntSlider(value=25, min=5, max=100, label="Boundary Nodes:")
        self.estimate_boundary_button = PushButton(text="Auto-Estimate Surface Boundary")

        # Alignment & Path controls
        self.save_contour_button = PushButton(text="Confirm Contour for Current Slice")
        self.save_contour_button.visible = False # Only for stack mode
        self.align_button = PushButton(text="Preview Aligned Image/Stack")
        self.clear_paths_button = PushButton(text="Clear Alignment Paths")
        
        # Stack Annotation Saving/Loading
        self.load_ann_path = FileEdit(label="Annotations:", mode="r")
        self.load_ann_path.visible = False
        self.load_ann_btn = PushButton(text="Load Selected JSON")
        self.load_ann_btn.visible = False
        self.save_ann_button = PushButton(text="Save Annotations (.json)")
        self.save_ann_button.visible = False
        
        # Depth controls
        self.determine_depth_button = PushButton(text="Determine Custom Depth")
        self.depth_slider = IntSlider(value=100, min=0, max=200, label="Depth (Y):", visible=False)
        self.confirm_depth_button = PushButton(text="Confirm Depth Y", visible=False)
        
        # Threshold controls
        self.threshold_value_widget = FloatSlider(value=0.5, min=0.0, max=1.0, step=0.005, label="Threshold:")
        
        # RGB Threshold Sliders
        self.threshold_R = FloatSlider(value=0.5, min=0.0, max=1.0, step=0.005, label="Threshold (Red):", visible=False)
        self.threshold_G = FloatSlider(value=0.5, min=0.0, max=1.0, step=0.005, label="Threshold (Green):", visible=False)
        self.threshold_B = FloatSlider(value=0.5, min=0.0, max=1.0, step=0.005, label="Threshold (Blue):", visible=False)
        
        self.auto_threshold_button = PushButton(text="Auto Threshold (Current Slice)")
        self.apply_threshold_button = PushButton(text="Apply Threshold")
        
        # Output controls
        self.real_core_size_widget = FloatSpinBox(value=6, min=0.001, max=100000, step=0.1, label="Real Core Size (cm):")
        self.core_width_px_widget = FloatSpinBox(value=671, min=1.0, max=100000, step=1, label="Core Width (px):")
        self.process_save_button = PushButton(text="Process & Save Results")
        
        self.reset_button = PushButton(text="Reset for Next Image")

        # Container Assembly
        self.control_container = Container(widgets=[
            self.mode_selector, self.spi_mode_selector, self.load_image_path, self.load_image_btn, 
            Label(value="--- Alignment & Contours ---"), 
            self.boundary_nodes_widget, self.estimate_boundary_button,
            self.save_contour_button, self.align_button, self.clear_paths_button,
            self.load_ann_path, self.load_ann_btn, self.save_ann_button, 
            Label(value="--- Custom Depth ---"), 
            self.determine_depth_button, self.depth_slider, self.confirm_depth_button,
            Label(value="--- Thresholding ---"), 
            self.auto_threshold_button, 
            self.threshold_value_widget, self.threshold_R, self.threshold_G, self.threshold_B, # Dynamically swapped
            self.apply_threshold_button,
            Label(value="--- Output ---"), 
            self.real_core_size_widget, self.core_width_px_widget, self.process_save_button, 
            Label(value="--- General ---"), 
            self.reset_button, self.status_label
        ])

    def connect_events(self):
        self.mode_selector.changed.connect(self.on_mode_change)
        self.load_image_btn.clicked.connect(self.load_new_image)
        self.estimate_boundary_button.clicked.connect(self.estimate_boundary)
        self.save_contour_button.clicked.connect(self.save_contour_for_slice)
        self.align_button.clicked.connect(self.manual_align_trigger)
        self.clear_paths_button.clicked.connect(self.clear_paths)
        
        self.save_ann_button.clicked.connect(self.save_annotations)
        self.load_ann_btn.clicked.connect(self.load_annotations)
        
        self.determine_depth_button.clicked.connect(self.start_depth_determination)
        self.depth_slider.changed.connect(self._update_depth_line)
        self.confirm_depth_button.clicked.connect(self.confirm_selected_depth)
        
        self.auto_threshold_button.clicked.connect(self.calculate_auto_threshold)
        self.apply_threshold_button.clicked.connect(self.apply_manual_threshold)
        self.threshold_value_widget.changed.connect(self._update_threshold_preview)
        
        self.threshold_R.changed.connect(self._update_threshold_preview)
        self.threshold_G.changed.connect(self._update_threshold_preview)
        self.threshold_B.changed.connect(self._update_threshold_preview)
        
        self.process_save_button.clicked.connect(self.process_and_save)
        self.reset_button.clicked.connect(self.reset_viewer_state)
        
        self.viewer.dims.events.current_step.connect(self.on_slice_change)

    def on_mode_change(self):
        self.mode = self.mode_selector.value
        is_stack = "Stack" in self.mode
        is_rgb = "(RGB)" in self.mode
        
        self.save_contour_button.visible = is_stack
        self.save_ann_button.visible = is_stack
        self.load_ann_path.visible = is_stack
        self.load_ann_btn.visible = is_stack
        
        self.threshold_value_widget.visible = not is_rgb
        self.threshold_R.visible = is_rgb
        self.threshold_G.visible = is_rgb
        self.threshold_B.visible = is_rgb
        
        self.status_label.value = f"Switched to {self.mode} mode."

    def load_new_image(self):
        image_path = pathlib.Path(self.load_image_path.value)
        if not image_path.is_file(): 
            self.status_label.value = "Please select a valid file."
            return
            
        self.reset_viewer_state()
        self.status_label.value = f"Loading: {image_path.name}..."
        
        try:
            if image_path.suffix.lower() in ['.tif', '.tiff']:
                loaded_image_data = tifffile.memmap(str(image_path))
                self.status_label.value = f"Virtual Stack Loaded: {image_path.name}"
            else:
                loaded_image_data = io.imread(image_path)
                self.status_label.value = f"Loaded: {image_path.name}"
            
            is_stack = "Stack" in self.mode
            if is_stack and loaded_image_data.ndim < 3:
                self.status_label.value = "WARNING: Stack mode selected, but 2D image loaded."
            
            self.viewer.add_image(loaded_image_data, name='original_image')
            
            shapes_layer = self.viewer.add_shapes(data=None, ndim=2, shape_type='path', edge_width=2,
                                                  edge_color='cyan', face_color='transparent', name='alignment_path')
            
            # Monkey-patch to avoid negative coordinate crashes
            original_get_status = shapes_layer.get_status
            def safe_get_status(*args, **kwargs):
                try: return original_get_status(*args, **kwargs)
                except Exception: return ""
            shapes_layer.get_status = safe_get_status
            
            self.last_loaded_directory = image_path.parent
            self.last_loaded_stem = image_path.stem
            self.saved_paths = {}
            
            if is_stack:
                self.current_z = self.viewer.dims.current_step[0]
        except Exception as e:
            self.status_label.value = f"Error loading: {e}"

    def on_slice_change(self, event):
        is_stack = "Stack" in self.mode
        if not is_stack or 'original_image' not in self.viewer.layers:
            return
            
        new_z = self.viewer.dims.current_step[0]
        
        if event is not None and new_z == self.current_z:
            return
            
        self.current_z = new_z
        
        if 'alignment_path' in self.viewer.layers:
            shapes_layer = self.viewer.layers['alignment_path']
            
            original_mode = shapes_layer.mode
            shapes_layer.mode = 'pan_zoom'
            
            best_path = self.get_path_for_z(new_z)
            
            try:
                if best_path is not None:
                    shapes_layer.data = [best_path]
                    shapes_layer.shape_type = ['path']
                else:
                    shapes_layer.data = []
            except Exception:
                pass 
                
            shapes_layer.mode = original_mode
                
        self.status_label.value = f"Viewing slice {new_z}."

    def get_path_for_z(self, z):
        if not self.saved_paths: return None
        available_zs = sorted(self.saved_paths.keys())
        best_z = available_zs[0]
        for saved_z in available_zs:
            if saved_z <= z: best_z = saved_z
            else: break
        return self.saved_paths[best_z]

    def estimate_boundary(self):
        """Put an automatic first guess of the water/sediment surface on the
        'alignment_path' layer as an equally spaced, editable polyline.
        It only replaces the drawn path; nothing is aligned or saved."""
        if 'original_image' not in self.viewer.layers or 'alignment_path' not in self.viewer.layers:
            self.status_label.value = "Load an image first."
            return
        try:
            self.status_label.value = "Estimating surface boundary..."
            data = self.viewer.layers['original_image'].data
            is_stack = "Stack" in self.mode
            is_rgb_layer = getattr(self.viewer.layers['original_image'], 'rgb', False)
            if is_stack and data.ndim >= (4 if is_rgb_layer else 3):
                z_val = self.viewer.dims.current_step[0]
                image_2d = np.asarray(data[z_val])
            else:
                image_2d = np.asarray(data)

            nodes = estimate_surface_boundary(image_2d, n_nodes=self.boundary_nodes_widget.value)

            shapes_layer = self.viewer.layers['alignment_path']
            original_mode = shapes_layer.mode
            shapes_layer.mode = 'pan_zoom'
            shapes_layer.data = [nodes]
            shapes_layer.shape_type = ['path']
            # Thicker default line for the generated path (also kept when the
            # path is redrawn on slice changes in stack mode)
            shapes_layer.current_edge_width = self.AUTO_BOUNDARY_EDGE_WIDTH
            shapes_layer.edge_width = [self.AUTO_BOUNDARY_EDGE_WIDTH]
            shapes_layer.mode = original_mode

            msg = f"Boundary estimated ({len(nodes)} nodes). Adjust nodes if needed"
            msg += ", then Confirm Contour for this slice." if is_stack else ", then Preview Alignment."
            self.status_label.value = msg
        except Exception as e:
            self.status_label.value = f"Boundary estimation error: {e}"
            traceback.print_exc()

    def save_contour_for_slice(self):
        try:
            shapes_layer = self.viewer.layers['alignment_path']
            if shapes_layer.data:
                path_data = shapes_layer.data[-1]
                self.saved_paths[self.current_z] = path_data
                self.status_label.value = f"Contour saved for slice {self.current_z}. It will persist for subsequent slices."
            else:
                self.status_label.value = "No path drawn to save."
        except Exception as e:
            self.status_label.value = f"Error saving contour: {e}"

    def save_annotations(self):
        if not self.last_loaded_directory: return
        try:
            serializable_paths = {int(k): v.tolist() for k, v in self.saved_paths.items()}
            out_path = self.last_loaded_directory / f"{self.last_loaded_stem}_annotations.json"
            with open(out_path, 'w') as f:
                json.dump(serializable_paths, f)
            self.status_label.value = f"Annotations saved to {out_path.name}"
        except Exception as e:
            self.status_label.value = f"Error saving annotations: {e}"

    def load_annotations(self):
        file_path = pathlib.Path(self.load_ann_path.value)
        if not file_path.is_file() or file_path.suffix != '.json': 
            self.status_label.value = "Select a valid .json file."
            return
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            self.saved_paths = {int(k): np.array(v) for k, v in data.items()}
            self.on_slice_change(None) 
            self.status_label.value = f"Annotations loaded from {file_path.name}"
        except Exception as e:
            self.status_label.value = f"Error loading annotations: {e}"

    def manual_align_trigger(self):
        is_stack = "Stack" in self.mode
        if is_stack:
            self.generate_lazy_aligned_stack()
        else:
            self._align_single_image()

    def _align_single_image(self):
        try:
            image_layer = self.viewer.layers['original_image']
            shapes_layer = self.viewer.layers['alignment_path']
            if not shapes_layer.data:
                self.status_label.value = "No path drawn."
                return
            
            aligned_image, p_min, p_max, p_diff, pen_stats = self.core_align_logic(image_layer.data, shapes_layer.data[-1])
            
            if aligned_image is not None:
                if 'aligned_image' in self.viewer.layers:
                    self.viewer.layers['aligned_image'].data = aligned_image
                else:
                    # --- THE FIX: Safely retrieve colormap to prevent silent AttributeError ---
                    try:
                        c_name = image_layer.colormap.name
                    except AttributeError:
                        c_name = 'gray'
                    self.viewer.add_image(aligned_image, name='aligned_image', colormap=c_name)
                
                self.single_path_y_diff = p_diff
                self.single_path_min_y = p_min
                self.single_path_max_y = p_max
                self.single_pen_stats = pen_stats
                
                self.status_label.value = f"Image aligned. Y range: [{p_min:.1f}-{p_max:.1f}]."
        except Exception as e:
            self.status_label.value = f"Alignment error: {e}"

    def generate_lazy_aligned_stack(self):
        try:
            image_data = self.viewer.layers['original_image'].data
            Z = image_data.shape[0]
            
            @delayed
            def lazy_align_slice(z_idx):
                img_2d = image_data[z_idx]
                path_2d = self.get_path_for_z(z_idx)
                if path_2d is None or len(path_2d) < 2:
                    return np.zeros_like(img_2d)
                aligned, _, _, _, _ = self.core_align_logic(img_2d, path_2d)
                return aligned if aligned is not None else np.zeros_like(img_2d)

            shape_2d = image_data.shape[1:]
            dtype = image_data.dtype
            
            lazy_slices = [lazy_align_slice(z) for z in range(Z)]
            dask_stack = da.stack([da.from_delayed(s, shape=shape_2d, dtype=dtype) for s in lazy_slices])
            
            if 'aligned_image' in self.viewer.layers:
                self.viewer.layers['aligned_image'].data = dask_stack
            else:
                self.viewer.add_image(dask_stack, name='aligned_image', colormap='gray')
                
            self.status_label.value = "Lazy Aligned Stack generated. Scroll to preview."
        except Exception as e:
            self.status_label.value = f"Error creating lazy stack: {e}"

    def core_align_logic(self, image_2d, path_data):
        H, W = image_2d.shape[:2]
        
        path_y_coords = path_data[:, 0]
        p_min, p_max = float(np.min(path_y_coords)), float(np.max(path_y_coords))
        p_diff = p_max - p_min
        
        sorted_indices = np.argsort(path_data[:, 1])
        px_sorted = path_data[sorted_indices, 1]
        py_sorted = path_data[sorted_indices, 0]
        
        unique_px, unique_indices = np.unique(px_sorted, return_index=True)
        unique_py = py_sorted[unique_indices]
        
        if unique_px.size < 2: return None, None, None, None, None
        
        interpolated_y_line = np.interp(np.arange(W), unique_px, unique_py)
        aligned_image = np.zeros_like(image_2d)
        
        y_lines_clipped = np.clip(np.round(interpolated_y_line), 0, H - 1)
        pen_depths_px = H - y_lines_clipped
        pen_stats = (float(np.min(pen_depths_px)), float(np.max(pen_depths_px)), float(np.median(pen_depths_px)))
        
        for x_col in range(W):
            y_line_at_x_clipped = int(y_lines_clipped[x_col])
            num_pixels_to_keep = H - y_line_at_x_clipped
            if num_pixels_to_keep > 0:
                if image_2d.ndim == 2:
                    aligned_image[0:num_pixels_to_keep, x_col] = image_2d[y_line_at_x_clipped:H, x_col]
                else:
                    aligned_image[0:num_pixels_to_keep, x_col, :] = image_2d[y_line_at_x_clipped:H, x_col, :]
                    
        return aligned_image, p_min, p_max, p_diff, pen_stats

    def clear_paths(self):
        if 'alignment_path' not in self.viewer.layers: return
        is_stack = "Stack" in self.mode
        
        if is_stack:
            msg_box = QMessageBox()
            msg_box.setIcon(QMessageBox.Warning)
            msg_box.setWindowTitle("Clear Alignment Paths")
            msg_box.setText("How would you like to clear the paths?")
            msg_box.setInformativeText("Clearing ALL slices will permanently delete your progress for this stack.")
            
            btn_current = msg_box.addButton("Clear Current Slice Only", QMessageBox.ActionRole)
            btn_all = msg_box.addButton("Clear ALL Slices", QMessageBox.DestructiveRole)
            btn_cancel = msg_box.addButton("Cancel", QMessageBox.RejectRole)
            
            msg_box.exec_()
            
            if msg_box.clickedButton() == btn_current:
                self.saved_paths.pop(self.current_z, None)
                self.viewer.layers['alignment_path'].data = []
                self.status_label.value = f"Path cleared for slice {self.current_z}."
                self.on_slice_change(None) 
            elif msg_box.clickedButton() == btn_all:
                self.saved_paths.clear()
                self.viewer.layers['alignment_path'].data = []
                self.status_label.value = "All alignment paths cleared for the entire stack."
        else:
            self.viewer.layers['alignment_path'].data = []
            self.single_path_y_diff = None
            self.single_path_min_y = None
            self.single_path_max_y = None
            self.status_label.value = "Alignment path cleared."

    # --- Depth & Thresholding Methods ---
    def start_depth_determination(self):
        if 'aligned_image' not in self.viewer.layers:
            self.status_label.value = "Align image first."
            return
            
        aligned_layer = self.viewer.layers['aligned_image']
        data_ndim = aligned_layer.data.ndim
        is_stack = "Stack" in self.mode
        
        if data_ndim >= 3 and is_stack:
            H, W = aligned_layer.data.shape[1:3]
            z_val = self.viewer.dims.current_step[0]
            y_init = H // 2
            line_data = np.array([[[z_val, y_init, 0], [z_val, y_init, W-1]]])
            shape_ndim = 3
        else:
            H, W = aligned_layer.data.shape[:2]
            y_init = H // 2
            line_data = np.array([[[y_init, 0], [y_init, W-1]]])
            shape_ndim = 2
            
        if 'depth_selection_line' in self.viewer.layers:
            self.viewer.layers.remove('depth_selection_line')
            
        self.viewer.add_shapes(data=line_data, shape_type='line', edge_color='lime', edge_width= int(H // 300), name='depth_selection_line', ndim=shape_ndim)
        self.depth_slider.max = H - 1
        self.depth_slider.value = y_init
        self.depth_slider.visible = True
        self.confirm_depth_button.visible = True
        self.determine_depth_button.enabled = False
        
    def _update_depth_line(self):
        if 'depth_selection_line' in self.viewer.layers and 'aligned_image' in self.viewer.layers:
            aligned_layer = self.viewer.layers['aligned_image']
            y_new = self.depth_slider.value
            is_stack = "Stack" in self.mode
            
            if aligned_layer.data.ndim >= 3 and is_stack:
                W = aligned_layer.data.shape[2]
                z_val = self.viewer.dims.current_step[0]
                self.viewer.layers['depth_selection_line'].data = [np.array([[z_val, y_new, 0], [z_val, y_new, W]])]
            else:
                W = aligned_layer.data.shape[1]
                self.viewer.layers['depth_selection_line'].data = [np.array([[y_new, 0], [y_new, W]])]

    def confirm_selected_depth(self):
        self.confirmed_y_depth = self.depth_slider.value
        if 'depth_selection_line' in self.viewer.layers:
            self.viewer.layers.remove('depth_selection_line')
        self.depth_slider.visible = False
        self.confirm_depth_button.visible = False
        self.determine_depth_button.enabled = True
        self.status_label.value = f"Custom depth Y = {self.confirmed_y_depth} confirmed."

    def calculate_auto_threshold(self):
        if 'aligned_image' not in self.viewer.layers: return
        data = self.viewer.layers['aligned_image'].data
        is_rgb = "(RGB)" in self.mode
        is_stack = "Stack" in self.mode
        
        try:
            if isinstance(data, da.Array) and is_stack:
                z_val = self.viewer.dims.current_step[0]
                slice_data = data[z_val].compute() 
            else:
                slice_data = data
                
            if np.issubdtype(slice_data.dtype, np.integer):
                slice_data = util.img_as_float(slice_data)
                
            if is_rgb:
                if slice_data.ndim < 3 or slice_data.shape[-1] < 3:
                    self.status_label.value = "ERROR: RGB mode selected, but image lacks 3 channels."
                    return
                val_R = float(np.clip(filters.threshold_otsu(slice_data[..., 0]), 0.0, 1.0))
                val_G = float(np.clip(filters.threshold_otsu(slice_data[..., 1]), 0.0, 1.0))
                val_B = float(np.clip(filters.threshold_otsu(slice_data[..., 2]), 0.0, 1.0))
                
                self.threshold_R.value = val_R
                self.threshold_G.value = val_G
                self.threshold_B.value = val_B
                self.status_label.value = f"Auto thresh: R={val_R:.3f}, G={val_G:.3f}, B={val_B:.3f}"
            else:
                if slice_data.ndim >= 3 and slice_data.shape[-1] in [3, 4]:
                    slice_data = color.rgb2gray(slice_data[..., :3])
                auto_val = float(np.clip(filters.threshold_otsu(slice_data), 0.0, 1.0))
                self.threshold_value_widget.value = auto_val
                self.status_label.value = f"Auto threshold: {auto_val:.4f} calculated."
                
            self._update_threshold_preview()
        except Exception as e:
            self.status_label.value = f"Error auto-thresholding: {e}"
            traceback.print_exc()

    def apply_manual_threshold(self):
        self._update_threshold_preview()
        is_rgb = "(RGB)" in self.mode
        if is_rgb and 'mask_red' in self.viewer.layers:
            self.status_label.value = "RGB Thresholds applied. Masks updated."
        elif not is_rgb and 'thresholded_mask' in self.viewer.layers:
            self.status_label.value = f"Threshold {self.threshold_value_widget.value:.4f} applied. Mask updated."
        else:
            self.status_label.value = "Cannot apply: Masks not found."

    def _update_threshold_preview(self):
        if 'aligned_image' not in self.viewer.layers: return
        data = self.viewer.layers['aligned_image'].data
        is_rgb = "(RGB)" in self.mode
        
        if is_rgb:
            ch_dim = 3 if "Stack" in self.mode else 2
            if data.ndim < ch_dim: return
            
            if 'aligned_image_gray' not in self.viewer.layers:
                if isinstance(data, da.Array):
                    gray_vis = data.mean(axis=-1)
                else:
                    gray_vis = color.rgb2gray(data[..., :3]) if data.shape[-1] >= 3 else data
                    
                gray_layer = self.viewer.add_image(gray_vis, name='aligned_image_gray', colormap='gray')
                try:
                    idx_aligned = self.viewer.layers.index('aligned_image')
                    idx_gray = self.viewer.layers.index('aligned_image_gray')
                    self.viewer.layers.move(idx_gray, idx_aligned + 1)
                except Exception:
                    pass
                
                if 'aligned_image' in self.viewer.layers:
                    self.viewer.layers['aligned_image'].visible = False

            r_data = data[..., 0] / 255.0 if data.dtype == np.uint8 else data[..., 0]
            g_data = data[..., 1] / 255.0 if data.dtype == np.uint8 else data[..., 1]
            b_data = data[..., 2] / 255.0 if data.dtype == np.uint8 else data[..., 2]
            
            mask_r = (r_data > self.threshold_R.value).astype(np.uint8)
            mask_g = (g_data > self.threshold_G.value).astype(np.uint8)
            mask_b = (b_data > self.threshold_B.value).astype(np.uint8)
            
            cmap_r = Colormap([[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0]])
            cmap_g = Colormap([[0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0]])
            cmap_b = Colormap([[0.0, 0.0, 0.0, 0.0], [0.0, 0.5, 1.0, 1.0]])
            
            channels = [
                ('mask_red', mask_r, 'custom_red', cmap_r), 
                ('mask_green', mask_g, 'custom_green', cmap_g), 
                ('mask_blue', mask_b, 'custom_blue', cmap_b) 
            ]
            
            for name, mask, cmap_name, cmap_obj in channels:
                try:
                    self.viewer.layers[name].data = mask
                except KeyError:
                    self.viewer.add_image(
                        mask, 
                        name=name, 
                        colormap=(cmap_name, cmap_obj),
                        contrast_limits=[0, 1],
                        blending='translucent',
                        opacity=0.6
                    )
        else:
            thresh = self.threshold_value_widget.value
            if data.dtype == np.uint8: gray_data = data / 255.0
            elif data.dtype == np.uint16: gray_data = data / 65535.0
            else: gray_data = data
                
            if gray_data.ndim > (3 if "Stack" in self.mode else 2):
                gray_data = gray_data.mean(axis=-1)
                
            mask_data = (gray_data > thresh).astype(np.uint8)
            cmap_y = Colormap([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 1.0]])
            
            try:
                self.viewer.layers['thresholded_mask'].data = mask_data
            except KeyError:
                self.viewer.add_image(
                    mask_data, 
                    name='thresholded_mask', 
                    colormap=('custom_yellow', cmap_y),
                    contrast_limits=[0, 1],
                    blending='translucent',
                    opacity=0.6
                )

    # --- Processing & Saving ---
    def process_and_save(self):
        if not self.last_loaded_directory: return
        self.status_label.value = "Processing data (this may take a moment)..."
        
        if "Single Image" in self.mode:
            self._process_single()
        else:
            self._process_stack()

    def _process_single(self):
        is_rgb = "(RGB)" in self.mode
        channels = [('Red', 'mask_red'), ('Green', 'mask_green'), ('Blue', 'mask_blue')] if is_rgb else [('Grayscale', 'thresholded_mask')]
        
        for _, layer_name in channels:
            if layer_name not in self.viewer.layers: 
                self.status_label.value = f"ERROR: '{layer_name}' not found. Apply threshold first."
                return
            
        self.status_label.value = "Processing and saving single image results..."
        try:
            # Scale calculation in CM
            pixel_size_cm = self.real_core_size_widget.value / self.core_width_px_widget.value
            
            # Dynamic Column Naming
            spi_mode = self.spi_mode_selector.value
            al_suffix = "_aL" if spi_mode == "SPI" else ""
            
            p_diff = getattr(self, 'single_path_y_diff', None)
            path_diff_scaled = p_diff * pixel_size_cm if p_diff is not None else np.nan
            
            pen_stats = getattr(self, 'single_pen_stats', None)
            if pen_stats:
                pen_min_sc, pen_max_sc, pen_med_sc = [p * pixel_size_cm for p in pen_stats]
            else:
                pen_min_sc = pen_max_sc = pen_med_sc = np.nan
                
            txt_path = self.last_loaded_directory / f"{self.last_loaded_stem}_Summary.txt"
            with open(txt_path, 'w') as f:
                f.write("Image Analysis Summary\n")
                f.write(f"Original File Stem: {self.last_loaded_stem}\n")
                f.write(f"SPI Mode: {spi_mode}\n")
                f.write(f"Processing Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("-" * 30 + "\n")
                f.write("Alignment Path Statistics:\n")
                p_min = getattr(self, 'single_path_min_y', None)
                p_max = getattr(self, 'single_path_max_y', None)
                f.write(f"  Path Min Y: {p_min:.2f} px\n" if p_min is not None else "  Path Min Y: Not available\n")
                f.write(f"  Path Max Y: {p_max:.2f} px\n" if p_max is not None else "  Path Max Y: Not available\n")
                f.write("-" * 30 + "\n")
                f.write("Scaling Factors:\n")
                f.write(f"  Real Core Size Input: {self.real_core_size_widget.value:.3f} cm\n")
                f.write(f"  Core Width Input:  {self.core_width_px_widget.value:.1f} px\n")
                f.write(f"  Pixel Size Calculated: {pixel_size_cm:.6f} cm/px\n")
                f.write("-" * 30 + "\n")
                f.write(f"Total Penetration Depth (Surface to Image Bottom):\n")
                f.write(f"  Min Penetration: {pen_min_sc:.4f} cm\n")
                f.write(f"  Max Penetration: {pen_max_sc:.4f} cm\n")
                f.write(f"  Median Penetration: {pen_med_sc:.4f} cm\n")
                f.write("=" * 30 + "\n\n")

            for ch_name, layer_name in channels:
                mask_data = self.viewer.layers[layer_name].data
                H_full, W = mask_data.shape
                
                suffix = f"_{ch_name}" if is_rgb else ""
                
                # 1. Save Mask Image
                mask_path = self.last_loaded_directory / f"{self.last_loaded_stem}_Mask{suffix}.png"
                io.imsave(mask_path, (mask_data * 255).astype(np.uint8), check_contrast=False)
                
                # 2. Math Calculations
                row_sums_full = np.sum(mask_data, axis=1)
                depths_full = np.arange(H_full)
                total_sum = np.sum(mask_data)
                rel_counts = (row_sums_full / total_sum) * 100 if total_sum > 0 else np.zeros_like(row_sums_full, dtype=float)
                
                # Area in cm2
                thresholded_area_cm2 = total_sum * (pixel_size_cm ** 2)
                
                eff_H = min(int(self.confirmed_y_depth), H_full - 1) + 1 if self.confirmed_y_depth is not None else H_full
                mask_roi = mask_data[:eff_H, :]
                
                v_dists = []
                if eff_H > 0 and mask_roi.shape[0] > 0:
                    for x in range(W):
                        col = mask_roi[:, x]
                        on_px = np.where(col == 1)[0]
                        if on_px.size > 0:
                            v_dists.append(np.max(on_px) - np.min(on_px) + 1)
                            
                mean_dist = np.mean(v_dists) if v_dists else np.nan
                min_dist = np.min(v_dists) if v_dists else np.nan
                median_dist = np.median(v_dists) if v_dists else np.nan
                max_dist = np.max(v_dists) if v_dists else np.nan
                
                mean_dist_scaled = mean_dist * pixel_size_cm if not np.isnan(mean_dist) else np.nan
                min_dist_scaled = min_dist * pixel_size_cm if not np.isnan(min_dist) else np.nan
                median_dist_scaled = median_dist * pixel_size_cm if not np.isnan(median_dist) else np.nan
                max_dist_scaled = max_dist * pixel_size_cm if not np.isnan(max_dist) else np.nan
                
                # 3. Save Profile CSV (Dynamic Names & Area)
                df = pd.DataFrame({
                    'SPI_Mode': spi_mode,
                    'Row': depths_full,
                    'Row_Sums': row_sums_full,
                    'Row_Sum_Relative_Count': rel_counts,
                    'Thresholded_Area_cm2': thresholded_area_cm2,
                    'Surface_Path_Difference_cm_SBR': path_diff_scaled,
                    f'Min_Depth_Distance_cm{al_suffix}': min_dist_scaled,
                    f'Mean_Depth_Distance_cm{al_suffix}': mean_dist_scaled,
                    f'Median_Depth_Distance_cm{al_suffix}': median_dist_scaled,
                    f'Max_Depth_Distance_cm{al_suffix}': max_dist_scaled,
                    'Total_Penetration_Min_cm': pen_min_sc,
                    'Total_Penetration_Max_cm': pen_max_sc,
                    'Total_Penetration_Median_cm': pen_med_sc,
                    'cm_per_Pixel': pixel_size_cm
                })
                csv_path = self.last_loaded_directory / f"{self.last_loaded_stem}_Profile{suffix}.csv"
                df.to_csv(csv_path, index=False, float_format='%.6f')
                
                # 4. Append to TXT
                with open(txt_path, 'a') as f:
                    depth_str = f"Up to Y={eff_H-1} (inclusive)" if self.confirmed_y_depth is not None else "Full Image"
                    f.write(f"--- Channel: {ch_name} ---\n")
                    f.write(f"  Thresholded Area: {thresholded_area_cm2:.6f} cm^2\n")
                    f.write(f"ROI Vertical Distances ({depth_str}):\n")
                    f.write(f"  Mean Vertical Distance: {mean_dist_scaled:.4f} cm\n")
                    f.write(f"  Median Vertical Distance: {median_dist_scaled:.4f} cm\n")
                    f.write(f"  Max Vertical Distance: {max_dist_scaled:.4f} cm\n\n")
                    
                # 5. Generate Plot
                plot_rows = depths_full
                plot_sums = row_sums_full
                color_map = {'Red': 'tomato', 'Green': 'mediumseagreen', 'Blue': 'cornflowerblue', 'Grayscale': 'dodgerblue'}
                
                plt.figure(figsize=(8, 5))
                plt.plot(plot_rows, plot_sums, color=color_map[ch_name], linewidth=2)
                
                if self.confirmed_y_depth is not None:
                    plt.axvline(x=self.confirmed_y_depth, color='gray', linestyle='--', label='ROI Boundary')
                    plt.legend()
                    
                plt.title(f"Row Sums Profile: {self.last_loaded_stem} ({ch_name})", fontsize=14, pad=10)
                plt.xlabel("Row (Depth in Pixels)", fontsize=12)
                plt.ylabel("Row Sum", fontsize=12)
                plt.grid(True, linestyle='--', alpha=0.6)
                plt.tight_layout()
                
                # --- NEW: Save as both PNG and SVG ---
                plot_path_png = self.last_loaded_directory / f"{self.last_loaded_stem}_ProfilePlot{suffix}.png"
                plot_path_svg = self.last_loaded_directory / f"{self.last_loaded_stem}_ProfilePlot{suffix}.svg"
                plt.savefig(plot_path_png, dpi=300) 
                plt.savefig(plot_path_svg, format='svg') # Vector format!
                plt.close() 
            
            self.status_label.value = f"Processed & saved to {self.last_loaded_directory.name}."
            
        except Exception as e:
            self.status_label.value = f"Error processing single image: {e}"
            traceback.print_exc()

    def _process_stack(self):
        stack_data = self.viewer.layers['original_image'].data
        total_z = stack_data.shape[0]
        all_results = []
        is_rgb = "(RGB)" in self.mode
        
        # Determine Mode and Suffix for dynamic column naming
        spi_mode = self.spi_mode_selector.value
        al_suffix = "_aL" if spi_mode == "SPI" else ""
        
        pixel_size_cm = self.real_core_size_widget.value / self.core_width_px_widget.value
        
        # Setup Folder for RowSums CSVs
        row_sums_dir = self.last_loaded_directory / f"{self.last_loaded_stem}_RowSums"
        row_sums_dir.mkdir(exist_ok=True)
        
        # Dictionary to store row sums data for the viridis plot
        stack_plot_data = {} 
        
        for z in range(total_z):
            img_2d = stack_data[z] 
            path_2d = self.get_path_for_z(z)
            
            if path_2d is None: continue
                
            aligned_2d, p_min, p_max, p_diff, pen_stats = self.core_align_logic(img_2d, path_2d)
            if aligned_2d is None: continue
            
            pen_min, pen_max, pen_med = pen_stats
            
            # Prepare channels to process
            if is_rgb:
                channels_to_process = [
                    ('Red', aligned_2d[..., 0], self.threshold_R.value),
                    ('Green', aligned_2d[..., 1], self.threshold_G.value),
                    ('Blue', aligned_2d[..., 2], self.threshold_B.value)
                ]
            else:
                gray = color.rgb2gray(util.img_as_float(aligned_2d[...,:3])) if aligned_2d.ndim==3 else util.img_as_float(aligned_2d)
                channels_to_process = [('Grayscale', gray, self.threshold_value_widget.value)]

            for ch_name, ch_data, thresh_val in channels_to_process:
                if ch_data.dtype == np.uint8: ch_float = ch_data / 255.0
                elif ch_data.dtype == np.uint16: ch_float = ch_data / 65535.0
                else: ch_float = ch_data
                    
                mask_2d = (ch_float > thresh_val).astype(np.uint8)
                
                suffix = f"_{ch_name}" if is_rgb else ""
                stem_z = f"{self.last_loaded_stem}_Z{z:03d}{suffix}"
                
                # Save Individual Mask
                mask_path = self.last_loaded_directory / f"{stem_z}_Mask.png"
                io.imsave(mask_path, (mask_2d * 255).astype(np.uint8), check_contrast=False)
                
                H, W = mask_2d.shape
                
                # Calculate RowSums & Area
                row_sums_full = np.sum(mask_2d, axis=1)
                depths_full = np.arange(H)
                total_sum = np.sum(mask_2d)
                thresholded_area_cm2 = total_sum * (pixel_size_cm ** 2)
                
                # Save Individual RowSums CSV in the subfolder
                df_rs = pd.DataFrame({'Row': depths_full, 'Row_Sums': row_sums_full})
                df_rs.to_csv(row_sums_dir / f"{stem_z}_RowSums.csv", index=False)
                
                # Store data for the Stack Plot
                stack_plot_data.setdefault(ch_name, []).append((z, row_sums_full))
                
                # Depth Calculations
                clamped_depth = min(int(self.confirmed_y_depth) if self.confirmed_y_depth else H-1, H-1)
                eff_H = clamped_depth + 1
                mask_roi = mask_2d[:eff_H, :]
                
                v_dists = []
                for x in range(W):
                    col = mask_roi[:, x]
                    on_px = np.where(col == 1)[0]
                    if on_px.size > 0:
                        v_dists.append(np.max(on_px) - np.min(on_px) + 1)
                
                mean_dist = np.mean(v_dists) if v_dists else np.nan
                median_dist = np.median(v_dists) if v_dists else np.nan
                min_dist = np.min(v_dists) if v_dists else np.nan
                max_dist = np.max(v_dists) if v_dists else np.nan
                
                all_results.append({
                    'Z_Slice': z,
                    'SPI_Mode': spi_mode,
                    'Channel': ch_name,
                    'Thresholded_Area_cm2': thresholded_area_cm2,
                    'Surface_Path_Diff_cm_SBR': p_diff * pixel_size_cm,
                    f'Min_Vertical_Dist_cm{al_suffix}': min_dist * pixel_size_cm,
                    f'Max_Vertical_Dist_cm{al_suffix}': max_dist * pixel_size_cm,
                    f'Mean_Vertical_Dist_cm{al_suffix}': mean_dist * pixel_size_cm,
                    f'Median_Vertical_Dist_cm{al_suffix}': median_dist * pixel_size_cm,
                    'Total_Penetration_Depth_Min_cm': pen_min * pixel_size_cm,
                    'Total_Penetration_Depth_Max_cm': pen_max * pixel_size_cm,
                    'Total_Penetration_Depth_Median_cm': pen_med * pixel_size_cm,
                    'cm_per_Pixel': pixel_size_cm
                })

        if all_results:
            # Output Master CSV
            df = pd.DataFrame(all_results)
            out_csv = self.last_loaded_directory / f"{self.last_loaded_stem}_Stack_Summary.csv"
            df.to_csv(out_csv, index=False, float_format='%.6f')
            
            # Generate Stack Plot (Colored by slice number using Viridis)
            for ch_name, data_list in stack_plot_data.items():
                plt.figure(figsize=(10, 6))
                cmap = plt.get_cmap('viridis')
                
                # Handle color normalization safely
                z_vals = [d[0] for d in data_list]
                z_min, z_max = min(z_vals), max(z_vals)
                if z_max == z_min: z_max = z_min + 1 # Prevent ZeroDivision
                
                for z, row_sums in data_list:
                    # --- NEW: Lowered alpha to 0.3 for a softer, better overlapping visual ---
                    plt.plot(row_sums, color=cmap((z - z_min) / (z_max - z_min)), alpha=0.3)
                
                plt.title(f"Stack Row Sums: {self.last_loaded_stem} ({ch_name})", fontsize=14, pad=10)
                plt.xlabel("Row (Depth in Pixels)", fontsize=12)
                plt.ylabel("Row Sum", fontsize=12)
                plt.grid(True, linestyle='--', alpha=0.4)
                
                # Add Colorbar
                sm = plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(vmin=z_min, vmax=z_max))
                sm.set_array([])
                plt.colorbar(sm, ax=plt.gca(), label='Image Number (Z-Slice)')
                
                plt.tight_layout()
                
                suffix = f"_{ch_name}" if is_rgb else ""
                
                # --- NEW: Save as both PNG and SVG ---
                plot_path_png = self.last_loaded_directory / f"{self.last_loaded_stem}_StackPlot{suffix}.png"
                plot_path_svg = self.last_loaded_directory / f"{self.last_loaded_stem}_StackPlot{suffix}.svg"
                
                plt.savefig(plot_path_png, dpi=300)
                plt.savefig(plot_path_svg, format='svg') # Vector format!
                plt.close()

            self.status_label.value = f"Stack processed. Saved to {out_csv.name}."

    def reset_viewer_state(self):
        layers_to_remove = ['aligned_image', 'aligned_image_gray', 'thresholded_mask', 'mask_red', 'mask_green', 'mask_blue', 'depth_selection_line', 'alignment_path', 'original_image']
        for layer in layers_to_remove:
            if layer in self.viewer.layers:
                self.viewer.layers.remove(layer)
        
        self.saved_paths = {}
        self.confirmed_y_depth = None
        self.single_path_y_diff = None
        self.single_path_min_y = None
        self.single_path_max_y = None
        
        self.depth_slider.visible = False
        self.confirm_depth_button.visible = False
        self.determine_depth_button.enabled = True
        self.status_label.value = "Viewer reset. Ready for next file."

def F_Analysis_widget(viewer: 'napari.viewer.Viewer' = None):
    if viewer is None:
        viewer = napari.current_viewer()
        
    app = ImageAnalysisApp(viewer)
    app.control_container._app_instance = app 
    return app.control_container
