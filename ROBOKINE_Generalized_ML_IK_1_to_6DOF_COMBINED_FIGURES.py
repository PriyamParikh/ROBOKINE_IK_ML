"""
ROBOKINE Generalized ML-Based Inverse Kinematics GUI
====================================================

Generalized 1-6 joint serial-robot ML-IK GUI with Revolute, Prismatic,
and Fixed joint support.

Primary evaluation metrics:
- Joint-wise MAE
- Joint-wise RMSE
- Joint-wise R²
- Cartesian FK verification error
- Continuous 3D workspace error map
- Predicted-vs-actual and residual plots
- Four-panel publication figure combining predicted-vs-actual, residual,
  workspace-error, and supplementary binned-matrix visualizations

The binned confusion-matrix-style plot is retained only as a supplementary
visualization because inverse kinematics is a continuous regression problem.

Install:
    python -m pip install numpy pandas matplotlib scikit-learn joblib

Run:
    python ROBOKINE_Generalized_ML_IK_1_to_6DOF_COMBINED_FIGURES.py
"""

from __future__ import annotations

import json
import math
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


AXES = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")
JOINT_TYPES = ("Revolute", "Prismatic", "Fixed")
MODELS = ("Random Forest", "KNN", "Neural Network")

# Publication-oriented graph styling. The user requested larger axis headings
# and distinct colours for the combined multi-panel figure.
AXIS_LABEL_SIZE = 13
Z_AXIS_LABEL_SIZE = 13
TITLE_SIZE = 14
TICK_LABEL_SIZE = 10
PANEL_LABEL_SIZE = 13
MODEL_COLOURS = {
    "Random Forest": "tab:blue",
    "KNN": "tab:orange",
    "Neural Network": "tab:green",
}
PREDICTED_ACTUAL_COLOUR = "tab:blue"
RESIDUAL_COLOUR = "tab:orange"
WORKSPACE_CMAP = "plasma"
CONFUSION_CMAP = "viridis"


def axis_vector(name: str) -> np.ndarray:
    mapping = {
        "+X": (1.0, 0.0, 0.0), "-X": (-1.0, 0.0, 0.0),
        "+Y": (0.0, 1.0, 0.0), "-Y": (0.0, -1.0, 0.0),
        "+Z": (0.0, 0.0, 1.0), "-Z": (0.0, 0.0, -1.0),
    }
    if name not in mapping:
        raise ValueError(f"Unsupported axis: {name}")
    return np.asarray(mapping[name], dtype=float)


def skew(v: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(v, dtype=float).reshape(3)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def rot_axis(name: str, angle_rad: float) -> np.ndarray:
    a = axis_vector(name)
    a = a / np.linalg.norm(a)
    K = skew(a)
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return c * np.eye(3) + (1.0 - c) * np.outer(a, a) + s * K


def tf(R: Optional[np.ndarray] = None, p: Optional[Sequence[float]] = None) -> np.ndarray:
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = np.asarray(R, dtype=float)
    if p is not None:
        T[:3, 3] = np.asarray(p, dtype=float)
    return T


def rpy_deg(R: np.ndarray) -> np.ndarray:
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-9
    if not singular:
        roll = math.atan2(R[2, 1], R[2, 2])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll = math.atan2(-R[1, 2], R[1, 1])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = 0.0
    return np.degrees([roll, pitch, yaw])


def rpy_to_R(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    r, p, y = np.radians([roll_deg, pitch_deg, yaw_deg])
    return rot_axis("+Z", y) @ rot_axis("+Y", p) @ rot_axis("+X", r)


def orientation_error_deg(R_true: np.ndarray, R_pred: np.ndarray) -> float:
    delta = R_true.T @ R_pred
    value = float(np.clip((np.trace(delta) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.degrees(np.arccos(value)))


@dataclass
class JointConfig:
    joint_type: str
    axis: str
    link: float
    home: float
    minimum: float
    maximum: float

    @property
    def active(self) -> bool:
        return self.joint_type != "Fixed"

    @property
    def unit(self) -> str:
        return "deg" if self.joint_type == "Revolute" else "mm" if self.joint_type == "Prismatic" else "-"


class RobokineMLIK:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("ROBOKINE | Generalized ML-IK | 1-6 Joint Mixed Robot")
        self.root.geometry("1880x980")
        self.root.minsize(1450, 820)

        self.count_var = tk.IntVar(value=4)
        self.orientation_var = tk.BooleanVar(value=True)

        default_types = ["Revolute", "Revolute", "Revolute", "Revolute", "Fixed", "Fixed"]
        default_axes = ["+Z", "+Y", "+Y", "+X", "+Z", "+Z"]
        default_links = [51.96, 236.82, 30.0, 280.15, 30.0, 0.0]
        default_min = [-180.0, -120.0, -150.0, -180.0, 0.0, 0.0]
        default_max = [180.0, 120.0, 150.0, 180.0, 0.0, 0.0]

        self.type_vars = [tk.StringVar(value=v) for v in default_types]
        self.axis_vars = [tk.StringVar(value=v) for v in default_axes]
        self.link_vars = [tk.DoubleVar(value=v) for v in default_links]
        self.home_vars = [tk.DoubleVar(value=0.0) for _ in range(6)]
        self.min_vars = [tk.DoubleVar(value=v) for v in default_min]
        self.max_vars = [tk.DoubleVar(value=v) for v in default_max]

        self.samples_var = tk.IntVar(value=20000)
        self.test_var = tk.DoubleVar(value=20.0)
        self.seed_var = tk.IntVar(value=42)
        self.joint_noise_var = tk.DoubleVar(value=0.0)
        self.xyz_noise_var = tk.DoubleVar(value=0.0)
        self.rpy_noise_var = tk.DoubleVar(value=0.0)

        self.rf_trees_var = tk.IntVar(value=180)
        self.knn_var = tk.IntVar(value=5)
        self.nn_layers_var = tk.StringVar(value="128,128")
        self.nn_iter_var = tk.IntVar(value=800)
        self.success_tol_var = tk.DoubleVar(value=5.0)

        self.graph_model_var = tk.StringVar(value="Neural Network")
        self.graph_joint_var = tk.StringVar(value="J1")
        self.bin_size_var = tk.DoubleVar(value=10.0)

        self.tx = tk.DoubleVar(value=220.0)
        self.ty = tk.DoubleVar(value=50.0)
        self.tz = tk.DoubleVar(value=260.0)
        self.troll = tk.DoubleVar(value=0.0)
        self.tpitch = tk.DoubleVar(value=0.0)
        self.tyaw = tk.DoubleVar(value=0.0)
        self.predict_model_var = tk.StringVar(value="Neural Network")

        self.dataset: Optional[pd.DataFrame] = None
        self.signature: Optional[str] = None
        self.feature_cols: List[str] = []
        self.target_cols: List[str] = []
        self.active_indices: List[int] = []
        self.X_train = self.X_test = self.y_train = self.y_test = None
        self.models: Dict[str, Any] = {}
        self.preds: Dict[str, np.ndarray] = {}
        self.metrics: Dict[str, Dict[str, Any]] = {}
        self.cart_errors: Dict[str, np.ndarray] = {}
        self.ori_errors: Dict[str, np.ndarray] = {}
        self.last_q: Optional[np.ndarray] = None

        self._build_gui()
        self._rebuild_joint_rows()
        self._update_joint_selector()
        self._draw_robot(None)

    # ---------------------------- GUI helpers ----------------------------

    def _scroll_panel(self, parent: tk.Widget, width: int) -> Tuple[ttk.Frame, ttk.Frame]:
        outer = ttk.Frame(parent, padding=4)
        canvas = tk.Canvas(outer, width=width, highlightthickness=0)
        bar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=bar.set)
        bar.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        inner = ttk.Frame(canvas, padding=6)
        win = canvas.create_window((0, 0), window=inner, anchor="nw")

        def cfg(_e=None):
            canvas.configure(scrollregion=canvas.bbox("all"))
            canvas.itemconfig(win, width=canvas.winfo_width())

        inner.bind("<Configure>", cfg)
        canvas.bind("<Configure>", cfg)
        canvas.bind("<Enter>", lambda _e: canvas.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120), "units")))
        canvas.bind("<Leave>", lambda _e: canvas.unbind_all("<MouseWheel>"))
        return outer, inner

    def _entry(self, parent: tk.Widget, label: str, variable: tk.Variable) -> None:
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text=label, width=34).pack(side=tk.LEFT)
        ttk.Entry(row, textvariable=variable, width=16).pack(side=tk.RIGHT)

    def _build_gui(self) -> None:
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)

        left_outer, self.left = self._scroll_panel(self.root, 535)
        left_outer.grid(row=0, column=0, sticky="nsw")
        center = ttk.Frame(self.root, padding=6)
        center.grid(row=0, column=1, sticky="nsew")
        center.rowconfigure(0, weight=1)
        center.columnconfigure(0, weight=1)
        right_outer, self.right = self._scroll_panel(self.root, 590)
        right_outer.grid(row=0, column=2, sticky="nse")

        ttk.Label(self.left, text="ROBOKINE ML-Based Inverse Kinematics", font=("Arial", 16, "bold")).pack()
        ttk.Label(self.left, text="Generalized mixed-joint serial robot | 1-6 joints", font=("Arial", 10, "bold")).pack(pady=(0, 6))

        robot = ttk.LabelFrame(self.left, text="1. Robot Configuration", padding=8)
        robot.pack(fill=tk.X, pady=5)
        row = ttk.Frame(robot); row.pack(fill=tk.X)
        ttk.Label(row, text="Number of serial-chain joints", width=31).pack(side=tk.LEFT)
        cb = ttk.Combobox(row, textvariable=self.count_var, values=list(range(1, 7)), state="readonly", width=10)
        cb.pack(side=tk.RIGHT)
        cb.bind("<<ComboboxSelected>>", lambda _e: self._configuration_changed())
        ttk.Checkbutton(robot, text="Use Roll, Pitch and Yaw as input features", variable=self.orientation_var, command=self._feature_changed).pack(anchor="w", pady=3)
        self.dof_label = ttk.Label(robot, text="Active DOF: 4")
        self.dof_label.pack(anchor="w")

        joint_box = ttk.LabelFrame(self.left, text="2. Joint Definitions", padding=6)
        joint_box.pack(fill=tk.X, pady=5)
        self.joint_rows = ttk.Frame(joint_box)
        self.joint_rows.pack(fill=tk.X)

        presets = ttk.LabelFrame(self.left, text="3. Presets", padding=8)
        presets.pack(fill=tk.X, pady=5)
        ttk.Button(presets, text="4-Joint R-R-R-R | Z-Y-Y-X", command=lambda: self._preset(4, ["Revolute"]*4, ["+Z", "+Y", "+Y", "+X"])).pack(fill=tk.X, pady=2)
        ttk.Button(presets, text="4-Joint R-R-R-P | Z-Y-Y-X", command=lambda: self._preset(4, ["Revolute", "Revolute", "Revolute", "Prismatic"], ["+Z", "+Y", "+Y", "+X"])).pack(fill=tk.X, pady=2)
        ttk.Button(presets, text="5-Joint P-R-R-R-R | Z-Z-Y-Y-X", command=lambda: self._preset(5, ["Prismatic", "Revolute", "Revolute", "Revolute", "Revolute"], ["+Z", "+Z", "+Y", "+Y", "+X"])).pack(fill=tk.X, pady=2)
        ttk.Button(presets, text="6-Joint R-R-R-R-R-R | Z-Y-Y-X-Y-X", command=lambda: self._preset(6, ["Revolute"]*6, ["+Z", "+Y", "+Y", "+X", "+Y", "+X"])).pack(fill=tk.X, pady=2)

        data = ttk.LabelFrame(self.left, text="4. Dataset Generation", padding=8)
        data.pack(fill=tk.X, pady=5)
        self._entry(data, "Number of FK samples", self.samples_var)
        self._entry(data, "Test set (%)", self.test_var)
        self._entry(data, "Random seed", self.seed_var)
        ttk.Label(data, text="Optional synthetic anomaly augmentation", font=("Arial", 9, "bold")).pack(anchor="w", pady=(6, 2))
        self._entry(data, "Joint-label noise SD", self.joint_noise_var)
        self._entry(data, "Position noise SD (mm)", self.xyz_noise_var)
        self._entry(data, "Orientation noise SD (deg)", self.rpy_noise_var)
        ttk.Button(data, text="Generate FK Dataset", command=self.generate_dataset).pack(fill=tk.X, pady=2)
        ttk.Button(data, text="Save Dataset CSV", command=self.save_dataset).pack(fill=tk.X, pady=2)
        ttk.Button(data, text="Load Dataset CSV", command=self.load_dataset).pack(fill=tk.X, pady=2)

        model = ttk.LabelFrame(self.left, text="5. Model Training", padding=8)
        model.pack(fill=tk.X, pady=5)
        self._entry(model, "Random Forest trees", self.rf_trees_var)
        self._entry(model, "KNN neighbours", self.knn_var)
        self._entry(model, "Neural Network layers", self.nn_layers_var)
        self._entry(model, "Neural Network iterations", self.nn_iter_var)
        self._entry(model, "Success tolerance (mm)", self.success_tol_var)
        ttk.Button(model, text="Train and Evaluate All Models", command=self.train_models).pack(fill=tk.X, pady=3)
        ttk.Button(model, text="Save Model Package", command=self.save_models).pack(fill=tk.X, pady=2)
        ttk.Button(model, text="Load Model Package", command=self.load_models).pack(fill=tk.X, pady=2)

        export = ttk.LabelFrame(self.left, text="6. Export Results", padding=8)
        export.pack(fill=tk.X, pady=5)
        ttk.Button(export, text="Export Model Summary CSV", command=self.export_summary).pack(fill=tk.X, pady=2)
        ttk.Button(export, text="Export Joint Metrics CSV", command=self.export_joint_metrics).pack(fill=tk.X, pady=2)
        ttk.Button(export, text="Export Test Predictions CSV", command=self.export_predictions).pack(fill=tk.X, pady=2)
        ttk.Button(export, text="Export Workspace Error CSV", command=self.export_workspace_errors).pack(fill=tk.X, pady=2)

        self.fig = plt.Figure(figsize=(8.4, 7.7), dpi=100)
        self.ax = self.fig.add_subplot(111, projection="3d")
        self.canvas = FigureCanvasTkAgg(self.fig, master=center)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        tb_frame = ttk.Frame(center); tb_frame.grid(row=1, column=0, sticky="ew")
        NavigationToolbar2Tk(self.canvas, tb_frame).update()

        ttk.Label(self.right, text="Regression Evaluation", font=("Arial", 15, "bold")).pack(pady=4)
        graphs = ttk.LabelFrame(self.right, text="Primary Regression Graphs", padding=8)
        graphs.pack(fill=tk.X, pady=5)
        ttk.Label(graphs, text="Model").pack(anchor="w")
        ttk.Combobox(graphs, textvariable=self.graph_model_var, values=MODELS, state="readonly").pack(fill=tk.X, pady=2)
        ttk.Label(graphs, text="Joint").pack(anchor="w")
        self.joint_combo = ttk.Combobox(graphs, textvariable=self.graph_joint_var, state="readonly")
        self.joint_combo.pack(fill=tk.X, pady=2)
        ttk.Button(
            graphs,
            text="Combined Publication Figure: Actual + Residual + Workspace + Matrix",
            command=self.graph_combined_publication,
        ).pack(fill=tk.X, pady=3)
        ttk.Button(graphs, text="Predicted vs Actual", command=self.graph_predicted_actual).pack(fill=tk.X, pady=2)
        ttk.Button(graphs, text="Residual Plots", command=self.graph_residuals).pack(fill=tk.X, pady=2)
        ttk.Button(graphs, text="MAE / RMSE / R² Comparison", command=self.graph_joint_metrics).pack(fill=tk.X, pady=2)
        ttk.Button(graphs, text="Cartesian Error Histogram", command=self.graph_histogram).pack(fill=tk.X, pady=2)
        ttk.Button(graphs, text="Cartesian Error CDF", command=self.graph_cdf).pack(fill=tk.X, pady=2)
        ttk.Button(graphs, text="Continuous 3D Workspace Error Map", command=self.graph_workspace_error).pack(fill=tk.X, pady=2)

        supp = ttk.LabelFrame(self.right, text="Supplementary Visualization Only", padding=8)
        supp.pack(fill=tk.X, pady=5)
        self._entry(supp, "Bin size", self.bin_size_var)
        ttk.Button(supp, text="Binned Confusion-Matrix-Style Plot", command=self.graph_binned_matrix).pack(fill=tk.X, pady=2)
        ttk.Label(supp, text="Not a primary regression metric. Report MAE, RMSE, R² and FK error.", wraplength=500).pack(anchor="w", pady=3)

        target = ttk.LabelFrame(self.right, text="Real-Time Target-to-Joint Prediction", padding=8)
        target.pack(fill=tk.X, pady=5)
        self._entry(target, "Target X (mm)", self.tx); self._entry(target, "Target Y (mm)", self.ty); self._entry(target, "Target Z (mm)", self.tz)
        self._entry(target, "Target Roll (deg)", self.troll); self._entry(target, "Target Pitch (deg)", self.tpitch); self._entry(target, "Target Yaw (deg)", self.tyaw)
        ttk.Combobox(target, textvariable=self.predict_model_var, values=MODELS, state="readonly").pack(fill=tk.X, pady=2)
        ttk.Button(target, text="Predict IK and Verify with FK", command=self.predict_target).pack(fill=tk.X, pady=3)
        ttk.Button(target, text="Use Random Testing Target", command=self.random_test_target).pack(fill=tk.X, pady=2)
        ttk.Button(target, text="Save Current Robot View", command=self.save_robot_view).pack(fill=tk.X, pady=2)

        summary = ttk.LabelFrame(self.right, text="Model Summary", padding=6)
        summary.pack(fill=tk.X, pady=5)
        cols = ("model", "mae", "rmse", "r2", "xyz", "p95", "success")
        self.tree = ttk.Treeview(summary, columns=cols, show="headings", height=5)
        heads = ["Model", "Mean MAE", "Mean RMSE", "Mean R²", "Mean XYZ", "P95 XYZ", "Success %"]
        widths = [105, 75, 82, 70, 82, 80, 72]
        for c, h, w in zip(cols, heads, widths):
            self.tree.heading(c, text=h); self.tree.column(c, width=w, anchor="center")
        self.tree.pack(fill=tk.X)

        out = ttk.LabelFrame(self.right, text="Numerical Output", padding=6)
        out.pack(fill=tk.BOTH, expand=True, pady=5)
        self.output = tk.Text(out, height=28, width=72, font=("Consolas", 9))
        self.output.pack(fill=tk.BOTH, expand=True)

    def _rebuild_joint_rows(self) -> None:
        for child in self.joint_rows.winfo_children(): child.destroy()
        headers = ["Joint", "Type", "Axis", "Link", "Home", "Min", "Max"]
        widths = [6, 12, 8, 9, 9, 9, 9]
        for c, (h, w) in enumerate(zip(headers, widths)):
            ttk.Label(self.joint_rows, text=h, width=w, font=("Arial", 8, "bold")).grid(row=0, column=c, padx=1)
        for i in range(self.count_var.get()):
            ttk.Label(self.joint_rows, text=f"J{i+1}", width=6).grid(row=i+1, column=0, padx=1, pady=3)
            cb = ttk.Combobox(self.joint_rows, textvariable=self.type_vars[i], values=JOINT_TYPES, state="readonly", width=11)
            cb.grid(row=i+1, column=1, padx=1, pady=3)
            cb.bind("<<ComboboxSelected>>", lambda _e, idx=i: self._joint_type_changed(idx))
            ttk.Combobox(self.joint_rows, textvariable=self.axis_vars[i], values=AXES, state="readonly", width=7).grid(row=i+1, column=2, padx=1)
            ttk.Entry(self.joint_rows, textvariable=self.link_vars[i], width=9).grid(row=i+1, column=3, padx=1)
            ttk.Entry(self.joint_rows, textvariable=self.home_vars[i], width=9).grid(row=i+1, column=4, padx=1)
            ttk.Entry(self.joint_rows, textvariable=self.min_vars[i], width=9).grid(row=i+1, column=5, padx=1)
            ttk.Entry(self.joint_rows, textvariable=self.max_vars[i], width=9).grid(row=i+1, column=6, padx=1)
        self._update_dof_label()

    def _configuration_changed(self) -> None:
        self._rebuild_joint_rows(); self._update_joint_selector(); self._invalidate(); self._draw_robot(None)

    def _feature_changed(self) -> None:
        self._invalidate()
        if not self.orientation_var.get() and self._active_dof() > 3:
            messagebox.showwarning("IK ambiguity", "Position-only ML-IK with more than 3 active DOF may be redundant. Orientation features are recommended.")

    def _joint_type_changed(self, i: int) -> None:
        typ = self.type_vars[i].get()
        if typ == "Fixed": self.min_vars[i].set(self.home_vars[i].get()); self.max_vars[i].set(self.home_vars[i].get())
        elif typ == "Prismatic" and self.min_vars[i].get() == self.max_vars[i].get(): self.min_vars[i].set(0.0); self.max_vars[i].set(150.0)
        elif typ == "Revolute" and self.min_vars[i].get() == self.max_vars[i].get(): self.min_vars[i].set(-180.0); self.max_vars[i].set(180.0)
        self._update_dof_label(); self._update_joint_selector(); self._invalidate(); self._draw_robot(None)

    def _preset(self, count: int, types: List[str], axes: List[str]) -> None:
        self.count_var.set(count)
        for i in range(6):
            if i < count:
                self.type_vars[i].set(types[i]); self.axis_vars[i].set(axes[i]); self.home_vars[i].set(0.0)
                if types[i] == "Prismatic": self.min_vars[i].set(0.0); self.max_vars[i].set(150.0)
                elif types[i] == "Revolute": self.min_vars[i].set(-180.0); self.max_vars[i].set(180.0)
                else: self.min_vars[i].set(0.0); self.max_vars[i].set(0.0)
            else:
                self.type_vars[i].set("Fixed"); self.axis_vars[i].set("+Z"); self.link_vars[i].set(0.0); self.home_vars[i].set(0.0); self.min_vars[i].set(0.0); self.max_vars[i].set(0.0)
        self._configuration_changed()

    def _active_dof(self) -> int:
        return sum(self.type_vars[i].get() != "Fixed" for i in range(self.count_var.get()))

    def _update_dof_label(self) -> None:
        self.dof_label.configure(text=f"Active DOF: {self._active_dof()}")

    def _update_joint_selector(self) -> None:
        joints = [f"J{i+1}" for i in range(self.count_var.get()) if self.type_vars[i].get() != "Fixed"] or ["J1"]
        self.joint_combo.configure(values=joints)
        if self.graph_joint_var.get() not in joints: self.graph_joint_var.set(joints[0])

    def _invalidate(self) -> None:
        self.dataset = None; self.signature = None; self.models.clear(); self.preds.clear(); self.metrics.clear(); self.cart_errors.clear(); self.ori_errors.clear(); self._refresh_tree()

    # -------------------------- kinematics --------------------------

    def configs(self) -> List[JointConfig]:
        out = []
        for i in range(self.count_var.get()):
            c = JointConfig(self.type_vars[i].get(), self.axis_vars[i].get(), float(self.link_vars[i].get()), float(self.home_vars[i].get()), float(self.min_vars[i].get()), float(self.max_vars[i].get()))
            if c.active and c.minimum >= c.maximum: raise ValueError(f"J{i+1}: minimum must be less than maximum")
            if c.link < 0: raise ValueError(f"J{i+1}: link length cannot be negative")
            out.append(c)
        if not any(c.active for c in out): raise ValueError("At least one active joint is required")
        return out

    def config_signature(self) -> str:
        return json.dumps({"orientation": self.orientation_var.get(), "joints": [c.__dict__ for c in self.configs()]}, sort_keys=True)

    def active_idx(self, configs: List[JointConfig]) -> List[int]:
        return [i for i, c in enumerate(configs) if c.active]

    def full_q(self, active_values: Sequence[float], configs: List[JointConfig]) -> np.ndarray:
        q = np.array([c.home for c in configs], dtype=float)
        idx = self.active_idx(configs)
        if len(active_values) != len(idx): raise ValueError("Active joint vector length mismatch")
        for i, v in zip(idx, active_values): q[i] = float(v)
        return q

    def fk(self, q: Sequence[float], configs: Optional[List[JointConfig]] = None) -> Tuple[List[np.ndarray], np.ndarray]:
        configs = configs or self.configs()
        if len(q) != len(configs): raise ValueError("Full joint vector length mismatch")
        T = np.eye(4); frames = [T.copy()]
        for qi, c in zip(q, configs):
            if c.joint_type == "Revolute": T = T @ tf(R=rot_axis(c.axis, math.radians(float(qi))))
            elif c.joint_type == "Prismatic": T = T @ tf(p=axis_vector(c.axis) * float(qi))
            T = T @ tf(p=[c.link, 0.0, 0.0])
            frames.append(T.copy())
        return frames, T

    def task_features(self, q: Sequence[float], configs: List[JointConfig]) -> np.ndarray:
        _, T = self.fk(q, configs)
        xyz = T[:3, 3]
        return np.concatenate([xyz, rpy_deg(T[:3, :3])]) if self.orientation_var.get() else xyz.copy()

    # -------------------------- data and models --------------------------

    def generate_dataset(self) -> None:
        try:
            configs = self.configs(); n = int(self.samples_var.get())
            if n < 500: raise ValueError("Use at least 500 samples")
            rng = np.random.default_rng(int(self.seed_var.get())); active = self.active_idx(configs)
            Q = np.column_stack([rng.uniform(configs[i].minimum, configs[i].maximum, size=n) for i in active])
            Q_fk = Q.copy()
            if self.joint_noise_var.get() > 0: Q_fk += rng.normal(0.0, self.joint_noise_var.get(), size=Q.shape)
            X = np.array([self.task_features(self.full_q(row, configs), configs) for row in Q_fk])
            if self.xyz_noise_var.get() > 0: X[:, :3] += rng.normal(0.0, self.xyz_noise_var.get(), size=(n, 3))
            if self.orientation_var.get() and self.rpy_noise_var.get() > 0: X[:, 3:6] += rng.normal(0.0, self.rpy_noise_var.get(), size=(n, 3))
            self.feature_cols = ["X", "Y", "Z"] + (["Roll", "Pitch", "Yaw"] if self.orientation_var.get() else [])
            self.target_cols = [f"J{i+1}" for i in active]; self.active_indices = active
            data = {name: X[:, j] for j, name in enumerate(self.feature_cols)}
            data.update({name: Q[:, j] for j, name in enumerate(self.target_cols)})
            self.dataset = pd.DataFrame(data); self.signature = self.config_signature()
            self.models.clear(); self.preds.clear(); self.metrics.clear(); self.cart_errors.clear(); self.ori_errors.clear(); self._refresh_tree()
            self.output.delete("1.0", tk.END); self.output.insert(tk.END, f"DATASET GENERATED\n{'='*72}\nSamples: {n}\nActive DOF: {len(active)}\nFeatures: {self.feature_cols}\nTargets: {self.target_cols}\n\n{self.dataset.head().to_string(index=False)}")
            self._draw_workspace(X[:, :3])
        except Exception as e: messagebox.showerror("Dataset error", str(e))

    def save_dataset(self) -> None:
        if self.dataset is None: messagebox.showwarning("No dataset", "Generate or load a dataset first"); return
        p = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if p: self.dataset.to_csv(p, index=False); messagebox.showinfo("Saved", f"Dataset saved:\n{p}")

    def load_dataset(self) -> None:
        try:
            configs = self.configs(); active = self.active_idx(configs)
            fcols = ["X", "Y", "Z"] + (["Roll", "Pitch", "Yaw"] if self.orientation_var.get() else [])
            tcols = [f"J{i+1}" for i in active]
            p = filedialog.askopenfilename(filetypes=[("CSV", "*.csv"), ("All", "*.*")])
            if not p: return
            df = pd.read_csv(p); missing = [c for c in fcols+tcols if c not in df.columns]
            if missing: raise ValueError(f"Missing columns: {missing}")
            self.dataset = df[fcols+tcols].copy(); self.feature_cols=fcols; self.target_cols=tcols; self.active_indices=active; self.signature=self.config_signature()
            self.output.delete("1.0", tk.END); self.output.insert(tk.END, f"DATASET LOADED\n{'='*72}\nSamples: {len(df)}\n\n{df.head().to_string(index=False)}")
            self._draw_workspace(df[["X", "Y", "Z"]].to_numpy())
        except Exception as e: messagebox.showerror("Load error", str(e))

    def create_models(self) -> Dict[str, Any]:
        layers = tuple(int(x.strip()) for x in self.nn_layers_var.get().split(",") if x.strip())
        if not layers: layers=(128,128)
        return {
            "Random Forest": RandomForestRegressor(n_estimators=max(20, self.rf_trees_var.get()), random_state=self.seed_var.get(), n_jobs=-1),
            "KNN": Pipeline([("scale", StandardScaler()), ("knn", KNeighborsRegressor(n_neighbors=max(1, self.knn_var.get()), weights="distance", n_jobs=-1))]),
            "Neural Network": Pipeline([("scale", StandardScaler()), ("mlp", MLPRegressor(hidden_layer_sizes=layers, max_iter=max(100, self.nn_iter_var.get()), early_stopping=True, validation_fraction=0.1, n_iter_no_change=30, random_state=self.seed_var.get()))]),
        }

    def train_models(self) -> None:
        try:
            if self.dataset is None: raise ValueError("Generate or load a dataset first")
            if self.signature != self.config_signature(): raise ValueError("Robot configuration changed. Regenerate the dataset")
            X = self.dataset[self.feature_cols].to_numpy(float); y = self.dataset[self.target_cols].to_numpy(float)
            test = min(max(self.test_var.get()/100.0, 0.05), 0.50)
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(X, y, test_size=test, random_state=self.seed_var.get())
            self.models=self.create_models(); self.preds.clear(); self.metrics.clear(); self.cart_errors.clear(); self.ori_errors.clear(); configs=self.configs()
            self.output.delete("1.0", tk.END); self.output.insert(tk.END, "TRAINING MODELS...\n"); self.output.update_idletasks()
            for name, model in self.models.items():
                t0=time.perf_counter(); model.fit(self.X_train, self.y_train); train_time=time.perf_counter()-t0
                t0=time.perf_counter(); pred=np.asarray(model.predict(self.X_test), float); latency=(time.perf_counter()-t0)*1000/max(1,len(self.X_test))
                for col, idx in enumerate(self.active_indices): pred[:, col]=np.clip(pred[:, col], configs[idx].minimum, configs[idx].maximum)
                self.preds[name]=pred
                mae=mean_absolute_error(self.y_test,pred,multioutput="raw_values")
                rmse=np.sqrt(mean_squared_error(self.y_test,pred,multioutput="raw_values"))
                r2=np.asarray(r2_score(self.y_test,pred,multioutput="raw_values"),float)
                cart, ori=self.verify_errors(self.X_test,pred,configs); self.cart_errors[name]=cart; self.ori_errors[name]=ori
                tol=max(0.0,self.success_tol_var.get())
                self.metrics[name]={
                    "train_s":train_time,"latency_ms":latency,"mae":mae,"rmse":rmse,"r2":r2,
                    "mean_mae":float(np.mean(mae)),"mean_rmse":float(np.mean(rmse)),"mean_r2":float(np.mean(r2)),
                    "mean_cart":float(np.mean(cart)),"median_cart":float(np.median(cart)),"p95_cart":float(np.percentile(cart,95)),"max_cart":float(np.max(cart)),
                    "success":float(np.mean(cart<=tol)*100),"mean_ori":float(np.mean(ori)) if len(ori) else np.nan,"p95_ori":float(np.percentile(ori,95)) if len(ori) else np.nan,
                }
            self._refresh_tree(); self._print_metrics(); messagebox.showinfo("Complete", "All three regression models were trained and evaluated")
        except Exception as e: messagebox.showerror("Training error", str(e))

    def verify_errors(self, X: np.ndarray, pred: np.ndarray, configs: List[JointConfig]) -> Tuple[np.ndarray,np.ndarray]:
        cart=np.zeros(len(pred)); ori=[]
        for i,row in enumerate(pred):
            _,T=self.fk(self.full_q(row,configs),configs); cart[i]=np.linalg.norm(X[i,:3]-T[:3,3])
            if self.orientation_var.get(): ori.append(orientation_error_deg(rpy_to_R(*X[i,3:6]),T[:3,:3]))
        return cart,np.asarray(ori,float)

    def _print_metrics(self) -> None:
        self.output.delete("1.0",tk.END); self.output.insert(tk.END,f"REGRESSION PERFORMANCE\n{'='*78}\nFeatures: {self.feature_cols}\nOutputs: {self.target_cols}\n\n")
        configs=self.configs()
        for name in MODELS:
            if name not in self.metrics: continue
            m=self.metrics[name]; self.output.insert(tk.END,f"{name}\n{'-'*78}\nTraining time: {m['train_s']:.4f} s\nPrediction latency: {m['latency_ms']:.6f} ms/sample\n")
            for col,idx in enumerate(self.active_indices):
                c=configs[idx]; self.output.insert(tk.END,f"J{idx+1} ({c.joint_type},{c.unit}): MAE={m['mae'][col]:.5f}, RMSE={m['rmse'][col]:.5f}, R²={m['r2'][col]:.6f}\n")
            self.output.insert(tk.END,f"Mean Cartesian error: {m['mean_cart']:.5f} mm\nMedian Cartesian error: {m['median_cart']:.5f} mm\nP95 Cartesian error: {m['p95_cart']:.5f} mm\nMaximum Cartesian error: {m['max_cart']:.5f} mm\nSuccess rate: {m['success']:.3f}%\n")
            if self.orientation_var.get(): self.output.insert(tk.END,f"Mean orientation error: {m['mean_ori']:.5f} deg\nP95 orientation error: {m['p95_ori']:.5f} deg\n")
            self.output.insert(tk.END,"\n")

    def _refresh_tree(self) -> None:
        for item in self.tree.get_children(): self.tree.delete(item)
        for name in MODELS:
            if name in self.metrics:
                m=self.metrics[name]; self.tree.insert("",tk.END,values=(name,f"{m['mean_mae']:.3f}",f"{m['mean_rmse']:.3f}",f"{m['mean_r2']:.4f}",f"{m['mean_cart']:.3f}",f"{m['p95_cart']:.3f}",f"{m['success']:.2f}"))

    # -------------------------- graph helpers --------------------------

    def require_results(self, model: Optional[str]=None) -> str:
        if not self.models:
            raise ValueError("Train the models or load a saved model package first")
        if self.X_test is None or self.y_test is None or not self.preds:
            raise ValueError(
                "The loaded model is available for real-time IK prediction, but this "
                "package does not contain testing data and saved evaluation predictions. "
                "Retrain once with the JOBLIB-FIXED version and save a new .joblib package "
                "to restore graphs without retraining."
            )
        name=model or self.graph_model_var.get()
        if name not in self.preds:
            raise ValueError(f"No saved evaluation results are available for {name}")
        return name

    def show_figure(self, title: str, fig: plt.Figure) -> None:
        win=tk.Toplevel(self.root); win.title(title); win.geometry("1250x850")
        canvas=FigureCanvasTkAgg(fig,master=win); canvas.draw(); canvas.get_tk_widget().pack(fill=tk.BOTH,expand=True)
        toolbar=ttk.Frame(win); toolbar.pack(fill=tk.X); NavigationToolbar2Tk(canvas,toolbar).update()
        def save():
            p=filedialog.asksaveasfilename(defaultextension=".png",filetypes=[("PNG","*.png"),("PDF","*.pdf")])
            if p: fig.savefig(p,dpi=250,bbox_inches="tight"); messagebox.showinfo("Saved",f"Graph saved:\n{p}")
        ttk.Button(win,text="Download Graph",command=save).pack(anchor="e",padx=8,pady=5)

    def _selected_binned_matrix(self, model_name: str, joint_name: str):
        """Return binned-matrix data for a selected model and active joint.

        The matrix is provided only as a supplementary visualization because
        inverse kinematics is evaluated as continuous multi-output regression.
        """
        if joint_name not in self.target_cols:
            raise ValueError("Select a valid active joint")
        col = self.target_cols.index(joint_name)
        true_values = self.y_test[:, col]
        predicted_values = self.preds[model_name][:, col]
        size = float(self.bin_size_var.get())
        if size <= 0:
            raise ValueError("Bin size must be positive")

        low = math.floor(min(true_values.min(), predicted_values.min()) / size) * size
        high = math.ceil(max(true_values.max(), predicted_values.max()) / size) * size
        bins = np.arange(low, high + size, size)
        if len(bins) < 3:
            bins = np.linspace(low, high, 6)

        true_bins = np.clip(np.digitize(true_values, bins) - 1, 0, len(bins) - 2)
        predicted_bins = np.clip(np.digitize(predicted_values, bins) - 1, 0, len(bins) - 2)
        matrix = np.zeros((len(bins) - 1, len(bins) - 1), dtype=int)
        for true_bin, predicted_bin in zip(true_bins, predicted_bins):
            matrix[true_bin, predicted_bin] += 1

        labels = [f"{bins[i]:.0f}-{bins[i + 1]:.0f}" for i in range(len(bins) - 1)]
        return col, true_values, predicted_values, matrix, labels

    @staticmethod
    def _style_2d_axis(ax, xlabel: str, ylabel: str, title: str) -> None:
        """Apply consistent, publication-oriented font sizing."""
        ax.set_xlabel(xlabel, fontsize=AXIS_LABEL_SIZE, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=AXIS_LABEL_SIZE, fontweight="bold")
        ax.set_title(title, fontsize=TITLE_SIZE, fontweight="bold")
        ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
        ax.grid(True, alpha=0.35)

    def graph_combined_publication(self) -> None:
        """Create one paper-ready figure containing four complementary plots.

        Panels:
            (a) Predicted versus actual values for the selected joint.
            (b) Continuous residuals for the selected joint.
            (c) Continuous 3D Cartesian workspace-error map.
            (d) Supplementary binned confusion-matrix-style visualization.

        The selected model and selected joint are controlled by the existing
        comboboxes in the Regression Evaluation panel.
        """
        try:
            model_name = self.require_results()
            joint_name = self.graph_joint_var.get()
            col, true_values, predicted_values, matrix, labels = self._selected_binned_matrix(
                model_name, joint_name
            )
            residuals = true_values - predicted_values
            configs = self.configs()
            joint_index = self.active_indices[col]
            joint_cfg = configs[joint_index]
            model_colour = MODEL_COLOURS.get(model_name, PREDICTED_ACTUAL_COLOUR)

            fig = plt.Figure(figsize=(15.5, 11.5), dpi=110)
            grid = fig.add_gridspec(2, 2, wspace=0.28, hspace=0.30)

            # (a) Predicted versus actual
            ax_actual = fig.add_subplot(grid[0, 0])
            ax_actual.scatter(
                true_values,
                predicted_values,
                s=14,
                alpha=0.42,
                color=model_colour,
                edgecolors="none",
                label=model_name,
            )
            lower = min(float(true_values.min()), float(predicted_values.min()))
            upper = max(float(true_values.max()), float(predicted_values.max()))
            ax_actual.plot(
                [lower, upper],
                [lower, upper],
                linestyle="--",
                linewidth=1.8,
                color="black",
                label="Ideal prediction",
            )
            self._style_2d_axis(
                ax_actual,
                f"Actual {joint_name} ({joint_cfg.unit})",
                f"Predicted {joint_name} ({joint_cfg.unit})",
                f"(a) Predicted vs actual | R² = {self.metrics[model_name]['r2'][col]:.5f}",
            )
            ax_actual.legend(fontsize=10, loc="best")

            # (b) Residual analysis
            ax_residual = fig.add_subplot(grid[0, 1])
            ax_residual.scatter(
                true_values,
                residuals,
                s=14,
                alpha=0.42,
                color=RESIDUAL_COLOUR,
                edgecolors="none",
            )
            ax_residual.axhline(0.0, linestyle="--", linewidth=1.8, color="black")
            self._style_2d_axis(
                ax_residual,
                f"Actual {joint_name} ({joint_cfg.unit})",
                f"Residual: actual - predicted ({joint_cfg.unit})",
                (
                    f"(b) Residual analysis | "
                    f"MAE = {self.metrics[model_name]['mae'][col]:.4f}, "
                    f"RMSE = {self.metrics[model_name]['rmse'][col]:.4f}"
                ),
            )

            # (c) Continuous workspace error map
            points = self.X_test[:, :3]
            errors = self.cart_errors[model_name]
            maximum_points = min(len(points), 6000)
            if len(points) > maximum_points:
                selected = np.random.default_rng(123).choice(
                    len(points), maximum_points, replace=False
                )
                points = points[selected]
                errors = errors[selected]

            ax_workspace = fig.add_subplot(grid[1, 0], projection="3d")
            workspace_scatter = ax_workspace.scatter(
                points[:, 0],
                points[:, 1],
                points[:, 2],
                c=errors,
                cmap=WORKSPACE_CMAP,
                s=10,
                alpha=0.78,
            )
            workspace_colourbar = fig.colorbar(
                workspace_scatter,
                ax=ax_workspace,
                shrink=0.72,
                pad=0.10,
            )
            workspace_colourbar.set_label(
                "Cartesian FK verification error (mm)",
                fontsize=AXIS_LABEL_SIZE,
                fontweight="bold",
            )
            workspace_colourbar.ax.tick_params(labelsize=TICK_LABEL_SIZE)
            ax_workspace.set_xlabel("X position (mm)", fontsize=AXIS_LABEL_SIZE, fontweight="bold", labelpad=10)
            ax_workspace.set_ylabel("Y position (mm)", fontsize=AXIS_LABEL_SIZE, fontweight="bold", labelpad=10)
            ax_workspace.set_zlabel("Z position (mm)", fontsize=Z_AXIS_LABEL_SIZE, fontweight="bold", labelpad=8)
            ax_workspace.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
            ax_workspace.set_title(
                (
                    f"(c) Continuous workspace error map\n"
                    f"Mean = {errors.mean():.3f} mm | "
                    f"P95 = {np.percentile(errors, 95):.3f} mm | "
                    f"Max = {errors.max():.3f} mm"
                ),
                fontsize=TITLE_SIZE,
                fontweight="bold",
                pad=16,
            )
            ax_workspace.grid(True, alpha=0.35)
            ax_workspace.view_init(elev=25, azim=45)

            # (d) Supplementary binned matrix
            ax_matrix = fig.add_subplot(grid[1, 1])
            matrix_image = ax_matrix.imshow(
                matrix,
                interpolation="nearest",
                aspect="auto",
                cmap=CONFUSION_CMAP,
            )
            matrix_colourbar = fig.colorbar(matrix_image, ax=ax_matrix, shrink=0.82)
            matrix_colourbar.set_label(
                "Number of testing samples",
                fontsize=AXIS_LABEL_SIZE,
                fontweight="bold",
            )
            matrix_colourbar.ax.tick_params(labelsize=TICK_LABEL_SIZE)

            step = max(1, len(labels) // 10)
            ticks = np.arange(0, len(labels), step)
            ax_matrix.set_xticks(ticks)
            ax_matrix.set_yticks(ticks)
            ax_matrix.set_xticklabels(
                [labels[i] for i in ticks],
                rotation=45,
                ha="right",
                fontsize=TICK_LABEL_SIZE,
            )
            ax_matrix.set_yticklabels(
                [labels[i] for i in ticks],
                fontsize=TICK_LABEL_SIZE,
            )
            ax_matrix.set_xlabel(
                f"Predicted {joint_name} bin ({joint_cfg.unit})",
                fontsize=AXIS_LABEL_SIZE,
                fontweight="bold",
            )
            ax_matrix.set_ylabel(
                f"True {joint_name} bin ({joint_cfg.unit})",
                fontsize=AXIS_LABEL_SIZE,
                fontweight="bold",
            )
            ax_matrix.set_title(
                "(d) Supplementary binned matrix",
                fontsize=TITLE_SIZE,
                fontweight="bold",
            )

            # Annotate cells only when the matrix is compact enough to remain legible.
            if matrix.shape[0] <= 10 and matrix.shape[1] <= 10:
                threshold = matrix.max() * 0.50 if matrix.size else 0.0
                for row_index in range(matrix.shape[0]):
                    for column_index in range(matrix.shape[1]):
                        value = int(matrix[row_index, column_index])
                        ax_matrix.text(
                            column_index,
                            row_index,
                            str(value),
                            ha="center",
                            va="center",
                            fontsize=8,
                            color="black" if value > threshold else "white",
                        )

            fig.suptitle(
                (
                    f"Combined ML-IK Regression Evaluation | {model_name} | "
                    f"{joint_name} ({joint_cfg.joint_type})"
                ),
                fontsize=17,
                fontweight="bold",
                y=0.985,
            )
            fig.text(
                0.5,
                0.008,
                (
                    "MAE, RMSE, R² and continuous Cartesian FK error are the primary "
                    "regression measures; panel (d) is supplementary only."
                ),
                ha="center",
                fontsize=10,
                style="italic",
            )
            fig.subplots_adjust(top=0.92, bottom=0.07, left=0.07, right=0.95)
            self.show_figure(
                f"Combined Publication Figure | {model_name} | {joint_name}",
                fig,
            )
        except Exception as e:
            messagebox.showerror("Graph error", str(e))

    def graph_predicted_actual(self) -> None:
        try:
            name = self.require_results()
            pred = self.preds[name]
            n = pred.shape[1]
            rows = math.ceil(n / 2)
            fig = plt.Figure(figsize=(12, max(4.5, rows * 4.2)), dpi=100)
            configs = self.configs()
            point_colour = MODEL_COLOURS.get(name, PREDICTED_ACTUAL_COLOUR)
            for col in range(n):
                ax = fig.add_subplot(rows, 2, col + 1)
                true = self.y_test[:, col]
                predicted = pred[:, col]
                ax.scatter(true, predicted, s=10, alpha=0.38, color=point_colour, edgecolors="none")
                low = min(true.min(), predicted.min())
                high = max(true.max(), predicted.max())
                ax.plot([low, high], [low, high], "--", lw=1.6, color="black")
                idx = self.active_indices[col]
                cfg = configs[idx]
                self._style_2d_axis(
                    ax,
                    f"Actual J{idx + 1} ({cfg.unit})",
                    f"Predicted J{idx + 1} ({cfg.unit})",
                    f"J{idx + 1} {cfg.joint_type} | R²={self.metrics[name]['r2'][col]:.5f}",
                )
            fig.suptitle(f"Predicted vs Actual | {name}", fontsize=16, fontweight="bold")
            fig.tight_layout(rect=[0, 0, 1, .96])
            self.show_figure(f"Predicted vs Actual | {name}", fig)
        except Exception as e:
            messagebox.showerror("Graph error", str(e))

    def graph_residuals(self) -> None:
        try:
            name = self.require_results()
            pred = self.preds[name]
            residuals = self.y_test - pred
            n = pred.shape[1]
            rows = math.ceil(n / 2)
            fig = plt.Figure(figsize=(12, max(4.5, rows * 4.2)), dpi=100)
            configs = self.configs()
            for col in range(n):
                ax = fig.add_subplot(rows, 2, col + 1)
                idx = self.active_indices[col]
                cfg = configs[idx]
                ax.scatter(
                    self.y_test[:, col],
                    residuals[:, col],
                    s=10,
                    alpha=0.38,
                    color=RESIDUAL_COLOUR,
                    edgecolors="none",
                )
                ax.axhline(0, ls="--", lw=1.6, color="black")
                self._style_2d_axis(
                    ax,
                    f"Actual J{idx + 1} ({cfg.unit})",
                    f"Residual: actual - predicted ({cfg.unit})",
                    f"J{idx + 1} residuals",
                )
            fig.suptitle(f"Residual Analysis | {name}", fontsize=16, fontweight="bold")
            fig.tight_layout(rect=[0, 0, 1, .96])
            self.show_figure(f"Residuals | {name}", fig)
        except Exception as e:
            messagebox.showerror("Graph error", str(e))

    def graph_joint_metrics(self) -> None:
        try:
            self.require_results()
            labels = [f"J{i + 1}" for i in self.active_indices]
            x = np.arange(len(labels))
            width = .24
            fig = plt.Figure(figsize=(13, 9), dpi=100)
            axes = [fig.add_subplot(311), fig.add_subplot(312), fig.add_subplot(313)]
            for model_index, name in enumerate(MODELS):
                if name not in self.metrics:
                    continue
                offset = (model_index - 1) * width
                metric = self.metrics[name]
                colour = MODEL_COLOURS.get(name)
                axes[0].bar(x + offset, metric['mae'], width, label=name, color=colour)
                axes[1].bar(x + offset, metric['rmse'], width, label=name, color=colour)
                axes[2].bar(x + offset, metric['r2'], width, label=name, color=colour)
            for ax, title, ylabel in zip(
                axes,
                ["Joint-wise MAE", "Joint-wise RMSE", "Joint-wise R²"],
                ["MAE", "RMSE", "R²"],
            ):
                ax.set_title(title, fontsize=TITLE_SIZE, fontweight="bold")
                ax.set_ylabel(ylabel, fontsize=AXIS_LABEL_SIZE, fontweight="bold")
                ax.set_xlabel("Active joint", fontsize=AXIS_LABEL_SIZE, fontweight="bold")
                ax.set_xticks(x)
                ax.set_xticklabels(labels, fontsize=TICK_LABEL_SIZE)
                ax.tick_params(axis="y", labelsize=TICK_LABEL_SIZE)
                ax.grid(True, axis="y", alpha=.35)
                ax.legend(fontsize=9)
            fig.tight_layout()
            self.show_figure("Regression Metric Comparison", fig)
        except Exception as e:
            messagebox.showerror("Graph error", str(e))

    def graph_histogram(self) -> None:
        try:
            self.require_results()
            fig = plt.Figure(figsize=(10, 6), dpi=100)
            ax = fig.add_subplot(111)
            for name in MODELS:
                if name in self.cart_errors:
                    ax.hist(
                        self.cart_errors[name],
                        bins=50,
                        alpha=.45,
                        label=name,
                        color=MODEL_COLOURS.get(name),
                    )
            self._style_2d_axis(
                ax,
                "Cartesian FK verification error (mm)",
                "Frequency",
                "Cartesian FK Verification Error Distribution",
            )
            ax.legend(fontsize=10)
            fig.tight_layout()
            self.show_figure("Cartesian Error Histogram", fig)
        except Exception as e:
            messagebox.showerror("Graph error", str(e))

    def graph_cdf(self) -> None:
        try:
            self.require_results()
            fig = plt.Figure(figsize=(10, 6), dpi=100)
            ax = fig.add_subplot(111)
            for name in MODELS:
                if name in self.cart_errors:
                    errors = np.sort(self.cart_errors[name])
                    ax.plot(
                        errors,
                        np.arange(1, len(errors) + 1) / len(errors),
                        lw=2.2,
                        label=name,
                        color=MODEL_COLOURS.get(name),
                    )
            ax.axvline(
                self.success_tol_var.get(),
                ls="--",
                lw=1.6,
                color="black",
                label="Success tolerance",
            )
            self._style_2d_axis(
                ax,
                "Cartesian FK verification error (mm)",
                "Cumulative probability",
                "CDF of Cartesian FK Verification Error",
            )
            ax.set_ylim(0, 1)
            ax.legend(fontsize=10)
            fig.tight_layout()
            self.show_figure("Cartesian Error CDF", fig)
        except Exception as e:
            messagebox.showerror("Graph error", str(e))

    def graph_workspace_error(self) -> None:
        try:
            name = self.require_results()
            points = self.X_test[:, :3]
            errors = self.cart_errors[name]
            maximum_points = min(len(points), 6000)
            if len(points) > maximum_points:
                selected = np.random.default_rng(123).choice(
                    len(points), maximum_points, replace=False
                )
                points = points[selected]
                errors = errors[selected]
            fig = plt.Figure(figsize=(11, 8), dpi=100)
            ax = fig.add_subplot(111, projection="3d")
            scatter = ax.scatter(
                points[:, 0],
                points[:, 1],
                points[:, 2],
                c=errors,
                cmap=WORKSPACE_CMAP,
                s=9,
                alpha=.75,
            )
            colourbar = fig.colorbar(scatter, ax=ax, shrink=.72, pad=.10)
            colourbar.set_label(
                "Cartesian FK verification error (mm)",
                fontsize=AXIS_LABEL_SIZE,
                fontweight="bold",
            )
            colourbar.ax.tick_params(labelsize=TICK_LABEL_SIZE)
            ax.set_xlabel("X position (mm)", fontsize=AXIS_LABEL_SIZE, fontweight="bold", labelpad=10)
            ax.set_ylabel("Y position (mm)", fontsize=AXIS_LABEL_SIZE, fontweight="bold", labelpad=10)
            ax.set_zlabel("Z position (mm)", fontsize=Z_AXIS_LABEL_SIZE, fontweight="bold", labelpad=8)
            ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
            ax.set_title(
                (
                    f"Continuous Workspace Error Map | {name}\n"
                    f"Mean={errors.mean():.3f} mm | "
                    f"P95={np.percentile(errors, 95):.3f} mm | "
                    f"Max={errors.max():.3f} mm"
                ),
                fontsize=TITLE_SIZE,
                fontweight="bold",
                pad=16,
            )
            ax.grid(True, alpha=.35)
            fig.tight_layout()
            self.show_figure(f"Workspace Error | {name}", fig)
        except Exception as e:
            messagebox.showerror("Graph error", str(e))

    def graph_binned_matrix(self) -> None:
        try:
            name = self.require_results()
            joint = self.graph_joint_var.get()
            _, _, _, matrix, labels = self._selected_binned_matrix(name, joint)
            col = self.target_cols.index(joint)
            configs = self.configs()
            joint_index = self.active_indices[col]
            joint_cfg = configs[joint_index]

            fig = plt.Figure(figsize=(10, 8), dpi=100)
            ax = fig.add_subplot(111)
            image = ax.imshow(matrix, aspect="auto", cmap=CONFUSION_CMAP)
            colourbar = fig.colorbar(image, ax=ax)
            colourbar.set_label("Number of testing samples", fontsize=AXIS_LABEL_SIZE, fontweight="bold")
            colourbar.ax.tick_params(labelsize=TICK_LABEL_SIZE)
            step = max(1, len(labels) // 12)
            ticks = np.arange(0, len(labels), step)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.set_xticklabels(
                [labels[i] for i in ticks],
                rotation=45,
                ha="right",
                fontsize=TICK_LABEL_SIZE,
            )
            ax.set_yticklabels([labels[i] for i in ticks], fontsize=TICK_LABEL_SIZE)
            ax.set_xlabel(
                f"Predicted {joint} bin ({joint_cfg.unit})",
                fontsize=AXIS_LABEL_SIZE,
                fontweight="bold",
            )
            ax.set_ylabel(
                f"True {joint} bin ({joint_cfg.unit})",
                fontsize=AXIS_LABEL_SIZE,
                fontweight="bold",
            )
            ax.set_title(
                f"Supplementary Binned Matrix | {name} | {joint}\nNot a primary regression metric",
                fontsize=TITLE_SIZE,
                fontweight="bold",
            )
            if matrix.shape[0] <= 10 and matrix.shape[1] <= 10:
                threshold = matrix.max() * .50 if matrix.size else 0.0
                for row_index in range(matrix.shape[0]):
                    for column_index in range(matrix.shape[1]):
                        value = int(matrix[row_index, column_index])
                        ax.text(
                            column_index,
                            row_index,
                            str(value),
                            ha="center",
                            va="center",
                            fontsize=8,
                            color="black" if value > threshold else "white",
                        )
            fig.tight_layout()
            self.show_figure("Supplementary Binned Matrix", fig)
        except Exception as e:
            messagebox.showerror("Graph error", str(e))

    # -------------------------- prediction and plotting --------------------------

    def predict_target(self) -> None:
        try:
            if not self.models: raise ValueError("Train or load models first")
            name=self.predict_model_var.get(); features=[self.tx.get(),self.ty.get(),self.tz.get()]
            if self.orientation_var.get(): features += [self.troll.get(),self.tpitch.get(),self.tyaw.get()]
            active=np.asarray(self.models[name].predict(np.asarray([features],float))[0],float); configs=self.configs()
            for col,idx in enumerate(self.active_indices): active[col]=np.clip(active[col],configs[idx].minimum,configs[idx].maximum)
            q=self.full_q(active,configs); _,T=self.fk(q,configs); xyz=T[:3,3]; target=np.asarray(features[:3]); err=np.linalg.norm(target-xyz); self.last_q=q; self._draw_robot(q)
            self.output.delete("1.0",tk.END); self.output.insert(tk.END,f"ML-IK PREDICTION\n{'='*72}\nModel: {name}\nTarget XYZ: {target}\n\n")
            for col,idx in enumerate(self.active_indices): self.output.insert(tk.END,f"J{idx+1}: {active[col]:.6f} {configs[idx].unit} ({configs[idx].joint_type}, {configs[idx].axis})\n")
            self.output.insert(tk.END,f"\nPredicted XYZ: {xyz}\nCartesian error: {err:.6f} mm\n")
            if self.orientation_var.get(): self.output.insert(tk.END,f"Orientation error: {orientation_error_deg(rpy_to_R(*features[3:6]),T[:3,:3]):.6f} deg\n")
        except Exception as e: messagebox.showerror("Prediction error",str(e))

    def random_test_target(self) -> None:
        if self.X_test is None:
            messagebox.showwarning(
                "No saved testing data",
                "Real-time prediction can still be used by entering a target manually. "
                "A random testing target is available only when the .joblib package "
                "contains the saved testing subset."
            )
            return
        row=self.X_test[np.random.default_rng().integers(0,len(self.X_test))]; self.tx.set(round(float(row[0]),5)); self.ty.set(round(float(row[1]),5)); self.tz.set(round(float(row[2]),5))
        if self.orientation_var.get(): self.troll.set(round(float(row[3]),5)); self.tpitch.set(round(float(row[4]),5)); self.tyaw.set(round(float(row[5]),5))

    def _draw_robot(self, q: Optional[np.ndarray]) -> None:
        self.ax.clear()
        try: configs=self.configs()
        except Exception: configs=[]
        limit=max(200.0,sum(c.link for c in configs)+sum(max(abs(c.minimum),abs(c.maximum)) for c in configs if c.joint_type=="Prismatic"))*0.75 if configs else 300.0
        target=np.array([self.tx.get(),self.ty.get(),self.tz.get()]); self.ax.scatter(*target,marker="*",s=180,label="Target")
        if q is not None and configs:
            frames,_=self.fk(q,configs); pts=np.array([T[:3,3] for T in frames]); self.ax.plot(pts[:,0],pts[:,1],pts[:,2],marker="o",lw=4,label="Predicted robot pose")
            for i,p in enumerate(pts): self.ax.text(*p,"Base" if i==0 else "End Effector" if i==len(pts)-1 else f"J{i}",fontsize=8)
        a=max(50.0,limit*.25); self.ax.quiver(0,0,0,a,0,0,arrow_length_ratio=.12); self.ax.quiver(0,0,0,0,a,0,arrow_length_ratio=.12); self.ax.quiver(0,0,0,0,0,a,arrow_length_ratio=.12); self.ax.text(a,0,0,"X0"); self.ax.text(0,a,0,"Y0"); self.ax.text(0,0,a,"Z0")
        self.ax.set_xlim(-limit,limit); self.ax.set_ylim(-limit,limit); self.ax.set_zlim(-limit,limit); self.ax.set_xlabel("X (mm)", fontsize=AXIS_LABEL_SIZE, fontweight="bold"); self.ax.set_ylabel("Y (mm)", fontsize=AXIS_LABEL_SIZE, fontweight="bold"); self.ax.set_zlabel("Z (mm)", fontsize=Z_AXIS_LABEL_SIZE, fontweight="bold"); self.ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE); self.ax.set_title("Generalized ML-IK Verification", fontsize=TITLE_SIZE, fontweight="bold"); self.ax.grid(True); self.ax.legend(fontsize=8); self.ax.view_init(elev=25,azim=45); self.fig.tight_layout(); self.canvas.draw_idle()

    def _draw_workspace(self, pts: np.ndarray) -> None:
        self.ax.clear(); n=min(len(pts),5000)
        if len(pts)>n: pts=pts[np.random.default_rng(101).choice(len(pts),n,replace=False)]
        self.ax.scatter(pts[:,0],pts[:,1],pts[:,2],s=5,alpha=.35,label="FK samples"); lim=max(100.0,float(np.max(np.abs(pts)))*1.1); self.ax.set_xlim(-lim,lim); self.ax.set_ylim(-lim,lim); self.ax.set_zlim(-lim,lim); self.ax.set_xlabel("X (mm)", fontsize=AXIS_LABEL_SIZE, fontweight="bold"); self.ax.set_ylabel("Y (mm)", fontsize=AXIS_LABEL_SIZE, fontweight="bold"); self.ax.set_zlabel("Z (mm)", fontsize=Z_AXIS_LABEL_SIZE, fontweight="bold"); self.ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE); self.ax.set_title("FK-Generated Workspace", fontsize=TITLE_SIZE, fontweight="bold"); self.ax.grid(True); self.ax.legend(); self.ax.view_init(elev=25,azim=45); self.fig.tight_layout(); self.canvas.draw_idle()

    def save_robot_view(self) -> None:
        p=filedialog.asksaveasfilename(defaultextension=".png",filetypes=[("PNG","*.png")])
        if p: self.fig.savefig(p,dpi=250,bbox_inches="tight"); messagebox.showinfo("Saved",f"Robot view saved:\n{p}")

    # -------------------------- persistence and export --------------------------

    def save_models(self) -> None:
        if not self.models:
            messagebox.showwarning("No models", "Train models first")
            return
        p=filedialog.asksaveasfilename(defaultextension=".joblib",filetypes=[("Joblib","*.joblib")])
        if p:
            # Version 2 packages store both the trained estimators and the complete
            # held-out evaluation state. This allows regression graphs, error maps,
            # random test targets, and prediction exports to work after reloading.
            evaluation = {
                "X_test": self.X_test,
                "y_test": self.y_test,
                "preds": self.preds,
                "cart_errors": self.cart_errors,
                "ori_errors": self.ori_errors,
            }
            payload={
                "package_version":"2.0",
                "models":self.models,
                "metrics":self.metrics,
                "features":self.feature_cols,
                "targets":self.target_cols,
                "active":self.active_indices,
                "orientation":self.orientation_var.get(),
                "config":[c.__dict__ for c in self.configs()],
                "evaluation":evaluation,
                "success_tolerance_mm":float(self.success_tol_var.get()),
            }
            joblib.dump(payload,p,compress=3)
            has_evaluation = (
                self.X_test is not None and self.y_test is not None and bool(self.preds)
            )
            status = "Models and full evaluation results" if has_evaluation else "Models only"
            messagebox.showinfo("Saved",f"{status} saved:\n{p}")

    def load_models(self) -> None:
        try:
            p=filedialog.askopenfilename(filetypes=[("Joblib","*.joblib"),("All","*.*")])
            if not p:
                return

            payload=joblib.load(p)
            if not isinstance(payload,dict) or "models" not in payload or "config" not in payload:
                raise ValueError("The selected file is not a valid ROBOKINE ML-IK model package")

            cfg=payload["config"]
            self.count_var.set(min(6,len(cfg)))
            for i,c in enumerate(cfg[:6]):
                self.type_vars[i].set(c["joint_type"])
                self.axis_vars[i].set(c["axis"])
                self.link_vars[i].set(c["link"])
                self.home_vars[i].set(c["home"])
                self.min_vars[i].set(c["minimum"])
                self.max_vars[i].set(c["maximum"])

            self.orientation_var.set(payload.get("orientation",True))
            self._rebuild_joint_rows()

            self.models=payload["models"]
            self.metrics=payload.get("metrics",{})
            self.feature_cols=list(payload.get("features",[]))
            self.target_cols=list(payload.get("targets",[]))
            self.active_indices=list(payload.get("active",[]))
            self.signature=self.config_signature()
            self.X_train=None
            self.y_train=None

            if "success_tolerance_mm" in payload:
                self.success_tol_var.set(float(payload["success_tolerance_mm"]))

            evaluation=payload.get("evaluation",{}) or {}
            self.X_test=evaluation.get("X_test")
            self.y_test=evaluation.get("y_test")
            self.preds={
                name:np.asarray(values,float)
                for name,values in (evaluation.get("preds",{}) or {}).items()
            }
            self.cart_errors={
                name:np.asarray(values,float)
                for name,values in (evaluation.get("cart_errors",{}) or {}).items()
            }
            self.ori_errors={
                name:np.asarray(values,float)
                for name,values in (evaluation.get("ori_errors",{}) or {}).items()
            }
            if self.X_test is not None:
                self.X_test=np.asarray(self.X_test,float)
            if self.y_test is not None:
                self.y_test=np.asarray(self.y_test,float)

            self._update_joint_selector()
            self._refresh_tree()
            self._draw_robot(None)

            full_evaluation_loaded=(
                self.X_test is not None
                and self.y_test is not None
                and bool(self.preds)
                and bool(self.cart_errors)
            )

            self.output.delete("1.0",tk.END)
            self.output.insert(tk.END,"MODEL PACKAGE LOADED\n"+"="*72+"\n")
            self.output.insert(tk.END,f"Path: {p}\n")
            self.output.insert(tk.END,f"Package version: {payload.get('package_version','legacy')}\n")
            self.output.insert(tk.END,f"Models: {', '.join(self.models.keys())}\n")
            self.output.insert(tk.END,f"Features: {self.feature_cols}\n")
            self.output.insert(tk.END,f"Outputs: {self.target_cols}\n\n")

            if full_evaluation_loaded:
                self.output.insert(
                    tk.END,
                    "Full evaluation state restored. Predicted-vs-actual plots, residual "
                    "plots, Cartesian error graphs, workspace error maps, random testing "
                    "targets, and CSV exports are available without retraining.\n"
                )
                messagebox.showinfo(
                    "Model package loaded",
                    "Trained models and saved evaluation results were restored successfully."
                )
            else:
                self.output.insert(
                    tk.END,
                    "Legacy prediction-only package loaded. Real-time target-to-joint "
                    "prediction is available. This older package did not store testing "
                    "data or predictions, so evaluation graphs cannot be reconstructed. "
                    "Retrain once in this fixed version and save a new package.\n"
                )
                messagebox.showinfo(
                    "Legacy model package loaded",
                    "Real-time IK prediction is available. For graphs without retraining in "
                    "future sessions, retrain once and save a new package using this fixed version."
                )

        except Exception as e:
            messagebox.showerror("Load error",str(e))

    def save_df(self, df: pd.DataFrame, default: str) -> None:
        p=filedialog.asksaveasfilename(initialfile=default,defaultextension=".csv",filetypes=[("CSV","*.csv")])
        if p: df.to_csv(p,index=False); messagebox.showinfo("Saved",f"CSV saved:\n{p}")

    def export_summary(self) -> None:
        if not self.metrics: messagebox.showwarning("No results","Train models first"); return
        rows=[]
        for name,m in self.metrics.items(): rows.append({"Model":name,"Training_Time_s":m["train_s"],"Prediction_Latency_ms":m["latency_ms"],"Mean_MAE":m["mean_mae"],"Mean_RMSE":m["mean_rmse"],"Mean_R2":m["mean_r2"],"Mean_Cartesian_Error_mm":m["mean_cart"],"Median_Cartesian_Error_mm":m["median_cart"],"P95_Cartesian_Error_mm":m["p95_cart"],"Max_Cartesian_Error_mm":m["max_cart"],"Success_Rate_percent":m["success"],"Mean_Orientation_Error_deg":m["mean_ori"],"P95_Orientation_Error_deg":m["p95_ori"]})
        self.save_df(pd.DataFrame(rows),"model_summary.csv")

    def export_joint_metrics(self) -> None:
        if not self.metrics: messagebox.showwarning("No results","Train models first"); return
        configs=self.configs(); rows=[]
        for name,m in self.metrics.items():
            for col,idx in enumerate(self.active_indices):
                c=configs[idx]; rows.append({"Model":name,"Joint":f"J{idx+1}","Joint_Type":c.joint_type,"Axis":c.axis,"Unit":c.unit,"MAE":m["mae"][col],"RMSE":m["rmse"][col],"R2":m["r2"][col]})
        self.save_df(pd.DataFrame(rows),"joint_metrics.csv")

    def export_predictions(self) -> None:
        if self.X_test is None or not self.preds: messagebox.showwarning("No predictions","Train models first"); return
        folder=filedialog.askdirectory()
        if not folder:return
        for name,pred in self.preds.items():
            data={f"Input_{c}":self.X_test[:,i] for i,c in enumerate(self.feature_cols)}
            for i,c in enumerate(self.target_cols): data[f"Actual_{c}"]=self.y_test[:,i]; data[f"Predicted_{c}"]=pred[:,i]; data[f"Residual_{c}"]=self.y_test[:,i]-pred[:,i]
            data["Cartesian_Error_mm"]=self.cart_errors[name]; pd.DataFrame(data).to_csv(Path(folder)/f"{name.replace(' ','_')}_predictions.csv",index=False)
        messagebox.showinfo("Saved",f"Prediction files saved in:\n{folder}")

    def export_workspace_errors(self) -> None:
        if self.X_test is None or not self.cart_errors: messagebox.showwarning("No results","Train models first"); return
        folder=filedialog.askdirectory()
        if not folder:return
        for name,err in self.cart_errors.items():
            df=pd.DataFrame({"X_mm":self.X_test[:,0],"Y_mm":self.X_test[:,1],"Z_mm":self.X_test[:,2],"Cartesian_Error_mm":err})
            if self.orientation_var.get(): df["Orientation_Error_deg"]=self.ori_errors[name]
            df.to_csv(Path(folder)/f"{name.replace(' ','_')}_workspace_error.csv",index=False)
        messagebox.showinfo("Saved",f"Workspace error files saved in:\n{folder}")


def main() -> None:
    root=tk.Tk(); RobokineMLIK(root); root.mainloop()


if __name__ == "__main__":
    main()
