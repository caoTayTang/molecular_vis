# AGENTS.md - Molecular Visualization Project

## Project Overview

Computer Graphics assignment implementing molecular visualization using OpenGL, PyOpenGL, GLFW, and NumPy. Implements the HCMUT CO3059 specification with hierarchical scene graph for rendering Bohr atomic model and molecular structures (H2O, CO2).

---

## 1. Specification & Data Setup

### Ground Truth Coordinates (Chemistry Requirements)

* **Bohr Model:** Nucleus at (0,0,0), shells at radii 1.0, 2.0, 3.0. Nucleus (Red), Electrons (Cyan).
* **Water (H2O):** O at (0,0,0) - Red, H1 at (0.96,0,0) - White, H2 rotated 104.5° around Z-axis.
* **CO2:** C at (0,0,0) - Black, O1 at (1.16,0,0) - Red, O2 at (-1.16,0,0) - Red (linear).

---

## 2. Build & Run Commands

### Installation

```bash
# Install dependencies (using conda environment 'cg')
conda activate cg
pip install PyOpenGL PyOpenGL_accelerate glfw numpy imgui-bundle
```

### Running the Application

```bash
# From molecular_vis directory
python app.py
```

### Controls
- **Left Mouse:** Rotate view
- **Right Mouse:** Pan view  
- **Scroll:** Zoom

---

## 3. Project Structure

```
molecular_vis/
├── app.py                      # Main entry point with ImGui
├── scene_graph.py              # Legacy Node class
├── core/
│   ├── __init__.py
│   ├── scene_graph.py          # Node class with transformation hierarchy
│   ├── molecule.py             # Atom, Bond, MoleculeFactory
│   └── bohr.py                 # BohrAtom with shell animation
├── shaders/
│   ├── molecule.vert           # Vertex shader
│   └── molecule.frag           # Blinn-Phong fragment shader
└── libs/ -> ../OpenGL_Modelling/libs
```

---

## 4. Code Style Guidelines

### Import Conventions

```python
import sys, os, math
import OpenGL.GL as GL  # NOT from OpenGL import GL
import glfw, numpy as np
from libs.transform import translate, rotate, scale, identity
```

### Type Conventions

```python
self.vertices = np.array([...], dtype=np.float32)
self.position = np.array([0.0, 0.0, 0.0], dtype=np.float32)
self.rotation = np.array([0.0, 0.0, 0.0], dtype=np.float32)
```

### Naming Conventions

```python
class Node: pass                      # PascalCase
def _generate_geometry(self): pass    # snake_case
CPK_COLORS = {...}                    # UPPER_SNAKE_CASE
self.model_matrix                     # snake_case
```

### Scene Graph Node Pattern

```python
class Node:
    def __init__(self, name="", position=None, rotation=None, scale_factor=None):
        self.name = name
        self.local_matrix = np.identity(4, dtype=np.float32)
        self.world_matrix = np.identity(4, dtype=np.float32)
        self.children = []
        self.parent = None
        self.geometry = None
        self.material_color = None
        self.material_shininess = 32.0
        self.material_type = 0  # 0=atom (shiny), 1=bond (matte)

    def add_child(self, child):
        child.parent = self
        self.children.append(child)

    def get_world_matrix(self):
        if self.parent is None:
            return self.local_matrix.copy()
        return self.parent.get_world_matrix() @ self.local_matrix

    def update_world_matrix(self, parent_world=None):
        if parent_world is None:
            self.world_matrix = self.local_matrix.copy()
        else:
            self.world_matrix = parent_world @ self.local_matrix
        for child in self.children:
            child.update_world_matrix(self.world_matrix)
```

### CPK Colors

```python
CPK_COLORS = {
    'H': (1.0, 1.0, 1.0),
    'C': (0.2, 0.2, 0.2),
    'O': (1.0, 0.0, 0.0),
    'N': (0.0, 0.0, 1.0),
    'Nucleus': (1.0, 0.3, 0.0),
    'Electron': (0.0, 0.8, 1.0),
}
```

---

## 5. Features Implemented

### Bohr Atomic Model
- Nucleus with proton/neutron cluster appearance
- 3 electron shells at radii 1.0, 2.0, 3.0
- Shell rotation animation at different speeds (ω₁=90°, ω₂=45°, ω₃=30°)
- Orbit paths rendered as GL_LINE_LOOP circles

### Molecular Ball-and-Stick Model
- Atoms: UVSphere geometry with CPK coloring
- Bonds: 3D cylinders aligned between atom centers
- H2O: Bent shape with 104.5° angle
- CO2: Linear shape (180°)

### Blinn-Phong Shader
- Atoms: High specular (shininess ~64)
- Bonds: Matte finish (shininess ~8)
- Point light that moves with camera

### ImGui Controls
- Mode toggle: Bohr Atom / Molecule View
- Molecule selection: H2O, CO2
- Auto-rotate toggle
- Vibration intensity slider (for H atoms)
- Show Orbits / Show Bonds toggles
- Wireframe mode

---

## 6. Common Patterns

1. Use `_generate_geometry()` in `__init__`
2. Call `setup()` before drawing geometry
3. Use `@` for numpy matrix multiplication
4. Use degrees for rotations (libs.transform uses degrees)
5. Create symlink: `ln -s ../OpenGL_Modelling/libs libs`
