import sys
import os
import math
import time

APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(APP_DIR)
OPENGL_MOD_DIR = os.path.join(PROJECT_DIR, "OpenGL_Modelling")

os.chdir(OPENGL_MOD_DIR)

sys.path.insert(0, APP_DIR)
sys.path.insert(0, OPENGL_MOD_DIR)

import glfw
import numpy as np
import OpenGL.GL as GL
from libs.transform import Trackball
from libs.shader import Shader
from libs.imgui_renderer import ImGuiRenderer
from libs.buffer import UManager
from imgui_bundle import imgui

from core.scene_graph import Node
from core.molecule import MoleculeFactory, Atom, Bond
from core.bohr import BohrAtom, BOHR_ELEMENTS


class MolecularViewer:
    def __init__(self, width=1280, height=720):
        self.width = width
        self.height = height
        self.debug = True  # Enable debug logging

        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, GL.GL_TRUE)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.RESIZABLE, True)

        self.win = glfw.create_window(
            width, height, "Molecular Visualizer - HCMUT CO3059", None, None
        )
        glfw.make_context_current(self.win)

        print("=" * 50)
        print("OpenGL", GL.glGetString(GL.GL_VERSION).decode())
        print("=" * 50)

        GL.glClearColor(0.1, 0.1, 0.15, 1.0)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LESS)
        GL.glDisable(GL.GL_CULL_FACE)

        # Enable blending for transparency
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)

        self.trackball = Trackball(distance=5.0, yaw=45.0, pitch=30.0)

        shader_dir = os.path.join(APP_DIR, "shaders")
        self.shader = Shader(
            os.path.join(shader_dir, "molecule.vert"),
            os.path.join(shader_dir, "molecule.frag"),
        )
        self.uma = UManager(self.shader)

        print("[DEBUG] Shader loaded:", self.shader.render_idx)

        # State
        self.mode = 1  # 0 = Bohr, 1 = Molecule
        self.molecule_type = 0
        self.auto_rotate = False
        self.vibration_intensity = 0.0
        self.show_orbits = False
        self.show_bonds = True
        self.wireframe_mode = False

        self.bohr_model = None
        self.current_molecule = None

        self._create_molecules()

        print("[DEBUG] Initial mode:", self.mode, "molecule_type:", self.molecule_type)

        self.imgui_renderer = ImGuiRenderer(self.win)
        self.scroll_y = 0
        glfw.set_scroll_callback(self.win, self._on_scroll)

        self.last_time = time.time()
        self.frame_count = 0

    def _on_scroll(self, window, x_offset, y_offset):
        self.scroll_y = y_offset
        if self.scroll_y != 0:
            self.trackball.zoom(-self.scroll_y * 1, self.width)
            self.scroll_y = 0

    def _create_molecules(self):
        print("[DEBUG] Creating molecules...")

        self.bohr_elements = list(BOHR_ELEMENTS.keys())
        self.bohr_idx = 0
        self.bohr_model = BohrAtom(self.bohr_elements[self.bohr_idx])
        self.bohr_model.update_world_matrix()
        print("[DEBUG] Bohr model created")

        self.molecule_names = ["H2O (Water)", "CO2 (Carbon Dioxide)", "CH4 (Methane)", "NH3 (Ammonia)", "O2 (Oxygen)", "N2 (Nitrogen)"]
        self.molecules = [
            MoleculeFactory.create_h2o(),
            MoleculeFactory.create_co2(),
            MoleculeFactory.create_ch4(),
            MoleculeFactory.create_nh3(),
            MoleculeFactory.create_o2(),
            MoleculeFactory.create_n2()
        ]

        self.current_molecule = self.molecules[0]
        self.current_molecule.update_world_matrix()
        print("[DEBUG] Molecules created")

    def _update_molecule(self, time):
        if self.mode == 0:
            if self.bohr_model:
                self.bohr_model.update(time, 0.016)
                self.bohr_model.update_world_matrix()
        else:
            if self.auto_rotate:
                angle = 30.0 * time
                self.current_molecule.set_rotation(0, angle, 0)

            if self.vibration_intensity > 0:
                self._apply_vibration(time)

            self.current_molecule.update_world_matrix()

    def _apply_vibration(self, time):
        from core.molecule import Atom, Bond
        stretch = 1.0 + math.sin(time * 15.0) * self.vibration_intensity * 0.2
        
        def vibrate_node(node):
            if isinstance(node, Atom):
                if not hasattr(node, 'base_position'):
                    node.base_position = node.position.copy()
                node.set_position(*(node.base_position * stretch))
                
        self.current_molecule.traverse(vibrate_node)
        
        def update_bonds(node):
            if isinstance(node, Bond):
                node.update_geometry()
                
        self.current_molecule.traverse(update_bonds)

    def _render(self):
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)

        projection = self.trackball.projection_matrix((self.width, self.height))
        view = self.trackball.view_matrix()

        GL.glUseProgram(self.shader.render_idx)

        camera_pos = np.array([0.0, 0.0, self.trackball.distance], dtype=np.float32)
        self.uma.upload_uniform_vector3fv(camera_pos, "light_pos")

        if self.wireframe_mode:
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE)
        else:
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)

        if self.mode == 0:
            self._render_bohr(projection, view)
        else:
            self._render_molecule(projection, view)

        GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)

    def _render_bohr(self, projection, view):
        def render_node(node):
            if node.geometry is not None:
                model = node.world_matrix
                self._set_material(node)
                self._upload_matrix(projection, view, model)
                node.geometry.draw(projection, view, model, self.shader)

            for child in node.children:
                render_node(child)

        # Render orbits
        if self.show_orbits:
            for node in self.bohr_model.orbits:
                if node.geometry is not None:
                    model = node.world_matrix
                    self.uma.upload_uniform_vector3fv(
                        np.array([0.5, 0.5, 0.5], dtype=np.float32), "material.diffuse"
                    )
                    self.uma.upload_uniform_vector3fv(
                        np.array([0.2, 0.2, 0.2], dtype=np.float32), "material.ambient"
                    )
                    self.uma.upload_uniform_vector3fv(
                        np.array([0.2, 0.2, 0.2], dtype=np.float32), "material.specular"
                    )
                    self.uma.upload_uniform_scalar1f(8.0, "material.shininess")
                    self.uma.upload_uniform_scalar1i(1, "material_type")
                    self._upload_matrix(projection, view, model)
                    # Draw as line loop
                    node.geometry.draw(projection, view, model, self.shader)

        render_node(self.bohr_model)

    def _render_molecule(self, projection, view):
        # Render in two passes: bonds first, then atoms
        # This ensures atoms appear on top of bonds

        atoms_rendered = 0
        bonds_rendered = 0

        def render_bonds(node):
            nonlocal bonds_rendered

            if node.geometry is not None:
                if "Bond" in node.name:
                    if not self.show_bonds:
                        return
                    model = node.world_matrix
                    self._set_material(node)
                    self._upload_matrix(projection, view, model)
                    node.geometry.draw(projection, view, model, self.shader)
                    bonds_rendered += 1

            for child in node.children:
                render_bonds(child)

        def render_atoms(node):
            nonlocal atoms_rendered

            if node.geometry is not None:
                if "Bond" not in node.name:
                    model = node.world_matrix
                    self._set_material(node)
                    self._upload_matrix(projection, view, model)
                    node.geometry.draw(projection, view, model, self.shader)
                    atoms_rendered += 1

            for child in node.children:
                render_atoms(child)

        # First: render bonds (behind)
        render_bonds(self.current_molecule)

        # Second: render atoms (in front)
        render_atoms(self.current_molecule)

        if self.debug and self.frame_count % 60 == 0:
            print(f"[DEBUG] Rendered: {atoms_rendered} atoms, {bonds_rendered} bonds")

    def _set_material(self, node):
        if node.material_color is not None:
            self.uma.upload_uniform_vector3fv(
                node.material_color * 0.3, "material.ambient"
            )
            self.uma.upload_uniform_vector3fv(node.material_color, "material.diffuse")
            specular = (
                node.material_color * 0.8
                if node.material_type == 0
                else node.material_color * 0.3
            )
            self.uma.upload_uniform_vector3fv(specular, "material.specular")
            self.uma.upload_uniform_scalar1f(
                node.material_shininess, "material.shininess"
            )
            self.uma.upload_uniform_scalar1i(node.material_type, "material_type")

    def _upload_matrix(self, projection, view, model):
        self.uma.upload_uniform_matrix4fv(projection, "projection", True)
        self.uma.upload_uniform_matrix4fv(view @ model, "modelview", True)
        self.uma.upload_uniform_matrix4fv(model, "model", True)

    def _render_ui(self):
        imgui.new_frame()

        imgui.set_next_window_pos(imgui.ImVec2(10, 10), imgui.Cond_.once)
        imgui.set_next_window_size(imgui.ImVec2(280, 350), imgui.Cond_.once)

        imgui.begin("Molecular Visualizer - CO3059")

        # View Mode
        imgui.text("View Mode:")
        clicked_bohr = imgui.selectable("Bohr Atom", self.mode == 0)[0]
        if clicked_bohr:
            self.mode = 0

        clicked_mol = imgui.selectable("Molecule", self.mode == 1)[0]
        if clicked_mol:
            self.mode = 1

        imgui.separator()
        if self.mode == 0:
            imgui.text("Element:")
            changed, self.bohr_idx = imgui.combo("##bohr_element", self.bohr_idx, self.bohr_elements)
            if changed:
                self.bohr_model = BohrAtom(self.bohr_elements[self.bohr_idx])
                self.bohr_model.update_world_matrix()
        else:
            imgui.text("Molecule Type:")
            changed, self.molecule_type = imgui.combo("##molecule", self.molecule_type, self.molecule_names)
            if changed:
                self.current_molecule = self.molecules[self.molecule_type]
                self.current_molecule.update_world_matrix()

        imgui.separator()
        imgui.text("Dynamics:")

        clicked_ar, self.auto_rotate = imgui.checkbox("Auto Rotate", self.auto_rotate)

        changed, self.vibration_intensity = imgui.slider_float(
            "Vibration", self.vibration_intensity, 0.0, 1.0, "%.2f"
        )

        imgui.separator()
        imgui.text("Visual Options:")

        clicked_orbits, self.show_orbits = imgui.checkbox(
            "Show Orbits", self.show_orbits
        )
        clicked_bonds, self.show_bonds = imgui.checkbox("Show Bonds", self.show_bonds)
        clicked_wire, self.wireframe_mode = imgui.checkbox(
            "Wireframe Mode", self.wireframe_mode
        )

        imgui.separator()
        imgui.text(f"Mode: {self.mode}, Type: {self.molecule_type}")
        imgui.text(f"Atoms: {self.show_bonds}, Orbits: {self.show_orbits}")

        imgui.separator()
        imgui.text_wrapped(
            "Controls:\n- Left Mouse: Rotate\n- Right Mouse: Pan\n- Scroll: Zoom"
        )

        imgui.end()

        imgui.render()
        self.imgui_renderer.render(imgui.get_draw_data())

    def _handle_input(self):
        if glfw.get_mouse_button(self.win, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            current = glfw.get_cursor_pos(self.win)
            if self.last_mouse:
                self.trackball.drag(self.last_mouse, current, (self.width, self.height))
            self.last_mouse = current
        else:
            self.last_mouse = None

        if glfw.get_mouse_button(self.win, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS:
            current = glfw.get_cursor_pos(self.win)
            if self.last_right_mouse:
                delta = (
                    current[0] - self.last_right_mouse[0],
                    current[1] - self.last_right_mouse[1],
                )
                self.trackball.pan(delta, (self.width, self.height))
            self.last_right_mouse = current
        else:
            self.last_right_mouse = None

    def run(self):
        self.last_mouse = None
        self.last_right_mouse = None
        self.scroll_y = 0

        start_time = time.time()

        while not glfw.window_should_close(self.win):
            glfw.poll_events()

            current_time = time.time()
            delta_time = current_time - self.last_time
            self.last_time = current_time
            elapsed = current_time - start_time

            self.frame_count += 1

            self._handle_input()
            self._update_molecule(elapsed)
            self._render()
            self._render_ui()

            glfw.swap_buffers(self.win)

        self.dispose()

    def dispose(self):
        if hasattr(self, "imgui_renderer"):
            self.imgui_renderer.shutdown()
        glfw.destroy_window(self.win)


def main():
    if not glfw.init():
        print("Failed to initialize GLFW")
        return

    print("[INFO] Starting Molecular Visualizer...")
    viewer = MolecularViewer()
    viewer.run()

    print("[INFO] Shutting down...")
    glfw.terminate()


if __name__ == "__main__":
    main()
