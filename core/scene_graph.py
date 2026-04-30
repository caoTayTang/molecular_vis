import sys
import os
import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "..", "OpenGL_Modelling")
)
from libs.transform import translate, rotate, scale, identity


class Node:
    def __init__(self, name="", position=None, rotation=None, scale_factor=None):
        self.name = name
        self.position = np.array(
            position if position is not None else [0.0, 0.0, 0.0], dtype=np.float32
        )
        self.rotation = np.array(
            rotation if rotation is not None else [0.0, 0.0, 0.0], dtype=np.float32
        )
        self.scale_factor = np.array(
            scale_factor if scale_factor is not None else [1.0, 1.0, 1.0],
            dtype=np.float32,
        )

        self.local_matrix = np.identity(4, dtype=np.float32)
        self.world_matrix = np.identity(4, dtype=np.float32)
        self.children = []
        self.parent = None
        self.geometry = None
        self.material_color = None
        self.material_shininess = 32.0
        self.material_type = 0  # 0 = atom (shiny), 1 = bond (matte)

        self._update_local_matrix()

    def _update_local_matrix(self):
        matrix = identity()
        matrix = matrix @ translate(*self.position)
        matrix = matrix @ rotate(axis=(1, 0, 0), angle=self.rotation[0])
        matrix = matrix @ rotate(axis=(0, 1, 0), angle=self.rotation[1])
        matrix = matrix @ rotate(axis=(0, 0, 1), angle=self.rotation[2])
        matrix = matrix @ scale(*self.scale_factor)
        self.local_matrix = matrix

    def set_position(self, x, y, z):
        self.position = np.array([x, y, z], dtype=np.float32)
        self._update_local_matrix()

    def set_rotation(self, x, y, z):
        self.rotation = np.array([x, y, z], dtype=np.float32)
        self._update_local_matrix()

    def set_scale(self, x, y, z):
        self.scale_factor = np.array([x, y, z], dtype=np.float32)
        self._update_local_matrix()

    def add_child(self, child):
        child.parent = self
        self.children.append(child)

    def remove_child(self, child):
        if child in self.children:
            child.parent = None
            self.children.remove(child)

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

    def traverse(self, callback):
        callback(self)
        for child in self.children:
            child.traverse(callback)

    def find_by_name(self, name):
        if self.name == name:
            return self
        for child in self.children:
            result = child.find_by_name(name)
            if result:
                return result
        return None

    def set_color(self, color):
        self.material_color = np.array(color, dtype=np.float32)

    def set_shininess(self, shininess):
        self.material_shininess = shininess

    def set_material_type(self, mtype):
        self.material_type = mtype


class SceneGraph:
    def __init__(self, root=None):
        self.root = root if root else Node("root")

    def update(self):
        self.root.update_world_matrix()

    def render(self, camera, projection, view, shader, light_pos):
        def render_node(node):
            if node.geometry is not None:
                model = node.world_matrix

                GL = None
                try:
                    import OpenGL.GL as GL
                except:
                    pass

                if GL:
                    shader.use()

                    # Upload uniforms
                    shader.upload_uniform_matrix4fv(projection, "projection", True)
                    shader.upload_uniform_matrix4fv(view @ model, "modelview", True)
                    shader.upload_uniform_matrix4fv(model, "model", True)

                    if node.material_color is not None:
                        shader.upload_uniform_vector3fv(
                            node.material_color, "material.diffuse"
                        )
                        shader.upload_uniform_vector3fv(
                            node.material_color * 0.3, "material.ambient"
                        )
                        shader.upload_uniform_vector3fv(
                            node.material_color * 0.8
                            if node.material_type == 0
                            else node.material_color * 0.2,
                            "material.specular",
                        )

                    shader.upload_uniform_scalar1f(
                        node.material_shininess, "material.shininess"
                    )
                    shader.upload_uniform_scalar1i(node.material_type, "material_type")
                    shader.upload_uniform_vector3fv(light_pos, "light_pos")

                    node.geometry.draw(projection, view, model, shader)

            for child in node.children:
                render_node(child)

        self.root.traverse(render_node)
