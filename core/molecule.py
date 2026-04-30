import sys
import os
import numpy as np
import math

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "..", "OpenGL_Modelling")
)

from core.scene_graph import Node
from libs.transform import translate, rotate, scale, identity, lookat
from geometry.shapes_3d import UVSphere, Cylinder


CPK_COLORS = {
    "H": (1.0, 1.0, 1.0),
    "C": (0.2, 0.2, 0.2),
    "O": (1.0, 0.0, 0.0),
    "N": (0.0, 0.0, 1.0),
    "S": (1.0, 1.0, 0.0),
    "Nucleus": (1.0, 0.3, 0.0),
    "Electron": (0.0, 0.8, 1.0),
}

ATOM_RADII = {
    "H": 0.35,
    "C": 0.5,
    "O": 0.45,
    "N": 0.45,
    "S": 0.5,
    "Nucleus": 0.5,
    "Electron": 0.15,
}


class Atom(Node):
    def __init__(self, element, position, rotation=None):
        super().__init__(name=element, position=position, rotation=rotation)
        self.element = element

        radius = ATOM_RADII.get(element, 0.4)
        self.geometry = UVSphere(radius=radius, segments=24, rings=16)
        self.geometry.setup()

        color = CPK_COLORS.get(element, (0.5, 0.5, 0.5))
        self.set_color(color)
        self.set_shininess(64.0)
        self.set_material_type(0)


class Bond(Node):
    def __init__(self, atom1, atom2, radius=0.06, order=1):
        super().__init__(name=f"Bond_{atom1.name}_{atom2.name}")
        self.atom1 = atom1
        self.atom2 = atom2
        self.radius = radius
        self.order = order
        self.update_geometry()

    def update_geometry(self):
        # Clear children to prevent duplication during updates
        for c in list(self.children):
            self.remove_child(c)

        pos1 = self.atom1.position
        pos2 = self.atom2.position

        direction = pos2 - pos1
        length = np.linalg.norm(direction)

        if length < 0.001:
            length = 0.001
            direction = np.array([0.0, 1.0, 0.0])
        else:
            direction = direction / length

        mid_point = (pos1 + pos2) / 2
        self.position = mid_point

        up = np.array([0.0, 1.0, 0.0])
        if abs(np.dot(up, direction)) > 0.999:
            up = np.array([1.0, 0.0, 0.0])

        right = np.cross(up, direction)
        right = right / (np.linalg.norm(right) + 1e-6)
        up = np.cross(direction, right)

        rotation_matrix = np.identity(4, dtype=np.float32)
        rotation_matrix[:3, 0] = right
        rotation_matrix[:3, 1] = direction
        rotation_matrix[:3, 2] = up

        self.local_matrix = np.identity(4, dtype=np.float32)
        self.local_matrix[:3, 3] = mid_point
        self.local_matrix[:3, :3] = rotation_matrix[:3, :3]

        if self.order == 1:
            self.scale_factor = np.array([self.radius, length, self.radius], dtype=np.float32)
            self.local_matrix = self.local_matrix @ scale(self.radius, length, self.radius)

            self.geometry = Cylinder(radius=1.0, height=1.0, segments=16)
            self.geometry.setup()

            self.set_color((0.6, 0.6, 0.6))
            self.set_shininess(8.0)
            self.set_material_type(1)
        else:
            self.geometry = None
            for i in range(self.order):
                child = Node(name=f"BondCylinder_{i}")
                
                offset_x = (i - (self.order - 1) / 2.0) * (self.radius * 2.5)
                child.set_position(offset_x, 0.0, 0.0)
                
                child.scale_factor = np.array([self.radius, length, self.radius], dtype=np.float32)
                child.local_matrix = child.local_matrix @ scale(self.radius, length, self.radius)
                
                child.geometry = Cylinder(radius=1.0, height=1.0, segments=16)
                child.geometry.setup()
                
                child.set_color((0.6, 0.6, 0.6))
                child.set_shininess(8.0)
                child.set_material_type(1)
                
                self.add_child(child)


class OrbitGeometry:
    def __init__(self, radius, segments=64):
        self.radius = radius
        self.segments = segments
        self.vao = None
        self.vbo = None
        self.ebo = None

        vertices = []
        indices = []

        for i in range(segments):
            angle = 2 * math.pi * i / segments
            x = radius * math.cos(angle)
            z = radius * math.sin(angle)
            
            # Position
            vertices.extend([x, 0.0, z])
            # Color
            vertices.extend([0.5, 0.5, 0.5])
            # Normal
            vertices.extend([0.0, 1.0, 0.0])
            # Texcoord
            vertices.extend([0.0, 0.0])

            indices.append(i)

        self.vertices = np.array(vertices, dtype=np.float32)
        self.indices = np.array(indices, dtype=np.int32)
        self.vertex_count = len(indices)

    def setup(self):
        import OpenGL.GL as GL
        self.vao = GL.glGenVertexArrays(1)
        GL.glBindVertexArray(self.vao)

        self.vbo = GL.glGenBuffers(1)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, self.vertices.nbytes, self.vertices, GL.GL_STATIC_DRAW)

        self.ebo = GL.glGenBuffers(1)
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, self.indices.nbytes, self.indices, GL.GL_STATIC_DRAW)

        stride = 11 * 4

        # Layout 0: Position
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, GL.ctypes.c_void_p(0))

        # Layout 1: Color
        GL.glEnableVertexAttribArray(1)
        GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, GL.ctypes.c_void_p(12))

        # Layout 2: Normal
        GL.glEnableVertexAttribArray(2)
        GL.glVertexAttribPointer(2, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, GL.ctypes.c_void_p(24))

        # Layout 3: Texcoord
        GL.glEnableVertexAttribArray(3)
        GL.glVertexAttribPointer(3, 2, GL.GL_FLOAT, GL.GL_FALSE, stride, GL.ctypes.c_void_p(36))

        GL.glBindVertexArray(0)

    def draw(self, projection, view, model, shader):
        import OpenGL.GL as GL
        if self.vao is None:
            self.setup()
        GL.glBindVertexArray(self.vao)
        GL.glDrawElements(GL.GL_LINE_LOOP, self.vertex_count, GL.GL_UNSIGNED_INT, None)
        GL.glBindVertexArray(0)


class OrbitPath(Node):
    def __init__(self, radius, segments=64):
        super().__init__(name=f"Orbit_{radius}")
        self.geometry = OrbitGeometry(radius, segments)


class MoleculeFactory:
    @staticmethod
    def create_atom(element, position, rotation=None):
        return Atom(element, position, rotation)

    @staticmethod
    def create_h2o():
        root = Node(name="H2O")
        oxygen = MoleculeFactory.create_atom("O", [0.0, 0.0, 0.0])
        root.add_child(oxygen)

        h1_base = np.array([0.96, 0.0, 0.0], dtype=np.float32)
        h1 = MoleculeFactory.create_atom("H", h1_base)
        root.add_child(h1)

        angle_1045 = math.radians(104.5)
        h2_x = 0.96 * math.cos(angle_1045)
        h2_y = 0.96 * math.sin(angle_1045)
        h2 = MoleculeFactory.create_atom("H", [h2_x, h2_y, 0.0])
        root.add_child(h2)

        root.add_child(Bond(oxygen, h1, order=1))
        root.add_child(Bond(oxygen, h2, order=1))

        return root

    @staticmethod
    def create_co2():
        root = Node(name="CO2")
        carbon = MoleculeFactory.create_atom("C", [0.0, 0.0, 0.0])
        root.add_child(carbon)

        o1 = MoleculeFactory.create_atom("O", [1.16, 0.0, 0.0])
        root.add_child(o1)

        o2 = MoleculeFactory.create_atom("O", [-1.16, 0.0, 0.0])
        root.add_child(o2)

        root.add_child(Bond(carbon, o1, order=2))
        root.add_child(Bond(carbon, o2, order=2))

        return root

    @staticmethod
    def create_ch4():
        root = Node(name="CH4")
        carbon = MoleculeFactory.create_atom("C", [0.0, 0.0, 0.0])
        root.add_child(carbon)
        
        dist = 1.09
        h_positions = [
            np.array([1.0, 1.0, 1.0]),
            np.array([1.0, -1.0, -1.0]),
            np.array([-1.0, 1.0, -1.0]),
            np.array([-1.0, -1.0, 1.0])
        ]
        for pos in h_positions:
            pos = (pos / np.linalg.norm(pos)) * dist
            h = MoleculeFactory.create_atom("H", pos)
            root.add_child(h)
            root.add_child(Bond(carbon, h, order=1))
        return root

    @staticmethod
    def create_nh3():
        root = Node(name="NH3")
        nitrogen = MoleculeFactory.create_atom("N", [0.0, 0.0, 0.0])
        root.add_child(nitrogen)
        
        dist = 1.01
        angle_down = math.radians(20.0) 
        for i in range(3):
            angle = math.radians(120 * i)
            x = dist * math.cos(angle_down) * math.cos(angle)
            z = dist * math.cos(angle_down) * math.sin(angle)
            y = -dist * math.sin(angle_down)
            
            h = MoleculeFactory.create_atom("H", [x, y, z])
            root.add_child(h)
            root.add_child(Bond(nitrogen, h, order=1))
        return root

    @staticmethod
    def create_o2():
        root = Node(name="O2")
        dist = 0.60
        o1 = MoleculeFactory.create_atom("O", [dist, 0.0, 0.0])
        o2 = MoleculeFactory.create_atom("O", [-dist, 0.0, 0.0])
        root.add_child(o1)
        root.add_child(o2)
        root.add_child(Bond(o1, o2, order=2))
        return root

    @staticmethod
    def create_n2():
        root = Node(name="N2")
        dist = 0.55
        n1 = MoleculeFactory.create_atom("N", [dist, 0.0, 0.0])
        n2 = MoleculeFactory.create_atom("N", [-dist, 0.0, 0.0])
        root.add_child(n1)
        root.add_child(n2)
        root.add_child(Bond(n1, n2, order=3))
        return root
