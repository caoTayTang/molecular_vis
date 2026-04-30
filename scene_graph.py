import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "OpenGL_Modelling"))
from libs.transform import translate, rotate, scale, identity


CPK_COLORS = {
    "H": (1.0, 1.0, 1.0),
    "C": (0.2, 0.2, 0.2),
    "O": (1.0, 0.0, 0.0),
    "N": (0.0, 0.0, 1.0),
    "S": (1.0, 1.0, 0.0),
}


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
        self.color = None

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


class MoleculeFactory:
    @staticmethod
    def create_atom(element, position, rotation=None, scale_factor=None):
        node = Node(
            name=element,
            position=position,
            rotation=rotation if rotation is not None else [0.0, 0.0, 0.0],
            scale_factor=scale_factor if scale_factor is not None else [1.0, 1.0, 1.0],
        )
        if element in CPK_COLORS:
            node.color = CPK_COLORS[element]
        return node

    @staticmethod
    def create_h2o():
        root = Node(name="H2O")

        oxygen = MoleculeFactory.create_atom("O", [0.0, 0.0, 0.0])
        oxygen.set_scale(0.5, 0.5, 0.5)
        root.add_child(oxygen)

        h1_pos = [0.96, 0.0, 0.0]
        h1 = MoleculeFactory.create_atom("H", h1_pos)
        h1.set_scale(0.3, 0.3, 0.3)
        root.add_child(h1)

        h2_pos = [
            0.96 * np.cos(np.radians(104.5)),
            0.96 * np.sin(np.radians(104.5)),
            0.0,
        ]
        h2_rotation = [0.0, 0.0, 104.5]
        h2 = MoleculeFactory.create_atom("H", h2_pos, rotation=h2_rotation)
        h2.set_scale(0.3, 0.3, 0.3)
        root.add_child(h2)

        return root

    @staticmethod
    def create_co2():
        root = Node(name="CO2")

        carbon = MoleculeFactory.create_atom("C", [0.0, 0.0, 0.0])
        carbon.set_scale(0.45, 0.45, 0.45)
        root.add_child(carbon)

        o1_pos = [1.16, 0.0, 0.0]
        o1 = MoleculeFactory.create_atom("O", o1_pos)
        o1.set_scale(0.4, 0.4, 0.4)
        root.add_child(o1)

        o2_pos = [-1.16, 0.0, 0.0]
        o2 = MoleculeFactory.create_atom("O", o2_pos)
        o2.set_scale(0.4, 0.4, 0.4)
        root.add_child(o2)

        return root

    @staticmethod
    def create_bohr_hydrogen():
        root = Node(name="Hydrogen_Bohr")

        nucleus = MoleculeFactory.create_atom(
            "Nucleus", [0.0, 0.0, 0.0], scale_factor=[0.4, 0.4, 0.4]
        )
        nucleus.color = (1.0, 0.3, 0.0)
        root.add_child(nucleus)

        shell1 = Node(name="Shell_1", position=[0.0, 0.0, 0.0])
        shell1.set_scale(1.0, 1.0, 1.0)
        root.add_child(shell1)

        electron1 = MoleculeFactory.create_atom(
            "Electron", [1.0, 0.0, 0.0], scale_factor=[0.1, 0.1, 0.1]
        )
        electron1.color = (0.0, 0.8, 1.0)
        shell1.add_child(electron1)

        shell2 = Node(name="Shell_2", position=[0.0, 0.0, 0.0])
        shell2.set_scale(2.0, 2.0, 2.0)
        root.add_child(shell2)

        electron2 = MoleculeFactory.create_atom(
            "Electron", [1.0, 0.0, 0.0], scale_factor=[0.1, 0.1, 0.1]
        )
        electron2.color = (0.0, 0.8, 1.0)
        shell2.add_child(electron2)

        return root


if __name__ == "__main__":
    h2o = MoleculeFactory.create_h2o()
    print(f"Created {h2o.name}")
    h2o.traverse(lambda n: print(f"  {n.name}: pos={n.position}, color={n.color}"))

    co2 = MoleculeFactory.create_co2()
    print(f"\nCreated {co2.name}")
    co2.traverse(lambda n: print(f"  {n.name}: pos={n.position}, color={n.color}"))
