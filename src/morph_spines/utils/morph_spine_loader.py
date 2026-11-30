"""Loads the representation of a neron morphology with spines from file.

Provides reader functions to load the representation of a neuron morphology
with spines from an HDF5 file.
"""

import warnings
from typing import cast

import h5py
import morphio
import numpy as np
import pandas as pd
import trimesh
from morphio.mut import Morphology as MutableMorphology
from neurom.core.morphology import Morphology
from neurom.io.utils import load_morphology as neurom_load_morphology
from scipy.spatial.transform import Rotation

from morph_spines.core.h5_schema import (
    ATT_VERSION,
    COL_ROTATION,
    COL_SPINE_ID,
    COL_SPINE_MORPH,
    COL_TRANSLATION,
    GRP_EDGES,
    GRP_HEAD_NECK_VALUES,
    GRP_MESHES,
    GRP_METADATA,
    GRP_MORPH,
    GRP_OFFSETS,
    GRP_SKELETONS,
    GRP_SPINES,
    GRP_TRIANGLES,
    GRP_VERTICES,
    OFF_COL_HEAD_NECK,
    OFF_COL_TRIANGLES,
    OFF_COL_VERTICES,
    SPINE_TABLE_VER_H5_DATASETS,
)
from morph_spines.core.morphology_with_spines import MorphologyWithSpines
from morph_spines.core.soma import Soma
from morph_spines.core.spines import Spines
from morph_spines.utils import geometry


def _resolve_morphology_name(morphology_filepath: str, morphology_name: str | None = None) -> str:
    """Determine the morphology name from the given arguments.

    If morphology_name is None and a single morphology is found in the file, its name is returned;
    if a morphology name is given, it checks if it exists in the file, and if so, it is returned;
    a ValueError is raised otherwise.

    Args:
        morphology_filepath: HDF5 file path
        morphology_name: morphology name to load or None

    Returns: the morphology name to load data from
    """
    try:
        h5 = h5py.File(morphology_filepath, "r")
    except OSError as e:
        raise ValueError(f"Cannot open file '{morphology_filepath}': {e}") from e

    with h5:
        if GRP_MORPH in list(h5.keys()):
            lst_morph_names = list(h5[GRP_MORPH].keys())
            if len(lst_morph_names) == 0:
                raise ValueError("No morphology names were found in the file")
            if morphology_name is None:
                if len(lst_morph_names) > 1:
                    raise ValueError(
                        "Multiple morphology names found in the file: must specify a morphology "
                        "name"
                    )
                morphology_name = lst_morph_names[0]
            if morphology_name not in lst_morph_names:
                raise ValueError(f"Morphology {morphology_name} not found in file")
            return morphology_name
        else:
            raise ValueError("The file is not a valid morphology-with-spines file")


def load_morphology_with_spines(
    morphology_filepath: str,
    morphology_name: str | None = None,
    spines_are_centered: bool = True,
    process_subtrees: bool = False,
    load_meshes: bool = False,
) -> MorphologyWithSpines:
    """Load a neuron morphology with spines.

    Loads a neuron morphology with spines from an hdf5 archive.
    Returns the representation of a spiny morphology of this package.

    Spine data is optional:
    - If the spine table (/edges/<name>) or the spine skeletons it references
      (/spines/skeletons/<collection>) are missing, a warning is issued and the returned
      ``spines`` attribute is None.
    - If ``load_meshes`` is True but the spine meshes it references
      (/spines/meshes/<collection>) are missing, a warning is issued and the spines are
      loaded without meshes.
    """
    morphology_name = _resolve_morphology_name(morphology_filepath, morphology_name)
    morphology = load_morphology(morphology_filepath, morphology_name, process_subtrees)
    soma = load_soma(morphology_filepath, morphology_name)
    spines = _load_optional_spines(
        morphology_filepath, morphology_name, spines_are_centered, load_meshes
    )
    return MorphologyWithSpines(morphology, soma, spines)


def _missing_groups(filepath: str, paths: list[str]) -> list[str]:
    """Return the subset of the given H5 paths that do not exist in the file."""
    with h5py.File(filepath, "r") as h5:
        return [path for path in paths if path not in h5]


def _load_optional_spines(
    filepath: str, name: str, spines_are_centered: bool, load_meshes: bool
) -> Spines | None:
    """Load the spines of a morphology, warning instead of failing if spine data is missing.

    Returns None if the spine table or the spine skeletons are missing. If only the spine
    meshes are missing, the spines are loaded without meshes.
    """
    spine_table_path = f"{GRP_EDGES}/{name}"
    if _missing_groups(filepath, [spine_table_path]):
        warnings.warn(
            f"No spines found for '{name}' in '{filepath}' "
            f"(missing spine table: /{spine_table_path}). The spines will be set to None.",
            stacklevel=3,
        )
        return None

    spine_table = load_spine_table(filepath, spine_table_path)
    collections = sorted(set(spine_table[COL_SPINE_MORPH]))

    missing_skeletons = _missing_groups(
        filepath, [f"{GRP_SPINES}/{GRP_SKELETONS}/{coll}" for coll in collections]
    )
    if missing_skeletons:
        warnings.warn(
            f"No spine skeletons found for '{name}' in '{filepath}' "
            f"(missing: {', '.join('/' + path for path in missing_skeletons)}). "
            f"The spines will be set to None.",
            stacklevel=3,
        )
        return None

    if load_meshes:
        missing_meshes = _missing_groups(
            filepath, [f"{GRP_SPINES}/{GRP_MESHES}/{coll}" for coll in collections]
        )
        if missing_meshes:
            warnings.warn(
                f"No spine meshes found for '{name}' in '{filepath}' "
                f"(missing: {', '.join('/' + path for path in missing_meshes)}). "
                f"The spines will be loaded without meshes.",
                stacklevel=3,
            )
            load_meshes = False

    return _build_spines(filepath, name, spine_table, spines_are_centered, load_meshes)


def load_morphology(
    filepath: str, name: str | None = None, process_subtrees: bool = False
) -> Morphology:
    """Load a neuron morphology from a neuron morphology with spines representation.

    Loads the basic neuron morphology without its spine representation.
    Returns the representation of the neuron morphology.
    """
    name = _resolve_morphology_name(filepath, name)
    coll = morphio.Collection(filepath)
    morphology = coll.load(f"{GRP_MORPH}/{name}")
    return Morphology(morphology, name, process_subtrees=process_subtrees)


def _is_datasets_group(filepath: str, name: str) -> bool:
    """Check if an H5 group contains a set of datasets that form a table.

    The following conditions must be met:
    - 'name' must be a group inside the H5 file
    - 'name' group must contain at least one dataset
    - 'name' group cannot contain other groups, except for the 'metadata' group
    - All datasets within 'name' group must have the same size
    - All datasets within 'name' group cannot be multidimensional
    """
    with h5py.File(filepath, "r") as h5:
        if name not in h5:
            raise TypeError(f"Could not find {name} inside the H5 file")

        df_group = h5[name]

        # If 'name' is not a group, return false
        if not isinstance(df_group, h5py.Group):
            return False

        # If group is empty, return false
        if len(df_group.keys()) == 0:
            return False

        dsets_len = []
        for key, item in df_group.items():
            # Skip group metadata
            if key != GRP_METADATA:
                if not isinstance(item, h5py.Dataset):
                    return False

                # If dataset is a multidimensional array, return False
                if len(item.shape) > 1:
                    return False

                if item.shape == ():
                    # Scalar datasets
                    length = 0
                else:
                    # 1-dimensional arrays
                    length = item.shape[0]

                dsets_len.append(length)

        # All dataset lengths must be the same
        if len(set(dsets_len)) == 1:
            return True

    return False


def _load_spine_table_from_datasets_group(filepath: str, name: str) -> pd.DataFrame:
    """Load the spine table from a group of HDF5 datasets as a pandas dataframe.

    Note: all datasets with object ('O') or fixed-string ('S') are converted into strings.
    """
    columns = dict()
    with h5py.File(filepath, "r") as h5:
        df_group = h5[name]
        for key in df_group.keys():
            if key != GRP_METADATA:
                if df_group[key].shape == ():
                    # If it's a scalar type, create a 1-element array
                    col_data = np.array([df_group[key][()]])
                else:
                    col_data = df_group[key][:]
                # Convert byte strings into Python strings
                if col_data.dtype.kind == "S" or col_data.dtype.kind == "O":
                    col_data = col_data.astype(str)
                columns[str(key)] = col_data
    return pd.DataFrame(columns)


def _get_spine_table_version(filepath: str, name: str) -> tuple[int, int]:
    """Get the version of the spines table from metadata.

    Returns a tuple with major and minor version of the spines table.
    """
    major = 0
    minor = 1
    with h5py.File(filepath, "r") as h5:
        if not isinstance(h5[name], h5py.Group):
            return 0, 0
        if GRP_METADATA not in h5[name].keys():
            # If metadata group is not found, assume it's 0.1 version
            return major, minor

        metadata = h5[f"{name}/{GRP_METADATA}"]
        major, minor = metadata.attrs[ATT_VERSION]

        return major, minor


def load_spine_table(filepath: str, name: str) -> pd.DataFrame:
    """Load the spines table from a neuron morphology with spines representation.

    Returns the spines table as a pandas DataFrame.
    """
    major, minor = _get_spine_table_version(filepath, name)

    if (major, minor) == SPINE_TABLE_VER_H5_DATASETS:
        # Group of datasets format
        if not _is_datasets_group(filepath, name):
            raise TypeError(f"Could not find a valid spine table in {name} for version 1.0")
        else:
            spine_table = _load_spine_table_from_datasets_group(filepath, name)

    else:
        raise TypeError(
            f"Could not find a valid spine table in {name}. Unsupported version {major}.{minor}. "
            f"If this file uses the deprecated pandas DataFrame format (v0.1), please convert it "
            f"using the 'h5_dataframe_to_h5_datasets_group.py' script."
        )

    return spine_table


def load_spine_skeletons(filepath: str, name: str, spine_table: pd.DataFrame) -> Morphology:
    """Given a spine table, load all the spine skeletons present in the table.

    Args:
        filepath: H5 file containing the spine skeletons
        name: Neuron ID to which the spines belong to
        spine_table: Spine table in the form of a Pandas DataFrame

    Returns: a single NeuroM Morphology object containing all the spine skeletons
    """
    # Check whether all spines must be loaded from the same H5 dataset (I/O optimization)
    skeletons_table = spine_table[[COL_SPINE_ID, COL_SPINE_MORPH]]
    skeletons_datasets = set(skeletons_table[COL_SPINE_MORPH])
    skeletons_collections = {}
    coll = morphio.Collection(filepath)
    for collection in skeletons_datasets:
        skeletons_collections[collection] = neurom_load_morphology(
            coll.load(f"{GRP_SPINES}/{GRP_SKELETONS}/{collection}")
        )

    # Optimization: if spines are organized by morphology name, and we want to load its spines only
    if len(skeletons_datasets) == 1:
        morph_name = list(skeletons_datasets)[0]
        skeletons_indices = skeletons_table[COL_SPINE_ID]
        if len(set(skeletons_indices)) == len(skeletons_indices):
            if len(skeletons_collections[morph_name].neurites) == len(skeletons_indices):
                return skeletons_collections[morph_name]

    spine_skeletons = MutableMorphology()

    for row in skeletons_table.itertuples(index=False):
        spine_morph = getattr(row, COL_SPINE_MORPH)
        spine_id = getattr(row, COL_SPINE_ID)
        spine = skeletons_collections[spine_morph].to_morphio().root_sections[spine_id]

        spine_skeletons.append_root_section(spine, recursive=True)

    return neurom_load_morphology(spine_skeletons.as_immutable())


def load_spine_meshes_for_morphology(
    filepath: str,
    morphology_name: str,
    spines_are_centered: bool,
    spine_table: pd.DataFrame | None,
) -> tuple[list[trimesh.Trimesh], list[np.ndarray]]:
    """Get all the spine meshes and head/neck offsets of the morphology.

    If a spine table is passed, all the spines of the table are loaded. Otherwise, the spine table
    is loaded from the given file and the given morphology name.

    Returns a tuple of (spine_meshes, head_neck_offsets). The meshes are already rotated and
    translated with respect to the global morphology coordinates. There is an implicit index for
    each spine mesh that matches the spine index order from the spine table. Each entry in
    head_neck_offsets is an offset-style array for the corresponding spine (empty array if no
    head/neck data is available).
    """
    # If no spine table is given, get the list of the spines belonging to the morphology
    if spine_table is None:
        spine_table_path = f"{GRP_EDGES}/{morphology_name}"
        spine_table = load_spine_table(filepath, spine_table_path)

    spines_df = spine_table[[COL_SPINE_ID, COL_SPINE_MORPH]]

    # To preserve spine table order, we have to add the meshes one by one to the meshes list, so we
    # first preallocate the whole list
    spine_meshes = [trimesh.Trimesh()] * len(spine_table)
    head_neck_offsets = [np.array([], dtype=int)] * len(spine_table)

    # In order to optimize I/O, we load all the meshes and head/neck offsets for each mesh group at
    # once, then filter for the spines we want
    for spine_mesh_group, spine_group_df in spines_df.groupby(COL_SPINE_MORPH):
        with h5py.File(filepath, "r") as h5_file:
            morphology_meshes = h5_file[GRP_SPINES][GRP_MESHES][spine_mesh_group]
            all_spine_group_triangles = np.array(morphology_meshes[GRP_TRIANGLES], dtype=int)
            all_spine_group_vertices = np.array(morphology_meshes[GRP_VERTICES], dtype=float)
            all_spine_group_offsets = np.array(morphology_meshes[GRP_OFFSETS], dtype=int)

            # Load head/neck values if available
            has_hn = (
                GRP_HEAD_NECK_VALUES in morphology_meshes and all_spine_group_offsets.shape[1] > 2
            )
            all_hn_values = (
                np.array(morphology_meshes[GRP_HEAD_NECK_VALUES], dtype=int) if has_hn else None
            )

        # Iterate over the spines of the group, in spine table order
        # We do it now to avoid exploding memory consumption: process all the spines inside the
        # current group and once finished, move to the next group
        for row in spine_group_df.itertuples():
            # We need to make a distinction between:
            # table_idx: index of the spine in the spine table (row number)
            # spine_id: column in the spine table that defines the offsets at which we can find the
            # spine data
            # In order to preserve the spine order in the spine table, we need both
            table_idx = cast(int, row.Index)
            spine_id = int(row[1])

            vertex_start, vertex_end = all_spine_group_offsets[
                spine_id : spine_id + 2, OFF_COL_VERTICES
            ]
            triangle_start, triangle_end = all_spine_group_offsets[
                spine_id : spine_id + 2, OFF_COL_TRIANGLES
            ]

            spine_vertices = all_spine_group_vertices[vertex_start:vertex_end]
            spine_triangles = all_spine_group_triangles[triangle_start:triangle_end]

            if spines_are_centered:
                spine_row = spine_table.loc[table_idx]
                spine_rotation = Rotation.from_quat(
                    np.array(spine_row[COL_ROTATION].to_numpy(dtype=float))
                )
                spine_translation = spine_row[COL_TRANSLATION].to_numpy(dtype=float)
                spine_vertices = geometry.transform_for_spine(
                    spine_rotation, spine_translation, spine_vertices
                )

            spine_mesh = trimesh.Trimesh(vertices=spine_vertices, faces=spine_triangles)
            spine_meshes[table_idx] = spine_mesh

            if all_hn_values is not None:
                hn_start, hn_end = all_spine_group_offsets[
                    spine_id : spine_id + 2, OFF_COL_HEAD_NECK
                ]
                head_neck_offsets[table_idx] = all_hn_values[hn_start:hn_end]

    return spine_meshes, head_neck_offsets


def load_spines(
    filepath: str,
    name: str | None = None,
    spines_are_centered: bool = True,
    load_meshes: bool = False,
) -> Spines:
    """Load the spines from a neuron morphology with spines representation.

    Loads the spines of a 'neuron morphology with spines' from an HDF5 file.
    Returns the representation of the spines.
    """
    name = _resolve_morphology_name(filepath, name)
    spine_table = load_spine_table(filepath, f"{GRP_EDGES}/{name}")
    return _build_spines(filepath, name, spine_table, spines_are_centered, load_meshes)


def _build_spines(
    filepath: str,
    name: str,
    spine_table: pd.DataFrame,
    spines_are_centered: bool,
    load_meshes: bool,
) -> Spines:
    """Build the Spines object from an already loaded spine table."""
    centered_spine_skeletons = load_spine_skeletons(filepath, name, spine_table)

    spine_meshes = None
    head_neck_offsets = None
    if load_meshes:
        spine_meshes, head_neck_offsets = load_spine_meshes_for_morphology(
            filepath, name, spines_are_centered, spine_table
        )

    return Spines(
        filepath,
        name,
        spine_table,
        centered_spine_skeletons,
        spines_are_centered=spines_are_centered,
        spine_meshes=spine_meshes,
        head_neck_offsets=head_neck_offsets,
    )


def load_soma(filepath: str, name: str | None = None) -> Soma:
    """Load the soma mesh from a neuron morphology with spines representation."""
    name = _resolve_morphology_name(filepath, name)
    return Soma(filepath, name)
