"""
PlantVillage physical-leaf identity, derived exactly as in the dataset's official loader
(plant_village.py in the PlantVillage-Dataset repo / Hugging Face mohanty/PlantVillage).

leaf-map.json: lowercase photo identifier -> list of "<ClassFolder>:::<leaf number>" strings.
Photos whose identifier is missing from the map get "fallback_<identifier>" (their own group).
"""
import json
from pathlib import Path


def load_leaf_map(path):
    return json.loads(Path(path).read_text())


def official_leaf_id(file_name, class_name, leaf_map):
    """(leaf_id, how): how is 'unique' | 'matched_by_class' | 'ambiguous' | 'not_in_map'."""
    ident = file_name.replace("_final_masked", "")
    if "___" in ident:
        ident = ident.split("___")[-1]
    ident = ident.split("copy")[0]
    for ext in (".jpg", ".JPG", ".png", ".PNG"):
        ident = ident.replace(ext, "")
    ident = ident.strip()
    key = ident.lower().strip()
    if key not in leaf_map:
        return f"fallback_{ident}", "not_in_map"
    candidates = leaf_map[key]
    if len(candidates) == 1:
        return candidates[0], "unique"
    for c in candidates:
        if class_name in c:
            return c, "matched_by_class"
    return f"fallback_{ident}", "ambiguous"


def leaf_id_of_path(path, leaf_map):
    p = Path(path)
    return official_leaf_id(p.name, p.parent.name, leaf_map)