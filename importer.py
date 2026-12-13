"""Convert extracted OSIRIS layouts, netlists and metrics into one CSV per family."""

import csv
import hashlib
import json
from collections import defaultdict
from itertools import combinations, combinations_with_replacement
from pathlib import Path

import gdstk
import numpy as np
from sklearn.model_selection import train_test_split

KINDS = ("nmos", "pmos", "cap", "res", "other")
LAYERS = [(70, 20), (69, 20), (68, 20), (67, 20), (68, 44),
          (69, 44), (67, 44), (71, 20), (70, 44)]


def devices(netlist):
    row, fingers = {}, []
    for line in netlist.read_text().splitlines():
        fields = line.split()
        if not fields or fields[0].startswith(("*", ".")):
            continue
        for field in fields[1:]:
            key, _, value = field.partition("=")
            if key in ("l", "w", "nf", "r"):
                row[f"device__{fields[0]}__{key}"] = float(value.replace("k", "e3"))
                if key == "nf":
                    fingers.append((fields[0], int(value)))

    signature = json.dumps(sorted(fingers), separators=(",", ":"))
    row["finger_signature"] = signature
    row["group_id"] = netlist.parent.name + ":" + hashlib.sha256(signature.encode()).hexdigest()[:16]
    return row


def stats(row, name, values):
    x = np.asarray(values) if values else np.zeros(1)
    for stat, value in zip(("count", "mean", "std", "min", "max"),
                           (len(values), x.mean(), x.std(), x.min(), x.max())):
        row[f"geom__{name}__{stat}"] = value


def geometry(file):
    top, = gdstk.read_gds(file, unit=1e-6).top_level()
    routes = list(top.polygons)
    boxes, kinds = [], []
    for ref in top.references:
        name = ref.cell_name.lower().replace("nfet", "nmos").replace("pfet", "pmos")
        if name.startswith("net_"):  # OTA LPF stores wiring in separate cells.
            routes.extend(ref.get_polygons())
            continue
        kinds.append(next((k for k in KINDS if k in name), "other"))
        # Exclude the OSIRIS boundary and marker layers from device dimensions.
        bounds = np.array([p.bounding_box() for p in ref.get_polygons() if p.layer < 100])
        boxes.append([bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)])

    boxes = np.array(boxes)
    origin = boxes[:, 0].min(axis=0)
    width, height = boxes[:, 1].max(axis=0) - origin
    centers = boxes.mean(axis=1) - origin
    sizes = boxes[:, 1] - boxes[:, 0]
    row = {"geom__component_extent_width_um": width,
           "geom__component_extent_height_um": height,
           "geom__component_extent_area_um2": width * height,
           "geom__component_extent_aspect": width / height,
           "geom__component_bbox_area_sum_um2": np.prod(sizes, axis=1).sum()}

    for kind in KINDS:
        indices = [i for i, k in enumerate(kinds) if k == kind]
        row[f"geom__{kind}__count"] = len(indices)
        for attr, values in zip(("cx", "cy", "width", "height"), (*centers.T, *sizes.T)):
            stats(row, f"{kind}__{attr}_um", values[indices].tolist())

    distances = defaultdict(list)
    for i, j in combinations(range(len(kinds)), 2):
        distance = np.hypot(*(centers[i] - centers[j]))
        distances["all_pair"].append(distance)
        distances["_".join(sorted((kinds[i], kinds[j])))].append(distance)
    stats(row, "all_pair_distance_um", distances["all_pair"])
    for pair in combinations_with_replacement(KINDS, 2):
        key = "_".join(sorted(pair))
        stats(row, f"{key}_distance_um", distances[key])

    layers = defaultdict(lambda: [0, 0.0, 0.0])
    for p in routes:
        totals = layers[p.layer, p.datatype]
        totals[0] += 1
        totals[1] += p.area()
        totals[2] += p.perimeter()
    for layer, datatype in LAYERS:
        count, area, perimeter = layers[layer, datatype]
        prefix = f"geom__top_layer_{layer}_{datatype}__polygon_"
        row[prefix + "count"] = count or 0.0  # Match the CSV's fill value for absent layers.
        row[prefix + "area_sum_um2"] = area
        row[prefix + "perimeter_sum_um"] = perimeter
    return row


def process(root, family, output):
    data = root / "data"
    netlists = {}
    for instance in sorted(family.glob("*/")):
        net = root / "netlists" / family.name / (instance.name + ".sp")
        if net.is_file():
            netlists[instance.name] = devices(net)

    groups = sorted({row["group_id"] for row in netlists.values()})
    train, held = train_test_split(groups, test_size=0.30, random_state=42)
    val, test = train_test_split(sorted(held), test_size=0.50, random_state=43)
    split = dict.fromkeys(train, "train") | dict.fromkeys(val, "validation") | dict.fromkeys(test, "test")

    written = skipped = 0
    with output.open("w", newline="") as f:
        for file in sorted(family.glob("*/variant_*/*.gds")):
            key = file.parent.relative_to(data / "layouts")
            name, instance, variant = key.parts
            metrics = data / "metrics" / key
            if instance not in netlists or not (metrics / "pex_score.npy").is_file():
                skipped += 1
                continue

            device = netlists[instance]
            pex = np.load(metrics / "pex_score.npy")[:, 2]
            moves = data / "metadata" / key / "moves.npy"
            sim = root.name + f"/data/simulations/{key}/{instance}"
            row = {
                "id": str(key), "circuit_family": name, "circuit_instance": instance, "variant": variant,
                "stored_area": np.load(metrics / "area.npy").item(),
                "layout_member": str(file.relative_to(root.parent)),
                "netlist_member": f"{root.name}/netlists/{name}/{instance}.sp",
                "moves_member": str(moves.relative_to(root.parent)) if moves.exists() else "",
                "simulation_pre_member": sim + "_pre.csv", "simulation_post_member": sim + "_post.csv",
                "pex_1": pex[0], "pex_2": pex[1], "pex_3": pex[2],
                **device, "split": split[device["group_id"]], **geometry(file)
            }
            if written == 0:
                writer = csv.DictWriter(f, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            written += 1
    print(f"{family.name}: {written} layouts, {skipped} missing netlist or PEX")


if __name__ == "__main__":
    root = Path.home() / "Downloads/Osiris_Dataset"
    for family in sorted((root / "data/layouts").glob("*/")):
        output = Path(__file__).resolve().parent / f"{family.name}_features.csv"
        if output.exists():
            print(f"Keeping existing {output.name}")
            continue
        temp = output.with_suffix(".csv.tmp")
        process(root, family, temp)
        temp.replace(output)