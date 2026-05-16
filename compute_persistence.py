import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from persistent_homology_v1 import (
    BettiZero,
    compute_intervals,
    compute_n_largest_bars,
    octahedron_directions,
)


def read_csv(path):
    """
        The edges and vertices are stored as csv files.
    """
    with open(path, newline="") as f:
        reader = csv.reader(f)
        output = []
        for row in reader:
            values = []
            for value in row:
                if len(row) == 3:
                    values.append(float(value))
                elif len(row) == 2:
                    values.append(int(value))
            output.append(values)
        return output


def get_subfolders(path):
    """Return a sorted list of names of all subdirectories in the given path."""
    return sorted(
        name for name in os.listdir(path)
        if os.path.isdir(os.path.join(path, name))
    )


def load_vertices_edges(mesh_folder_path, mesh_folder):
    folder_path = Path(mesh_folder_path) / mesh_folder
    verts = read_csv(folder_path / "vertices.csv")
    edges = read_csv(folder_path / "edges.csv")
    return verts, edges


def process_direction(direction, vertices, edges):
    bz = BettiZero(direction, vertices, edges)
    comps, mergers, verts, births = bz.compute_persistence()
    intervals = compute_intervals(births, mergers)
    bars = compute_n_largest_bars(intervals, 5)
    return bars

def process_direction_chunk(mesh_folder, root, direction_items):
    vertices, edges = load_vertices_edges(root, mesh_folder)

    results = []

    for direction_index, direction in direction_items:
        largest_bars = process_direction(direction, vertices, edges)

        for bar in largest_bars:
            results.append((direction_index, bar[1] - bar[0]))

    return mesh_folder, results


def process_mesh(mesh_folder, root, directions):
    vertices, edges = load_vertices_edges(root, mesh_folder)

    mesh_data = []

    for direction in directions:
        largest_bars = process_direction(direction, vertices, edges)

        for bar in largest_bars:
            mesh_data.append(bar[1] - bar[0])

    return mesh_folder, mesh_data


def main():
    parser = argparse.ArgumentParser(
        description="Basic Executor for Persistent Homology"
    )
    parser.add_argument(
        "--source-dir",
        default="./meshes",
        help="Path to the mesh folders",
    )
    parser.add_argument(
        "--output-dir",
        default="output.json",
        help="Output JSON for results",
    )
    parser.add_argument(
        "--directions",
        default=octahedron_directions(),
        help="Directions for PHT",
    )
    parser.add_argument(
        "--processing-function",
        default="",
        help="Function that will be used for processing data",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of worker processes (default: os.cpu_count())",
    )
    args = parser.parse_args()

    root = Path(args.source_dir)

    meshes = get_subfolders(root)
    directions = list(args.directions)
    direction_items = list(enumerate(directions))
       
    tasks = []

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for mesh in meshes:
            for direction_item in direction_items:
                future = executor.submit(
                    process_direction_chunk,
                    mesh,
                    str(root),
                    [direction_item],
                )
                tasks.append(future)

        json_data = {}

        for future in as_completed(tasks):
            mesh, results = future.result()

            if mesh not in json_data:
                json_data[mesh] = []

            json_data[mesh].extend(results)
            
    for mesh, values in json_data.items():
        values.sort(key=lambda item: item[0])
        json_data[mesh] = [value for _, value in values]

    with open(args.output_dir, "w") as fp:
        json.dump(json_data, fp, indent=2)
            
    print(f"Wrote {args.output_dir}")

if __name__ == "__main__":
    main()
