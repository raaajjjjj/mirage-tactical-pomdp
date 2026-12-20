use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::fs::File;
use std::io::BufWriter;
use std::path::PathBuf;

use anyhow::{Context, Result};
use awpy::geometry::VisibilityMesh;
use awpy::nav::Nav;
use serde::{Deserialize, Serialize};

const DEFAULT_HALF_FOV_DEG: f32 = 45.0;
const STANDING_EYE_OFFSET_Z: f32 = 64.0;
const CELL_PROBE_OFFSET_Z: f32 = 48.0;
const CLUSTER_RADIUS_UNITS: f32 = 280.0;

#[derive(Copy, Clone, PartialEq)]
struct HeapItem {
    dist: f32,
    node: usize,
}

impl Eq for HeapItem {}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .dist
            .partial_cmp(&self.dist)
            .unwrap_or(Ordering::Equal)
            .then_with(|| self.node.cmp(&other.node))
    }
}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[inline]
fn angle_diff_deg(a: f32, b: f32) -> f32 {
    let mut d = (a - b) % 360.0;
    if d > 180.0 {
        d -= 360.0;
    }
    if d < -180.0 {
        d += 360.0;
    }
    d.abs()
}

#[inline]
fn in_horizontal_fov(
    observer_pos: [f32; 3],
    observer_yaw_deg: f32,
    target_pos: [f32; 3],
    half_fov_deg: f32,
) -> bool {
    let dx = target_pos[0] - observer_pos[0];
    let dy = target_pos[1] - observer_pos[1];
    if dx * dx + dy * dy < 1e-4 {
        return true;
    }
    let target_yaw = dy.atan2(dx).to_degrees();
    angle_diff_deg(observer_yaw_deg, target_yaw) <= half_fov_deg
}

fn dijkstra_from(start: usize, neighbors: &[Vec<(usize, f32)>]) -> Vec<f32> {
    let n = neighbors.len();
    let mut dist = vec![f32::INFINITY; n];
    let mut heap = BinaryHeap::new();
    dist[start] = 0.0;
    heap.push(HeapItem {
        dist: 0.0,
        node: start,
    });

    while let Some(HeapItem { dist: d, node: u }) = heap.pop() {
        if d > dist[u] {
            continue;
        }
        for &(v, w) in &neighbors[u] {
            let nd = d + w;
            if nd < dist[v] {
                dist[v] = nd;
                heap.push(HeapItem { dist: nd, node: v });
            }
        }
    }
    dist
}

#[derive(Debug, Deserialize)]
struct CalloutSpec {
    name: String,
    planes: Vec<[f64; 4]>,
}

#[derive(Debug, Serialize)]
struct MirageGraphArtifact {
    map_name: String,
    num_cells: usize,
    max_deg: usize,
    half_fov_deg: f32,
    standing_eye_offset_z: f32,
    cell_probe_offset_z: f32,
    centroids: Vec<[f32; 3]>,
    radar_coords: Vec<[f32; 2]>,
    deg: Vec<usize>,
    neighbors: Vec<Vec<i32>>,
    neighbor_dist: Vec<Vec<f32>>,
    dist: Vec<Vec<f32>>,
    vis_fov: Vec<Vec<Vec<bool>>>,
    vis_static: Vec<Vec<bool>>,
    callouts: BTreeMap<String, Vec<usize>>,
    site_a_cells: Vec<usize>,
    site_b_cells: Vec<usize>,
    t_spawn_cells: Vec<usize>,
    ct_spawn_cells: Vec<usize>,
}

fn build_cells(nav: &Nav) -> (Vec<[f32; 3]>, Vec<Vec<(usize, f32)>>) {
    let mut sorted_areas: Vec<_> = nav
        .areas
        .iter()
        .filter(|a| !a.corners.is_empty())
        .collect();
    sorted_areas.sort_by_key(|a| a.area_id);

    let mut area_id_to_cell: HashMap<u32, usize> = HashMap::with_capacity(sorted_areas.len());
    let mut cluster_members: Vec<Vec<u32>> = Vec::new();
    let mut cell_centroids: Vec<[f32; 3]> = Vec::new();

    for area in &sorted_areas {
        if area_id_to_cell.contains_key(&area.area_id) {
            continue;
        }
        let seed_c = area.centroid();
        let cell_idx = cluster_members.len();
        let mut members = vec![area.area_id];
        area_id_to_cell.insert(area.area_id, cell_idx);

        let mut sum_w = area.size().max(1.0);
        let mut sum_pos = [
            seed_c[0] * sum_w,
            seed_c[1] * sum_w,
            seed_c[2] * sum_w,
        ];

        let mut queue = vec![area.area_id];
        while let Some(cur_id) = queue.pop() {
            for nbr_id in nav.neighbors(cur_id) {
                if area_id_to_cell.contains_key(&nbr_id) {
                    continue;
                }
                if let Some(nbr_area) = nav.area(nbr_id) {
                    if nbr_area.corners.is_empty() {
                        continue;
                    }
                    let nc = nbr_area.centroid();
                    let dz = (nc[2] - seed_c[2]).abs();
                    if dist3(seed_c, nc) <= CLUSTER_RADIUS_UNITS && dz <= 96.0 {
                        area_id_to_cell.insert(nbr_id, cell_idx);
                        members.push(nbr_id);
                        let w = nbr_area.size().max(1.0);
                        sum_w += w;
                        sum_pos[0] += nc[0] * w;
                        sum_pos[1] += nc[1] * w;
                        sum_pos[2] += nc[2] * w;
                        queue.push(nbr_id);
                    }
                }
            }
        }

        cluster_members.push(members);
        cell_centroids.push([
            sum_pos[0] / sum_w,
            sum_pos[1] / sum_w,
            sum_pos[2] / sum_w,
        ]);
    }

    let n = cell_centroids.len();
    let mut edge_sets: Vec<HashSet<usize>> = vec![HashSet::new(); n];
    for (c_u, members) in cluster_members.iter().enumerate() {
        for &aid in members {
            for nbr_id in nav.neighbors(aid) {
                if let Some(&c_v) = area_id_to_cell.get(&nbr_id) {
                    if c_u != c_v {
                        edge_sets[c_u].insert(c_v);
                        edge_sets[c_v].insert(c_u);
                    }
                }
            }
        }
    }

    let neighbors: Vec<Vec<(usize, f32)>> = edge_sets
        .into_iter()
        .enumerate()
        .map(|(u, set)| {
            let mut list: Vec<(usize, f32)> = set
                .into_iter()
                .map(|v| (v, dist3(cell_centroids[u], cell_centroids[v]).max(1.0)))
                .collect();
            list.sort_by_key(|&(v, _)| v);
            list
        })
        .collect();

    (cell_centroids, neighbors)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let assets_dir = if args.len() > 1 {
        PathBuf::from(&args[1])
    } else {
        PathBuf::from(r"D:\Projects\cs2-hidden-enemy-belief\data\assets")
    };
    let out_path = if args.len() > 2 {
        PathBuf::from(&args[2])
    } else {
        PathBuf::from(r"D:\Projects\mirage-tactical-pomdp\data\mirage_graph.json")
    };

    let nav_path = assets_dir.join("de_mirage.nav");
    let mesh_path = assets_dir.join("de_mirage.mesh");
    let callouts_path = assets_dir.join("callouts.json");

    let nav = Nav::from_file(&nav_path)
        .with_context(|| format!("failed to load {}", nav_path.display()))?;
    let vis_mesh = VisibilityMesh::from_file(&mesh_path)
        .with_context(|| format!("failed to load {}", mesh_path.display()))?;
    let callouts_all: HashMap<String, Vec<CalloutSpec>> =
        serde_json::from_reader(File::open(&callouts_path)?)?;
    let mirage_callouts = callouts_all
        .get("de_mirage")
        .context("missing de_mirage in callouts.json")?;

    let (raw_centroids, raw_adj) = build_cells(&nav);
    let raw_n = raw_centroids.len();

    // Filter to the largest connected component so every cell has deg >= 1 and finite distances.
    let mut visited = vec![false; raw_n];
    let mut best_comp: Vec<usize> = Vec::new();
    for start in 0..raw_n {
        if visited[start] {
            continue;
        }
        let mut comp = Vec::new();
        let mut stack = vec![start];
        visited[start] = true;
        while let Some(u) = stack.pop() {
            comp.push(u);
            for &(v, _) in &raw_adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
        if comp.len() > best_comp.len() {
            best_comp = comp;
        }
    }
    best_comp.sort_unstable();
    let mut old_to_new: HashMap<usize, usize> = HashMap::with_capacity(best_comp.len());
    for (new_idx, &old_idx) in best_comp.iter().enumerate() {
        old_to_new.insert(old_idx, new_idx);
    }

    let centroids: Vec<[f32; 3]> = best_comp.iter().map(|&i| raw_centroids[i]).collect();
    let adj: Vec<Vec<(usize, f32)>> = best_comp
        .iter()
        .map(|&old_u| {
            let mut nbrs: Vec<(usize, f32)> = raw_adj[old_u]
                .iter()
                .filter_map(|&(old_v, w)| old_to_new.get(&old_v).map(|&new_v| (new_v, w)))
                .collect();
            nbrs.sort_by_key(|&(v, _)| v);
            nbrs
        })
        .collect();

    let n = centroids.len();
    let deg: Vec<usize> = adj.iter().map(|nbrs| nbrs.len()).collect();
    let max_deg = *deg.iter().max().unwrap_or(&0);
    println!(
        "Built Mirage cell graph (largest connected component): num_cells={n} (dropped {} isolated), max_deg={max_deg}",
        raw_n - n
    );

    let mut dist = Vec::with_capacity(n);
    for u in 0..n {
        dist.push(dijkstra_from(u, &adj));
    }

    let mut neighbors_padded = vec![vec![-1_i32; max_deg]; n];
    let mut neighbor_dist_padded = vec![vec![0.0_f32; max_deg]; n];
    for (u, nbrs) in adj.iter().enumerate() {
        for (k, &(v, w)) in nbrs.iter().enumerate() {
            neighbors_padded[u][k] = v as i32;
            neighbor_dist_padded[u][k] = w;
        }
    }

    let probes: Vec<[f32; 3]> = centroids
        .iter()
        .map(|c| [c[0], c[1], c[2] + CELL_PROBE_OFFSET_Z])
        .collect();

    let mut vis_static = vec![vec![false; n]; n];
    let mut occluded_buf = vec![false; n];
    for u in 0..n {
        let eye = [
            centroids[u][0],
            centroids[u][1],
            centroids[u][2] + STANDING_EYE_OFFSET_Z,
        ];
        vis_mesh.occluded_into(&[eye], &probes, &mut occluded_buf);
        for v in 0..n {
            vis_static[u][v] = !occluded_buf[v] || u == v;
        }
    }

    let mut vis_fov = vec![vec![vec![false; n]; max_deg]; n];
    for u in 0..n {
        let eye = [
            centroids[u][0],
            centroids[u][1],
            centroids[u][2] + STANDING_EYE_OFFSET_Z,
        ];
        for (k, &(nbr, _)) in adj[u].iter().enumerate() {
            let dx = centroids[nbr][0] - centroids[u][0];
            let dy = centroids[nbr][1] - centroids[u][1];
            let yaw_deg = dy.atan2(dx).to_degrees();
            for v in 0..n {
                if u == v {
                    vis_fov[u][k][v] = true;
                } else if vis_static[u][v]
                    && in_horizontal_fov(eye, yaw_deg, probes[v], DEFAULT_HALF_FOV_DEG)
                {
                    vis_fov[u][k][v] = true;
                }
            }
        }
    }

    let mut callouts_map: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for spec in mirage_callouts {
        let mut matched = Vec::new();
        for (u, c) in centroids.iter().enumerate() {
            let px = c[0] as f64;
            let py = c[1] as f64;
            let pz = (c[2] + 32.0) as f64;
            let inside = spec
                .planes
                .iter()
                .all(|p| p[0] * px + p[1] * py + p[2] * pz <= p[3] + 1e-3);
            if inside {
                matched.push(u);
            }
        }
        callouts_map.insert(spec.name.clone(), matched);
    }

    let site_a_cells = callouts_map.get("BombsiteA").cloned().unwrap_or_default();
    let site_b_cells = callouts_map.get("BombsiteB").cloned().unwrap_or_default();
    let t_spawn_cells = callouts_map.get("TSpawn").cloned().unwrap_or_default();
    let ct_spawn_cells = callouts_map.get("CTSpawn").cloned().unwrap_or_default();

    let radar_coords: Vec<[f32; 2]> = centroids
        .iter()
        .map(|c| [(c[0] + 3230.0) / 5.0, (1713.0 - c[1]) / 5.0])
        .collect();

    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let artifact = MirageGraphArtifact {
        map_name: "de_mirage".to_string(),
        num_cells: n,
        max_deg,
        half_fov_deg: DEFAULT_HALF_FOV_DEG,
        standing_eye_offset_z: STANDING_EYE_OFFSET_Z,
        cell_probe_offset_z: CELL_PROBE_OFFSET_Z,
        centroids,
        radar_coords,
        deg,
        neighbors: neighbors_padded,
        neighbor_dist: neighbor_dist_padded,
        dist,
        vis_fov,
        vis_static,
        callouts: callouts_map,
        site_a_cells,
        site_b_cells,
        t_spawn_cells,
        ct_spawn_cells,
    };

    let writer = BufWriter::new(File::create(&out_path)?);
    serde_json::to_writer(writer, &artifact)?;
    println!(
        "Exported {} (cells={}, max_deg={}, siteA={}, siteB={}, T={}, CT={})",
        out_path.display(),
        artifact.num_cells,
        artifact.max_deg,
        artifact.site_a_cells.len(),
        artifact.site_b_cells.len(),
        artifact.t_spawn_cells.len(),
        artifact.ct_spawn_cells.len(),
    );
    Ok(())
}
