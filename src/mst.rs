use std::convert::TryFrom;
use std::mem::MaybeUninit;
use std::ops::{AddAssign, Div, DivAssign};

use itertools::Itertools;
use ndarray::{Array1, ArrayView1, ArrayView2};
use num_traits::{float::FloatCore, FromPrimitive};
use petal_neighbors::distance::Metric;
use petal_neighbors::BallTree;
use rayon::prelude::*;

use crate::union_find::TreeUnionFind;

#[inline]
fn scaled_mreach<A: FloatCore>(distance: A, alpha: A, core_a: A, core_b: A) -> A {
    let mut mreach = distance / alpha;
    if core_a > mreach {
        mreach = core_a;
    }
    if core_b > mreach {
        mreach = core_b;
    }
    mreach
}

#[inline]
fn mreach_from_rdist<A: FloatCore, M: Metric<A> + ?Sized>(
    metric: &M,
    rdist: A,
    core_max: A,
    core_max_rdist: A,
) -> (A, A) {
    if core_max_rdist.is_finite() && rdist < core_max_rdist {
        (core_max, core_max_rdist)
    } else {
        let d = metric.rdistance_to_distance(rdist);
        if core_max >= d {
            (core_max, core_max_rdist)
        } else {
            (d, rdist)
        }
    }
}

/// Computes an MST using Prim's algorithm.
///
/// Edge `(i, j)` has mutual reachability weight
/// `max(core(i), core(j), distance(i, j) / alpha)` for positive finite `alpha`.
/// Core distances are not scaled by `alpha`.
#[allow(clippy::needless_pass_by_value)] // Silences clippy warning. TODO: Update the parameter type to [`ArrayRef`](https://docs.rs/ndarray/latest/ndarray/struct.ArrayRef.html).
pub fn mst_linkage<A: FloatCore, M: Metric<A> + ?Sized>(
    input: ArrayView2<A>,
    metric: &M,
    core_distances: ArrayView1<A>,
    alpha: A,
) -> Array1<(usize, usize, A)> {
    let nrows = input.nrows();

    assert_eq!(
        nrows,
        core_distances.len(),
        "dimensions of distance_metric and core_distances should match"
    );

    if nrows == 0 {
        // If there are no input points, return an empty MST.
        return Array1::from_vec(vec![]);
    }

    if nrows == 1 {
        // If there is only one input point, return a single edge with zero distance.
        return Array1::from_vec(vec![(0, 0, A::zero())]);
    }

    assert!(
        alpha > A::zero() && alpha.is_finite(),
        "alpha must be positive and finite"
    );

    let mut mst = Array1::<(usize, usize, A)>::uninit(nrows - 1);
    let mut unvisited: Vec<usize> = (1..nrows).collect();
    let mut cur = 0;
    // edge uv: shortest_edges[v] = (mreachability_as_||uv||, u)
    // shortest as in shortest edges to v among all nodes currently in tree
    let zero = A::zero();
    let mut shortest_edges: Vec<(A, usize)> = vec![(zero, usize::MAX); nrows];
    let scale_by_alpha = alpha != A::one();
    let core_rdist: Vec<A> = if scale_by_alpha {
        Vec::new()
    } else {
        core_distances
            .iter()
            .map(|&d| metric.distance_to_rdistance(d))
            .collect()
    };
    let mut shortest_rdist: Vec<A> = if scale_by_alpha {
        Vec::new()
    } else {
        vec![zero; nrows]
    };

    for i in 0..nrows - 1 {
        let core_cur = core_distances[cur];
        let core_cur_rdist = if scale_by_alpha {
            zero
        } else {
            core_rdist[cur]
        };
        let row_cur = input.row(cur);

        // next edge to add to tree
        let mut source: usize = 0;
        let mut next: usize = 0;
        let mut next_pos: Option<usize> = None;
        let mut distance = zero;

        for (pos, &j) in unvisited.iter().enumerate() {
            let right = shortest_edges[j];
            let right_present = right.1 != usize::MAX;
            let core_j = core_distances[j];
            let core_max = if core_j > core_cur { core_j } else { core_cur };

            // mreach(cur, j) >= max(core_cur, core_j), so if core_max >= right.0,
            // edge (cur, j) cannot improve an existing shortest_edges[j].
            let mut best = right;
            if !right_present || core_max < right.0 {
                if scale_by_alpha {
                    let d = metric.distance(&row_cur, &input.row(j)) / alpha;
                    let mreach = if core_max > d { core_max } else { d };
                    if !right_present || mreach < right.0 {
                        best = (mreach, cur);
                        shortest_edges[j] = best;
                    }
                } else {
                    let rdist = metric.rdistance(&row_cur, &input.row(j));
                    let right_rdist = shortest_rdist[j];
                    if !(right_present && right_rdist > zero && rdist > right_rdist) {
                        let core_max_rdist = if core_j > core_cur {
                            core_rdist[j]
                        } else {
                            core_cur_rdist
                        };
                        let (mreach, mreach_rdist) =
                            mreach_from_rdist(metric, rdist, core_max, core_max_rdist);
                        if !right_present || mreach < right.0 {
                            best = (mreach, cur);
                            shortest_edges[j] = best;
                            shortest_rdist[j] = mreach_rdist;
                        }
                    }
                }
            }

            if next_pos.is_none() || best.0 < distance {
                distance = best.0;
                source = best.1;
                next = j;
                next_pos = Some(pos);
            }
        }

        mst[i] = MaybeUninit::new((source, next, distance)); // check MaybeUninit usage!
        unvisited.remove(next_pos.expect("unvisited point should have a candidate"));
        cur = next;
    }

    unsafe { mst.assume_init() }
}

pub fn condense_mst<A: FloatCore + Div>(
    mst: &[(usize, usize, A, usize)],
    min_cluster_size: usize,
) -> Vec<(usize, usize, A, usize)> {
    // min_parent gives the number of points in the hierarchy
    let n = mst
        .iter()
        .map(|(parent, _, _, _)| *parent)
        .min()
        .unwrap_or(0);

    // max_parent gives the number of clusters in the hierarchy
    let max_parent = mst
        .iter()
        .map(|(parent, _, _, _)| *parent)
        .max()
        .unwrap_or(0);

    let mut result: Vec<(usize, usize, A, usize)> = Vec::new();

    // Start with every node having the root label
    let mut label = vec![n; max_parent + 1];

    // Keep the minimum density level of cluster formations w.r.t. the minimum cluster size
    let mut lambda = vec![A::max_value(); max_parent + 1];

    // Top down pass to relabel the nodes w.r.t. the minimum cluster size
    let mut next_label: usize = n + 1;
    for ((parent, eps), edges) in &mst
        .iter()
        .rev()
        .chunk_by(|(parent, _, eps, _)| (*parent, *eps))
    {
        let edges = edges
            .map(|(_, child, _, child_size)| (*child, *child_size))
            .collect::<Vec<_>>();

        // Update the lambda value for the parent cluster
        let parent_size = edges
            .iter()
            .map(|(_, child_size)| *child_size)
            .sum::<usize>();
        if parent_size >= min_cluster_size {
            lambda[parent] = if eps > A::zero() {
                A::one() / eps
            } else {
                A::max_value()
            };
        }

        // Partition the children into new clusters and non-clusters
        let (mut new_clusters, mut non_clusters): (Vec<_>, Vec<_>) = edges
            .into_iter()
            .partition(|&(_, child_size)| child_size >= min_cluster_size);

        // If the parent is not splitting into 2 or more new clusters,
        // then parent is shrinking, so no need to create a new label
        if new_clusters.len() <= 1 {
            non_clusters.extend_from_slice(&new_clusters);
            new_clusters.clear();
        }

        // Assigning new labels to the child clusters
        for (child, child_size) in new_clusters {
            label[child] = next_label;
            result.push((label[parent], next_label, lambda[parent], child_size));
            next_label += 1;
        }

        // Propogate the parent's label and lambda to the non-cluster children:
        for (child, child_size) in non_clusters {
            label[child] = label[parent];
            lambda[child] = lambda[parent];
            if child_size == 1 {
                // The child is a single point, add it to the result
                result.push((label[parent], child, lambda[parent], child_size));
            }
        }
    }
    result
}

/// Computes an MST using Borůvka's algorithm with Ball Tree pruning.
///
/// Uses the same alpha-scaled mutual reachability weight as [`mst_linkage`].
#[allow(dead_code)]
pub struct Boruvka<'a, A, M>
where
    A: FloatCore,
    M: Metric<A>,
{
    db: BallTree<'a, A, M>,
    min_samples: usize,
    alpha: A,
    candidates: Candidates<A>,
    components: Components,
    core_distances: Array1<A>,
    bounds: Vec<Option<A>>,
    mst: Vec<(usize, usize, A)>,
}

#[allow(dead_code)]
impl<'a, A, M> Boruvka<'a, A, M>
where
    A: FloatCore + AddAssign + DivAssign + FromPrimitive + Sync + Send,
    M: Metric<A> + Sync + Send,
{
    pub fn new(db: BallTree<'a, A, M>, min_samples: usize, alpha: A) -> Self {
        assert!(
            alpha > A::zero() && alpha.is_finite(),
            "alpha must be positive and finite"
        );
        let mut candidates = Candidates::new(db.points.nrows());
        let components = Components::new(db.nodes.len(), db.points.nrows());
        let bounds = vec![None; db.nodes.len()];
        let core_distances = compute_core_distances(&db, min_samples, alpha, &mut candidates);
        let mst = Vec::with_capacity(db.points.nrows() - 1);
        Boruvka {
            db,
            min_samples,
            alpha,
            candidates,
            components,
            core_distances,
            bounds,
            mst,
        }
    }

    pub fn min_spanning_tree(mut self) -> Array1<(usize, usize, A)> {
        let mut num_components = self.update_components();

        while num_components > 1 {
            self.traversal(0, 0);
            num_components = self.update_components();
        }
        Array1::from_vec(self.mst)
    }

    fn update_components(&mut self) -> usize {
        let components = self.components.get_current();
        for i in components {
            let Some((src, sink, dist)) = self.candidates.get(i) else {
                continue;
            };

            if self.components.add(src, sink).is_none() {
                self.candidates.reset(i);
                continue;
            }

            self.candidates.reset(i);

            self.mst.push((src, sink, dist));

            if self.mst.len() == self.db.num_points() - 1 {
                return self.components.len();
            }
        }
        self.components.update_points();
        for n in (0..self.db.num_nodes()).rev() {
            match self.db.children_of(n) {
                None => {
                    let mut points = self
                        .db
                        .points_of(n)
                        .iter()
                        .map(|i| self.components.point[*i]);
                    let pivot = points.next().expect("empty node");
                    if points.all(|c| c == pivot) {
                        self.components.node[n] =
                            u32::try_from(pivot).expect("overflow components");
                    }
                }
                Some((left, right)) => {
                    if self.components.node[left] == self.components.node[right]
                        && self.components.node[left] != u32::MAX
                    {
                        self.components.node[n] = self.components.node[left];
                    }
                }
            }
        }
        self.reset_bounds();
        self.components.len()
    }

    #[inline]
    fn should_prune(&self, query: usize, reference: usize) -> bool {
        // prune when min mreachability(query, ref) >= bound_query.
        // mreachability(i, j) >= distance(i, j) / alpha, so the node distance
        // lower bound must be scaled by alpha before comparing it with the
        // candidate bound.
        if let Some(bound) = self.bounds[query] {
            let node_dist = self.db.node_distance_lower_bound(query, reference);
            let lower = if self.alpha == A::one() {
                node_dist
            } else {
                node_dist / self.alpha
            };
            if lower >= bound {
                return true;
            }
        }
        // prune when query and ref are in the same component
        self.components.node[query] == self.components.node[reference]
            && self.components.node[query] != u32::MAX
    }

    fn traversal(&mut self, query: usize, reference: usize) {
        if self.should_prune(query, reference) {
            return;
        }

        let query_children = self.db.children_of(query);
        let ref_children = self.db.children_of(reference);
        match (
            query_children,
            ref_children,
            self.db.compare_nodes(query, reference),
        ) {
            (None, None, _) => {
                let mut upper: Option<A> = Some(A::zero());
                for &i in self.db.points_of(query) {
                    let c1 = self.components.point[i];
                    let mut candidate = self.candidates.weight(c1);
                    // mreach(i, j) >= core_i > candidate[c1]
                    // i.e. current best candidate for component c1 => prune
                    if let Some(weight) = candidate {
                        if self.core_distances[i] > weight {
                            continue;
                        }
                    }
                    for &j in self.db.points_of(reference) {
                        let c2 = self.components.point[j];
                        // mreach(i, j) >= core_j > candidate[c1] => prune
                        // i, j in the same component => prune
                        if c1 == c2 {
                            continue;
                        }
                        if let Some(weight) = candidate {
                            if self.core_distances[j] > weight {
                                continue;
                            }
                        }

                        let mut mreach = self
                            .db
                            .metric
                            .distance(&self.db.points.row(i), &self.db.points.row(j));
                        if self.alpha != A::one() {
                            mreach /= self.alpha;
                        }
                        if self.core_distances[j] > mreach {
                            mreach = self.core_distances[j];
                        }
                        if self.core_distances[i] > mreach {
                            mreach = self.core_distances[i];
                        }

                        if candidate.is_none_or(|weight| mreach < weight) {
                            self.candidates.update(c1, (i, j, mreach));
                            candidate = Some(mreach);
                        }
                    }
                    upper = match (upper, candidate) {
                        (Some(current), Some(weight)) => {
                            Some(if weight > current { weight } else { current })
                        }
                        _ => None,
                    };
                }

                // Use only the upper bound (max candidate distance) for
                // simplicity and performance.
                if bound_is_tighter(upper, self.bounds[query]) {
                    self.bounds[query] = upper;
                    let mut cur = query;
                    while cur > 0 {
                        let p = (cur - 1) / 2;
                        let new_bound = self.bound(p);
                        if !bound_is_tighter(new_bound, self.bounds[p]) {
                            break;
                        }
                        self.bounds[p] = new_bound;
                        cur = p;
                    }
                }
            }
            (None, Some((left, right)), _)
            | (_, Some((left, right)), Some(std::cmp::Ordering::Less)) => {
                let left_bound = self.db.node_distance_lower_bound(query, left);
                let right_bound = self.db.node_distance_lower_bound(query, right);

                if left_bound < right_bound {
                    self.traversal(query, left);
                    self.traversal(query, right);
                } else {
                    self.traversal(query, right);
                    self.traversal(query, left);
                }
            }
            (Some((left, right)), _, _) => {
                let left_bound = self.db.node_distance_lower_bound(reference, left);
                let right_bound = self.db.node_distance_lower_bound(reference, right);
                if left_bound < right_bound {
                    self.traversal(left, reference);
                    self.traversal(right, reference);
                } else {
                    self.traversal(right, reference);
                    self.traversal(left, reference);
                }
            }
        }
    }

    fn reset_bounds(&mut self) {
        self.bounds.iter_mut().for_each(|v| *v = None);
    }

    #[inline]
    fn bound(&self, parent: usize) -> Option<A> {
        let left = 2 * parent + 1;
        let right = left + 1;

        // Use only upper bound (max of children)
        match (self.bounds[left], self.bounds[right]) {
            (Some(left_bound), Some(right_bound)) => Some(if left_bound > right_bound {
                left_bound
            } else {
                right_bound
            }),
            _ => None,
        }
    }
}

#[inline]
fn bound_is_tighter<A: FloatCore>(new: Option<A>, current: Option<A>) -> bool {
    match (new, current) {
        (Some(new_bound), Some(current_bound)) => new_bound < current_bound,
        (Some(_), None) => true,
        _ => false,
    }
}

// core_distances: distance of center to min_samples' closest point (including the center).
fn compute_core_distances<A, M>(
    db: &BallTree<A, M>,
    min_samples: usize,
    alpha: A,
    candidates: &mut Candidates<A>,
) -> Array1<A>
where
    A: AddAssign + DivAssign + FromPrimitive + FloatCore + Sync + Send,
    M: Metric<A> + Sync + Send,
{
    let nrows = db.points.nrows();
    let mut knn_indices = vec![0; nrows * min_samples];
    let mut core_distances = vec![A::zero(); nrows];
    let rows: Vec<(usize, (&mut [usize], &mut A))> = knn_indices
        .chunks_mut(min_samples)
        .zip(core_distances.iter_mut())
        .enumerate()
        .collect();
    rows.into_par_iter().for_each(|(i, (indices, dist))| {
        let row = db.points.row(i);
        let (idx, d) = db.query(&row, min_samples);
        indices.clone_from_slice(&idx);
        *dist = *d.last().expect("ball tree query failed");
    });

    let scale_distance = alpha < A::one();
    knn_indices
        .chunks_exact(min_samples)
        .enumerate()
        .for_each(|(n, row)| {
            let core_n = core_distances[n];
            let row_n = db.points.row(n);
            for &val in row.iter().skip(1).rev() {
                if core_distances[val] <= core_n {
                    let optimal = if scale_distance {
                        let distance = db.metric.distance(&row_n, &db.points.row(val));
                        let mreach = scaled_mreach(distance, alpha, core_n, core_distances[val]);
                        mreach <= core_n
                    } else {
                        // For alpha >= 1, a kNN witness has distance <= core_n
                        // and distance / alpha <= core_n, so its edge attains
                        // the core-distance lower bound.
                        true
                    };
                    if optimal {
                        candidates.update(n, (n, val, core_n));
                    }
                }
            }
        });

    Array1::from_vec(core_distances)
}

#[allow(dead_code)]
struct Candidates<A> {
    points: Vec<u32>,
    neighbors: Vec<u32>,
    distances: Vec<A>,
}

#[allow(dead_code)]
impl<A: FloatCore> Candidates<A> {
    fn new(n: usize) -> Self {
        // define max_value as NULL
        let neighbors = vec![u32::MAX; n];
        // define max_value as NULL
        let points = vec![u32::MAX; n];
        let distances = vec![A::zero(); n];
        Self {
            points,
            neighbors,
            distances,
        }
    }

    fn weight(&self, i: usize) -> Option<A> {
        if self.is_undefined(i) {
            None
        } else {
            Some(self.distances[i])
        }
    }

    fn get(&self, i: usize) -> Option<(usize, usize, A)> {
        if self.is_undefined(i) {
            None
        } else {
            Some((
                usize::try_from(self.points[i]).expect("fail to convert points"),
                usize::try_from(self.neighbors[i]).expect("fail to convert neighbor"),
                self.distances[i],
            ))
        }
    }

    fn update(&mut self, i: usize, val: (usize, usize, A)) {
        self.distances[i] = val.2;
        self.points[i] = u32::try_from(val.0).expect("candidate index overflow");
        self.neighbors[i] = u32::try_from(val.1).expect("candidate index overflow");
    }

    fn reset(&mut self, i: usize) {
        self.points[i] = u32::MAX;
        self.neighbors[i] = u32::MAX;
        self.distances[i] = A::zero();
    }

    fn is_undefined(&self, i: usize) -> bool {
        self.points[i] == u32::MAX || self.neighbors[i] == u32::MAX
    }
}

#[allow(dead_code)]
struct Components {
    point: Vec<usize>,
    node: Vec<u32>,
    uf: TreeUnionFind,
}

#[allow(dead_code)]
impl Components {
    fn new(m: usize, n: usize) -> Self {
        // each point started as its own component.
        let point = (0..n).collect();
        // the component of the node is concluded when
        // all the enclosed points are in the same component
        let node = vec![u32::MAX; m];
        let uf = TreeUnionFind::new(n);
        Self { point, node, uf }
    }

    fn add(&mut self, src: usize, sink: usize) -> Option<()> {
        let current_src = self.uf.find(src);
        let current_sink = self.uf.find(sink);
        if current_src == current_sink {
            return None;
        }
        self.uf.union(current_src, current_sink);
        Some(())
    }

    fn update_points(&mut self) {
        for i in 0..self.point.len() {
            self.point[i] = self.uf.find(i);
        }
    }

    fn get_current(&self) -> Vec<usize> {
        self.uf.components()
    }

    fn len(&self) -> usize {
        self.uf.num_components()
    }
}

mod test {

    #[test]
    fn condense_mst() {
        // Given the following hierarchy of 7 points:
        //             12
        //           /    \        <-- eps = 8.0
        //         10       11
        //        /  \      / \    <-- eps = 4.0
        //       7    8    9   6
        //      /|    |\   |\      <-- eps = 2.0
        //     0 1    2 3  4 5

        let mst = vec![
            (7, 0, 2., 1),
            (7, 1, 2., 1),
            (8, 2, 2., 1),
            (8, 3, 2., 1),
            (9, 4, 2., 1),
            (9, 5, 2., 1),
            (10, 7, 4., 2),
            (10, 8, 4., 2),
            (11, 9, 4., 2),
            (11, 6, 4., 1),
            (12, 10, 8., 4),
            (12, 11, 8., 3),
        ];
        let min_cluster_size = 3;

        // Condensing the hierarchy based on the minimum cluster size = 3 should yield:
        //             7
        //           /   \
        //         9       8
        //       // \\    /|\
        //      0 1 3 4  4 5 6

        let condensed = super::condense_mst(&mst, min_cluster_size);
        assert_eq!(
            condensed,
            vec![
                (7, 8, 1. / 8., 3),
                (7, 9, 1. / 8., 4),
                (8, 6, 1. / 4., 1),
                (8, 5, 1. / 4., 1),
                (8, 4, 1. / 4., 1),
                (9, 3, 1. / 4., 1),
                (9, 2, 1. / 4., 1),
                (9, 1, 1. / 4., 1),
                (9, 0, 1. / 4., 1),
            ]
        );
    }

    #[test]
    fn mst_linkage() {
        use ndarray::{arr1, arr2};
        use petal_neighbors::distance::Euclidean;
        //  0, 1, 2, 3, 4, 5, 6
        // {A, B, C, D, E, F, G}
        // {AB = 7, AD = 5,
        //  BC = 8, BD = 9, BE = 7,
        //  CB = 8, CE = 5,
        //  DB = 9, DE = 15, DF = 6,
        //  EF = 8, EG = 9
        //  FG = 11}
        let input = arr2(&[
            [0., 0.],
            [7., 0.],
            [15., 0.],
            [0., -5.],
            [15., -5.],
            [7., -7.],
            [15., -14.],
        ]);
        let core_distances = arr1(&[5., 7., 5., 5., 5., 6., 9.]);
        let mst = super::mst_linkage(
            input.view(),
            &Euclidean::default(),
            core_distances.view(),
            1.,
        );
        let answer = arr1(&[
            (0, 3, 5.),
            (0, 1, 7.),
            (1, 5, 7.),
            (1, 2, 8.),
            (2, 4, 5.),
            (4, 6, 9.),
        ]);
        assert_eq!(mst, answer);
    }

    #[test]
    fn boruvka() {
        use ndarray::{arr1, arr2};
        use petal_neighbors::{distance::Euclidean, BallTree};

        let input = arr2(&[
            [0., 0.],
            [7., 0.],
            [15., 0.],
            [0., -5.],
            [15., -5.],
            [7., -7.],
            [15., -14.],
        ]);

        let db = BallTree::new(input, Euclidean::default()).unwrap();
        let boruvka = super::Boruvka::new(db, 2, 1.0);
        let mst = boruvka.min_spanning_tree();

        let answer = arr1(&[
            (0, 3, 5.0),
            (1, 0, 7.0),
            (2, 4, 5.0),
            (5, 1, 7.0),
            (6, 4, 9.0),
            (1, 2, 8.0),
        ]);
        assert_eq!(answer, mst);
    }

    /// Verifies that Boruvka and Prim's algorithms compute consistent MSTs.
    #[test]
    fn boruvka_prim_mst_consistency() {
        use ndarray::Array2;
        use petal_neighbors::distance::Euclidean;
        use petal_neighbors::BallTree;

        // Generate a dataset to trigger the bug in issue #69. The bug requires
        // specific tree structure conditions where all points in a leaf node
        // get skipped.
        let n_points = 4530;
        let n_dims = 12;
        let min_samples = 15;

        // Generate deterministic pseudo-random data using a simple LCG
        let mut seed: u64 = 42;
        let mut data_vec = Vec::with_capacity(n_points * n_dims);
        for _ in 0..(n_points * n_dims) {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            #[allow(clippy::cast_precision_loss)]
            let val = (seed >> 33) as f64 / (1u64 << 31) as f64 * 20.0 - 10.0;
            data_vec.push(val);
        }

        let data: Array2<f64> =
            Array2::from_shape_vec((n_points, n_dims), data_vec).expect("valid shape");

        let metric = Euclidean::default();

        // Compute MST using Boruvka
        let db_boruvka = BallTree::new(data.view(), metric.clone()).expect("non-empty array");
        let boruvka = super::Boruvka::new(db_boruvka, min_samples, 1.0);
        let mst_boruvka = boruvka.min_spanning_tree();
        let weight_boruvka: f64 = mst_boruvka.iter().map(|(_, _, w)| *w).sum();

        // Compute MST using Prim (mst_linkage)
        let db_prim = BallTree::new(data.view(), metric.clone()).expect("non-empty array");
        let core_distances = ndarray::Array1::from_vec(
            data.rows()
                .into_iter()
                .map(|r| {
                    db_prim
                        .query(&r, min_samples)
                        .1
                        .last()
                        .copied()
                        .expect("at least one point")
                })
                .collect(),
        );
        let mst_prim = super::mst_linkage(data.view(), &metric, core_distances.view(), 1.0);
        let weight_prim: f64 = mst_prim.iter().map(|(_, _, w)| *w).sum();

        // Both algorithms should produce MSTs with the same total weight.
        // The MST is unique when all edge weights are distinct, but even with
        // ties, the total weight should be identical.
        assert!(
            (weight_boruvka - weight_prim).abs() < 1e-10,
            "MST weights differ: Boruvka={weight_boruvka}, Prim={weight_prim}"
        );
    }

    /// Dataset is large enough to exercise tree pruning.
    #[test]
    fn boruvka_prim_alpha_mst_consistency() {
        use ndarray::Array2;
        use petal_neighbors::distance::Euclidean;
        use petal_neighbors::BallTree;

        let n_points = 1024;
        let n_dims = 8;
        let min_samples = 15;

        let mut seed: u64 = 42;
        let mut data_vec = Vec::with_capacity(n_points * n_dims);
        for _ in 0..(n_points * n_dims) {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            #[allow(clippy::cast_precision_loss)]
            let val = (seed >> 33) as f64 / (1u64 << 31) as f64 * 20.0 - 10.0;
            data_vec.push(val);
        }
        let data: Array2<f64> =
            Array2::from_shape_vec((n_points, n_dims), data_vec).expect("valid shape");
        let metric = Euclidean::default();

        let db_prim = BallTree::new(data.view(), metric.clone()).expect("non-empty array");
        let core_distances = ndarray::Array1::from_vec(
            data.rows()
                .into_iter()
                .map(|r| {
                    db_prim
                        .query(&r, min_samples)
                        .1
                        .last()
                        .copied()
                        .expect("at least one point")
                })
                .collect(),
        );

        for alpha in [0.5, 1.0, 2.0] {
            let db_boruvka = BallTree::new(data.view(), metric.clone()).expect("non-empty array");
            let boruvka = super::Boruvka::new(db_boruvka, min_samples, alpha);
            let mst_boruvka = boruvka.min_spanning_tree();
            let weight_boruvka: f64 = mst_boruvka.iter().map(|(_, _, w)| *w).sum();

            let mst_prim = super::mst_linkage(data.view(), &metric, core_distances.view(), alpha);
            let weight_prim: f64 = mst_prim.iter().map(|(_, _, w)| *w).sum();

            // Tied edge choices may differ, but all MSTs have the same total weight.
            assert!(
                (weight_boruvka - weight_prim).abs() < 1e-8,
                "MST weights differ at alpha={alpha}: Boruvka={weight_boruvka}, Prim={weight_prim}"
            );
        }
    }

    #[test]
    fn boruvka_alpha_scaling_joining_weight() {
        use ndarray::{arr1, arr2};
        use petal_neighbors::distance::Euclidean;
        use petal_neighbors::BallTree;

        let input: ndarray::Array2<f64> = arr2(&[[0.0], [1.0], [7.0], [8.0]]);
        let metric = Euclidean::default();
        let core_distances = arr1(&[1.0_f64, 1.0, 1.0, 1.0]);

        for (alpha, expected_join) in [(0.5_f64, 12.0), (1.0, 6.0), (2.0, 3.0)] {
            let db = BallTree::new(input.view(), metric.clone()).expect("non-empty array");
            let mst_boruvka = super::Boruvka::new(db, 2, alpha).min_spanning_tree();
            let joining_boruvka: Vec<_> = mst_boruvka
                .iter()
                .copied()
                .filter(|&(i, j, _)| (i < 2) != (j < 2))
                .collect();
            assert_eq!(joining_boruvka.len(), 1);
            assert!(
                (joining_boruvka[0].2 - expected_join).abs() < 1e-12,
                "Boruvka alpha={alpha}: expected joining weight {expected_join}, got {}",
                joining_boruvka[0].2
            );

            let mst_prim = super::mst_linkage(input.view(), &metric, core_distances.view(), alpha);
            let joining_prim: Vec<_> = mst_prim
                .iter()
                .copied()
                .filter(|&(i, j, _)| (i < 2) != (j < 2))
                .collect();
            assert_eq!(joining_prim.len(), 1);
            assert!(
                (joining_prim[0].2 - expected_join).abs() < 1e-12,
                "Prim alpha={alpha}: expected joining weight {expected_join}, got {}",
                joining_prim[0].2
            );

            let weight_boruvka: f64 = mst_boruvka.iter().map(|(_, _, w)| *w).sum();
            let weight_prim: f64 = mst_prim.iter().map(|(_, _, w)| *w).sum();
            assert!(
                (weight_boruvka - weight_prim).abs() < 1e-12,
                "MST weights differ at alpha={alpha}: Boruvka={weight_boruvka}, Prim={weight_prim}"
            );
        }
    }

    #[test]
    fn mst_handles_infinite_mutual_reachability_weights() {
        use ndarray::{arr2, Array1, Array2};
        use petal_neighbors::distance::Euclidean;
        use petal_neighbors::BallTree;

        fn find(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }

        let input: Array2<f64> = arr2(&[[0.0], [1.0], [7.0], [8.0]]);
        let metric = Euclidean::default();
        let core_distances = Array1::from_elem(4, 1.0_f64);
        let alpha = 1e-308_f64;
        let expected_finite = 1.0_f64 / alpha;
        let nrows = input.nrows();

        let db = BallTree::new(input.view(), metric.clone()).expect("non-empty array");
        let boruvka = super::Boruvka::new(db, 2, alpha).min_spanning_tree();
        let prim = super::mst_linkage(input.view(), &metric, core_distances.view(), alpha);

        for (name, mst) in [("Boruvka", boruvka), ("Prim", prim)] {
            assert_eq!(mst.len(), nrows - 1, "{name}");
            let mut weights: Vec<f64> = mst.iter().map(|&(_, _, weight)| weight).collect();
            weights.sort_by(|a, b| a.partial_cmp(b).expect("finite or infinite weights"));
            assert!(
                (weights[0] - expected_finite).abs() <= expected_finite * 1e-12,
                "{name}: unexpected finite weight {}",
                weights[0]
            );
            assert!(
                (weights[1] - expected_finite).abs() <= expected_finite * 1e-12,
                "{name}: unexpected finite weight {}",
                weights[1]
            );
            assert!(
                weights[2].is_infinite() && weights[2].is_sign_positive(),
                "{name}: expected positive infinite joining weight, got {}",
                weights[2]
            );

            let mut parent: Vec<usize> = (0..nrows).collect();
            for &(source, sink, _) in &mst {
                assert!(
                    source < nrows && sink < nrows && source != sink,
                    "{name}: invalid endpoints ({source}, {sink})"
                );
                let source_root = find(&mut parent, source);
                let sink_root = find(&mut parent, sink);
                assert_ne!(source_root, sink_root, "{name}: cycle in MST");
                parent[sink_root] = source_root;
            }
            let root = find(&mut parent, 0);
            for point in 1..nrows {
                assert_eq!(find(&mut parent, point), root, "{name}: disconnected MST");
            }
        }
    }

    #[test]
    fn mst_rejects_non_positive_or_non_finite_alpha() {
        use std::panic::{catch_unwind, AssertUnwindSafe};

        use ndarray::{arr2, Array1, Array2};
        use petal_neighbors::distance::Euclidean;
        use petal_neighbors::BallTree;

        let input: Array2<f64> = arr2(&[[0.0], [1.0], [7.0], [8.0]]);
        let metric = Euclidean::default();
        let core_distances = Array1::from_elem(4, 1.0_f64);

        for alpha in [0.0_f64, -1.0, f64::NAN, f64::INFINITY] {
            let prim = catch_unwind(AssertUnwindSafe(|| {
                let _ = super::mst_linkage(input.view(), &metric, core_distances.view(), alpha);
            }));
            assert!(prim.is_err(), "Prim accepted invalid alpha={alpha}");

            let boruvka = catch_unwind(AssertUnwindSafe(|| {
                let db = BallTree::new(input.view(), metric.clone()).expect("non-empty array");
                let _ = super::Boruvka::new(db, 2, alpha);
            }));
            assert!(boruvka.is_err(), "Boruvka accepted invalid alpha={alpha}");
        }
    }

    #[test]
    fn mst_linkage_matches_naive_reference() {
        use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
        use petal_neighbors::distance::{Euclidean, Metric};

        fn naive_mst_linkage(
            input: &ArrayView2<f64>,
            metric: &dyn Metric<f64>,
            core_distances: &ArrayView1<f64>,
            alpha: f64,
        ) -> Array1<(usize, usize, f64)> {
            let nrows = input.nrows();
            let mut mst = Vec::with_capacity(nrows - 1);
            let mut in_tree = vec![false; nrows];
            let mut cur = 0;
            let mut shortest_edges = vec![(f64::MAX, 1usize); nrows];

            for _ in 0..nrows - 1 {
                in_tree[cur] = true;
                let core_cur = core_distances[cur];
                let mut source = 0;
                let mut next = 0;
                let mut distance = f64::MAX;

                for j in 0..nrows {
                    if in_tree[j] {
                        continue;
                    }
                    let right = shortest_edges[j];
                    let mut left = (metric.distance(&input.row(cur), &input.row(j)), cur);
                    #[allow(clippy::float_cmp)]
                    if alpha != 1.0 {
                        left.0 /= alpha;
                    }
                    let core_j = core_distances[j];
                    let tmp = if core_j > core_cur { core_j } else { core_cur };
                    if tmp > left.0 {
                        left.0 = tmp;
                    }
                    if left.0 < right.0 {
                        shortest_edges[j] = left;
                        if left.0 < distance {
                            distance = left.0;
                            source = left.1;
                            next = j;
                        }
                    } else if right.0 < distance {
                        distance = right.0;
                        source = right.1;
                        next = j;
                    }
                }
                mst.push((source, next, distance));
                cur = next;
            }
            Array1::from_vec(mst)
        }

        let n_points = 128;
        let n_dims = 8;
        let mut seed: u64 = 12345;
        let mut data_vec = Vec::with_capacity(n_points * n_dims);
        for _ in 0..(n_points * n_dims) {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            #[allow(clippy::cast_precision_loss)]
            let val = (seed >> 33) as f64 / (1u64 << 31) as f64 * 10.0 - 5.0;
            data_vec.push(val);
        }
        let data = Array2::from_shape_vec((n_points, n_dims), data_vec).expect("valid shape");
        let metric = Euclidean::default();
        let core_distances = Array1::from_iter((0..n_points).map(|i| {
            let mut dists: Vec<f64> = (0..n_points)
                .map(|j| metric.distance(&data.row(i), &data.row(j)))
                .collect();
            dists.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
            dists[4]
        }));

        for alpha in [1.0, 0.5, 2.0] {
            let actual = super::mst_linkage(data.view(), &metric, core_distances.view(), alpha);
            let expected = naive_mst_linkage(&data.view(), &metric, &core_distances.view(), alpha);
            assert_eq!(actual.len(), expected.len());
            for (a, e) in actual.iter().zip(expected.iter()) {
                assert_eq!(a.0, e.0);
                assert_eq!(a.1, e.1);
                assert_eq!(a.2.to_bits(), e.2.to_bits());
            }
        }
    }
}
