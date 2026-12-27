use std::collections::HashMap;
use std::ops::{AddAssign, DivAssign};

use ndarray::{ArrayBase, Data, Ix2};
use num_traits::{float::FloatCore, FromPrimitive};
use petal_neighbors::{
    distance::{Euclidean, Metric},
    BallTree,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::Fit;

/// OPTICS (ordering points to identify the clustering structure) clustering
/// algorithm.
///
/// # Examples
///
/// ```
/// use ndarray::array;
/// use petal_neighbors::distance::Euclidean;
/// use petal_clustering::{Optics, Fit};
///
/// let points = array![[1., 2.], [2., 5.], [3., 6.], [8., 7.], [8., 8.], [7., 3.]];
/// let clustering = Optics::new(4.5, 2, Euclidean::default()).fit(&points, None);
///
/// assert_eq!(clustering.0.len(), 2);        // two clusters found
/// assert_eq!(clustering.0[&0], [0, 1, 2]);  // the first three points in Cluster 0
/// assert_eq!(clustering.0[&1], [3, 4, 5]);  // the rest in Cluster 1
/// ```
#[derive(Debug, Deserialize, Serialize)]
pub struct Optics<A, M> {
    /// The radius of a neighborhood.
    pub eps: A,

    /// The minimum number of points required to form a dense region.
    pub min_samples: usize,

    /// The metric to compute distance between the entries.
    pub metric: M,

    ordered: Vec<usize>,
    reachability: Vec<A>,
    neighborhoods: Vec<Neighborhood<A>>,
}

impl<A> Default for Optics<A, Euclidean>
where
    A: FloatCore,
{
    fn default() -> Self {
        Self {
            eps: A::from(0.5_f32).expect("valid float"),
            min_samples: 5,
            metric: Euclidean::default(),
            ordered: vec![],
            reachability: vec![],
            neighborhoods: vec![],
        }
    }
}

impl<A, M> Optics<A, M>
where
    A: FloatCore,
    M: Metric<A>,
{
    #[must_use]
    pub fn new(eps: A, min_samples: usize, metric: M) -> Self {
        Self {
            eps,
            min_samples,
            metric,
            ordered: vec![],
            reachability: vec![],
            neighborhoods: vec![],
        }
    }

    #[must_use]
    pub fn extract_clusters_and_noise(&self, eps: A) -> (HashMap<usize, Vec<usize>>, Vec<usize>) {
        let mut noise = vec![];
        let mut clusters: HashMap<usize, Vec<usize>> = HashMap::new();

        for &id in &self.ordered {
            if self.reachability[id] <= eps {
                if clusters.is_empty() {
                    noise.push(id);
                } else {
                    let Some(v) = clusters.get_mut(&(clusters.len() - 1)) else {
                        unreachable!("`clusters` is not empty and its key is a sequence number");
                    };
                    v.push(id);
                }
            } else {
                let n = &self.neighborhoods[id];
                if n.neighbors.len() >= self.min_samples && n.core_distance <= eps {
                    clusters.entry(clusters.len()).or_insert_with(|| vec![id]);
                } else {
                    noise.push(id);
                }
            }
        }
        (clusters, noise)
    }
}

/// Fits the OPTICS clustering algorithm to the given input data.
///
/// # Parameters
/// - `input`: A 2D array representing the dataset to cluster. Each row corresponds to a data point.
/// - `_params`: An optional parameter for prelabelled data. Not used in this implementation, but required for consistency.
///
/// # Returns
/// A tuple containing:
/// - `HashMap<usize, Vec<usize>>`: A mapping of cluster IDs to the indices of points in each cluster.
/// - `Vec<usize>`: A vector of indices representing the noise points that do not belong to any cluster.
impl<S, A, M>
    Fit<ArrayBase<S, Ix2>, HashMap<usize, Vec<usize>>, (HashMap<usize, Vec<usize>>, Vec<usize>)>
    for Optics<A, M>
where
    A: AddAssign + DivAssign + FloatCore + FromPrimitive + Send + Sync,
    S: Data<Elem = A> + Sync,
    M: Metric<A> + Clone + Sync,
{
    fn fit(
        &mut self,
        input: &ArrayBase<S, Ix2>,
        _params: Option<&HashMap<usize, Vec<usize>>>,
    ) -> (HashMap<usize, Vec<usize>>, Vec<usize>) {
        if input.is_empty() {
            return (HashMap::new(), vec![]);
        }

        let input = input.as_standard_layout();
        self.neighborhoods =
            build_neighborhoods(&input, self.eps, self.min_samples, self.metric.clone());
        let mut visited = vec![false; input.nrows()];
        self.ordered = Vec::with_capacity(input.nrows());
        self.reachability = vec![A::nan(); input.nrows()];
        for (idx, n) in self.neighborhoods.iter().enumerate() {
            if visited[idx] || n.neighbors.len() < self.min_samples {
                continue;
            }
            process(
                idx,
                &input,
                self.min_samples,
                &self.metric,
                &self.neighborhoods,
                &mut self.ordered,
                &mut self.reachability,
                &mut visited,
            );
        }
        for (idx, is_visited) in visited.iter().enumerate() {
            if !*is_visited {
                self.ordered.push(idx);
            }
        }
        self.extract_clusters_and_noise(self.eps)
    }
}

#[allow(clippy::too_many_arguments)]
fn process<S, A, M>(
    idx: usize,
    input: &ArrayBase<S, Ix2>,
    min_samples: usize,
    metric: &M,
    neighborhoods: &[Neighborhood<A>],
    ordered: &mut Vec<usize>,
    reachability: &mut [A],
    visited: &mut [bool],
) where
    A: FloatCore,
    S: Data<Elem = A>,
    M: Metric<A>,
{
    let mut to_visit = vec![idx];
    while let Some(cur) = to_visit.pop() {
        if visited[cur] {
            continue;
        }
        visited[cur] = true;
        ordered.push(cur);
        if neighborhoods[cur].neighbors.len() < min_samples {
            continue;
        }
        let mut seeds = vec![];
        update(
            cur,
            &neighborhoods[cur],
            input,
            visited,
            metric,
            &mut seeds,
            reachability,
        );
        while let Some(s) = seeds.pop() {
            if visited[s] {
                continue;
            }
            visited[s] = true;
            ordered.push(s);
            let n = &neighborhoods[s];
            if n.neighbors.len() < min_samples {
                continue;
            }
            update(
                s,
                &neighborhoods[s],
                input,
                visited,
                metric,
                &mut seeds,
                reachability,
            );
        }
    }
}

fn update<S, A, M>(
    id: usize,
    neighborhood: &Neighborhood<A>,
    input: &ArrayBase<S, Ix2>,
    visited: &[bool],
    metric: &M,
    seeds: &mut Vec<usize>,
    reachability: &mut [A],
) where
    A: FloatCore,
    S: Data<Elem = A>,
    M: Metric<A>,
{
    for &o in &neighborhood.neighbors {
        if visited[o] {
            continue;
        }
        let reachdist = reachability_distance(o, id, input, neighborhood, metric);
        if reachability[o].is_nan() {
            reachability[o] = reachdist;
            seeds.push(o);
        } else if reachdist.lt(&reachability[o]) {
            reachability[o] = reachdist;
        }
    }
    seeds.sort_unstable_by(|a, b| {
        reachability[*a]
            .partial_cmp(&reachability[*b])
            .unwrap()
            .reverse()
    });
}

#[derive(Debug, Deserialize, Serialize)]
struct Neighborhood<A> {
    pub neighbors: Vec<usize>,
    pub core_distance: A,
}

fn build_neighborhoods<S, A, M>(
    input: &ArrayBase<S, Ix2>,
    eps: A,
    min_samples: usize,
    metric: M,
) -> Vec<Neighborhood<A>>
where
    A: AddAssign + DivAssign + FloatCore + FromPrimitive + Send + Sync,
    S: Data<Elem = A>,
    M: Metric<A> + Sync,
{
    if input.nrows() == 0 {
        return Vec::new();
    }
    let rows: Vec<_> = input.rows().into_iter().collect();
    let db = BallTree::new(input.view(), metric).expect("non-empty array");
    rows.into_par_iter()
        .map(|p| {
            let neighbors = db.query_radius(&p, eps);
            let core_distance = if neighbors.len() < min_samples {
                A::nan()
            } else if min_samples <= 1 {
                A::zero()
            } else {
                db.query(&p, min_samples).1[min_samples - 1]
            };
            Neighborhood {
                neighbors,
                core_distance,
            }
        })
        .collect()
}

fn reachability_distance<S, A, M>(
    o: usize,
    p: usize,
    input: &ArrayBase<S, Ix2>,
    neighbors: &Neighborhood<A>,
    metric: &M,
) -> A
where
    A: FloatCore,
    S: Data<Elem = A>,
    M: Metric<A>,
{
    let dist = metric.distance(&input.row(o), &input.row(p));
    if dist.gt(&neighbors.core_distance) {
        dist
    } else {
        neighbors.core_distance
    }
}

#[cfg(test)]
mod test {
    use maplit::hashmap;
    use ndarray::{array, aview2, Array2, ArrayView1};

    use super::*;

    #[test]
    fn default() {
        let optics = Optics::<f32, Euclidean>::default();
        assert!((optics.eps - 0.5).abs() < f32::EPSILON);
        assert_eq!(optics.min_samples, 5);
    }

    #[test]
    fn optics() {
        let data = array![
            [1.0, 2.0],
            [1.1, 2.2],
            [0.9, 1.9],
            [1.0, 2.1],
            [-2.0, 3.0],
            [-2.2, 3.1],
        ];

        let mut model = Optics::new(0.5, 2, Euclidean::default());
        let (mut clusters, mut noise) = model.fit(&data, None);
        noise.sort_unstable();
        for v in clusters.values_mut() {
            v.sort_unstable();
        }

        assert_eq!(hashmap! {0 => vec![0, 1, 2, 3], 1 => vec![4, 5]}, clusters);
        assert_eq!(Vec::<usize>::new(), noise);
    }

    #[test]
    fn core_samples() {
        let data = array![[0.], [2.], [3.], [4.], [6.], [8.], [10.]];
        let mut model = Optics::new(1.01, 1, Euclidean::default());
        let (clusters, noise) = model.fit(&data, None);
        assert_eq!(clusters.len(), 5); // {0: [0], 1: [1, 2, 3], 2: [4], 3: [5], 4: [6]}
        assert_eq!(noise, [] as [usize; 0]);
    }

    #[test]
    fn fit_empty() {
        let data: Vec<[f64; 8]> = vec![];
        let input = aview2(&data);

        let mut model = Optics::new(0.5, 2, Euclidean::default());
        let (clusters, noise) = model.fit(&input, None);
        assert!(clusters.is_empty());
        assert_eq!(noise, [] as [usize; 0]);
    }

    #[test]
    fn strided_high_dimensional_input_matches_contiguous_input() {
        let column_offsets = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06];
        let row_offsets = [0.0, 0.001, 0.002];
        let contiguous = Array2::from_shape_fn((6, 64), |(row, col)| {
            let group = if row < 3 { 0.0 } else { 3.0 };
            group + column_offsets[col % 7] + row_offsets[row % 3]
        });
        let strided =
            Array2::from_shape_fn((64, 6), |(col, row)| contiguous[[row, col]]).reversed_axes();
        assert!(!strided.is_standard_layout());

        let mut first = Optics::new(0.1, 2, Euclidean::default());
        let mut second = Optics::new(0.1, 2, Euclidean::default());
        assert_eq!(first.fit(&contiguous, None), second.fit(&strided, None));
    }

    fn sorted_result(
        (mut clusters, mut noise): (HashMap<usize, Vec<usize>>, Vec<usize>),
    ) -> (HashMap<usize, Vec<usize>>, Vec<usize>) {
        for v in clusters.values_mut() {
            v.sort_unstable();
        }
        noise.sort_unstable();
        (clusters, noise)
    }

    fn sorted_fit(
        data: &Array2<f64>,
        eps: f64,
        min_samples: usize,
    ) -> (HashMap<usize, Vec<usize>>, Vec<usize>) {
        sorted_result(Optics::new(eps, min_samples, Euclidean::default()).fit(data, None))
    }

    #[test]
    fn early_border_row_joins_cluster_from_core_point() {
        let data = array![[0.0], [1.0], [2.0]];
        let mut model = Optics::new(1.1, 3, Euclidean::default());
        assert_eq!(
            sorted_result(model.fit(&data, None)),
            (hashmap! {0 => vec![0, 1, 2]}, vec![])
        );
        assert_eq!(
            sorted_result(model.extract_clusters_and_noise(1.1)),
            (hashmap! {0 => vec![0, 1, 2]}, vec![])
        );
    }

    #[test]
    fn isolated_row_is_reported_as_noise() {
        let data = array![[0.0], [1.0], [10.0]];
        let mut model = Optics::new(1.5, 2, Euclidean::default());
        assert_eq!(
            sorted_result(model.fit(&data, None)),
            (hashmap! {0 => vec![0, 1]}, vec![2])
        );
        assert_eq!(
            sorted_result(model.extract_clusters_and_noise(1.5)),
            (hashmap! {0 => vec![0, 1]}, vec![2])
        );
    }

    #[test]
    fn data_without_core_points_is_all_noise() {
        let data = array![[0.0], [10.0], [20.0]];
        let mut model = Optics::new(1.0, 2, Euclidean::default());
        assert_eq!(
            sorted_result(model.fit(&data, None)),
            (HashMap::new(), vec![0, 1, 2])
        );
        assert_eq!(
            sorted_result(model.extract_clusters_and_noise(1.0)),
            (HashMap::new(), vec![0, 1, 2])
        );
    }

    #[test]
    fn equal_rows_form_one_cluster() {
        let data = Array2::from_elem((5, 2), 1.0);
        assert_eq!(
            sorted_fit(&data, 0.5, 2),
            (hashmap! {0 => vec![0, 1, 2, 3, 4]}, vec![])
        );
    }

    #[test]
    fn equal_rows_join_the_cluster_around_them() {
        let data = array![
            [1.0, 2.0],
            [1.0, 2.0],
            [1.0, 2.0],
            [1.1, 2.0],
            [5.0, 5.0],
            [5.0, 5.0],
            [5.0, 5.2],
        ];
        assert_eq!(
            sorted_fit(&data, 0.5, 2),
            (hashmap! {0 => vec![0, 1, 2, 3], 1 => vec![4, 5, 6]}, vec![])
        );
    }

    /// The plain difference of one-dimensional rows. `Euclidean` squares it, which turns a
    /// subnormal difference into zero.
    #[derive(Clone)]
    struct Difference;

    impl Metric<f64> for Difference {
        fn distance(&self, a: &ArrayView1<f64>, b: &ArrayView1<f64>) -> f64 {
            (a[0] - b[0]).abs()
        }

        fn rdistance(&self, a: &ArrayView1<f64>, b: &ArrayView1<f64>) -> f64 {
            self.distance(a, b)
        }

        fn rdistance_to_distance(&self, d: f64) -> f64 {
            d
        }

        fn distance_to_rdistance(&self, d: f64) -> f64 {
            d
        }
    }

    #[test]
    fn smaller_radius_uses_lowered_reachability() {
        let mut optics = Optics::new(2.5, 2, Euclidean::default());
        optics.fit(&array![[0.0_f64], [1.0], [2.0]], None);
        let (clusters, noise) = optics.extract_clusters_and_noise(1.1);
        assert_eq!(clusters.len(), 1);
        assert_eq!(clusters[&0], vec![0, 1, 2]);
        assert_eq!(noise, [] as [usize; 0]);
    }

    #[test]
    fn smaller_radius_requires_core_points_at_min_samples() {
        let mut optics = Optics::new(20.0, 3, Euclidean::default());
        optics.fit(&array![[0.0_f64], [1.0], [10.0], [11.0]], None);
        let (clusters, mut noise) = optics.extract_clusters_and_noise(1.1);
        noise.sort_unstable();
        assert!(clusters.is_empty());
        assert_eq!(noise, vec![0, 1, 2, 3]);
    }

    #[test]
    fn rows_at_a_subnormal_distance_form_one_cluster() {
        let a = f64::MIN_POSITIVE / 4.0;
        assert!(a.is_subnormal());
        assert!((2.0 * a).is_subnormal());
        let data = array![[0.0], [a], [-a]];
        let mut model = Optics::new(0.5, 2, Difference);
        let (mut clusters, noise) = model.fit(&data, None);
        assert_eq!(model.reachability[1], a);
        assert_eq!(model.reachability[2], a);
        for v in clusters.values_mut() {
            v.sort_unstable();
        }
        assert_eq!(clusters, hashmap! {0 => vec![0, 1, 2]});
        assert_eq!(noise, [] as [usize; 0]);

        let (mut extracted_clusters, extracted_noise) = model.extract_clusters_and_noise(a);
        for v in extracted_clusters.values_mut() {
            v.sort_unstable();
        }
        assert_eq!(extracted_clusters, hashmap! {0 => vec![0, 1, 2]});
        assert_eq!(extracted_noise, [] as [usize; 0]);
    }
}
