#[cfg(not(windows))]
use proptest::prelude::*;
use rand::distributions::Uniform;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{thread_rng, Rng, SeedableRng};
use roaring::RoaringBitmap;

use crate::distance::{BinaryQuantizedCosine, Cosine, Distance};
use crate::node::Item;
use crate::tests::{create_database, create_database_indices_with_items, rng, DatabaseHandle};
use crate::{Reader, Writer};

const M: usize = 16;
const M0: usize = 32;

// Minimal reproducer for issue #78
// <https://github.com/nnethercott/hannoy/issues/78>
#[test]
fn quantized_iter_has_right_dimensions() {
    let DatabaseHandle { env, database, tempdir: _ } = create_database::<BinaryQuantizedCosine>();
    let mut wtxn = env.write_txn().unwrap();
    // use a prime number of dims
    const DIM: usize = 1063;
    let writer = Writer::new(database, 0, DIM);

    let mut rng = StdRng::seed_from_u64(42);

    let mut vec = [0f32; DIM];
    rng.fill(&mut vec);
    writer.add_item(&mut wtxn, 0, &vec).unwrap();
    writer.builder(&mut rng).build::<M, M0>(&mut wtxn).unwrap();
    wtxn.commit().unwrap();

    let rtxn = env.read_txn().unwrap();
    let reader = Reader::open(&rtxn, 0, database).unwrap();
    let mut cursor = reader.iter(&rtxn).unwrap();
    let (_, new_vec) = cursor.next().unwrap().unwrap();

    assert!(new_vec.len() == DIM);
}

#[test]
fn search_on_candidates_has_right_num() {
    const DIM: usize = 768;
    let db_indexes = 1..5;

    let DatabaseHandle { env, database, tempdir: _ } =
        create_database_indices_with_items::<Cosine, DIM, M, M0, _>(
            db_indexes.clone(),
            1000,
            &mut rng(),
        );

    let rtxn = env.read_txn().unwrap();
    let mut rng = rng();
    let mut shuffled_indices = Vec::from_iter(db_indexes);
    shuffled_indices.shuffle(&mut rng);

    for index in shuffled_indices {
        let reader = crate::Reader::<Cosine>::open(&rtxn, index, database).unwrap();

        // search with 10 candidates
        let mut query = [f32::default(); DIM];
        rng.fill(&mut query);

        let c: [u32; 10] = std::array::from_fn(|_| thread_rng().gen::<u32>() % 1000);
        let candidates = RoaringBitmap::from_iter(c);
        let _found = reader.nns(10).candidates(&candidates).by_vector(&rtxn, &query).unwrap();
        let found = _found.into_nns();
        assert_eq!(&RoaringBitmap::from_iter(found.into_iter().map(|(i, _)| i)), &candidates);

        // search with 1 candidate
        let c: [u32; 1] = std::array::from_fn(|_| thread_rng().gen::<u32>() % 1000);
        let candidates = RoaringBitmap::from_iter(c);
        let _found = reader.nns(1).candidates(&candidates).by_vector(&rtxn, &query).unwrap();
        let found = _found.into_nns();
        assert_eq!(&RoaringBitmap::from_iter(found.into_iter().map(|(i, _)| i)), &candidates);
    }
}

// ci takes too long on windows
#[cfg(not(windows))]
fn all_items_are_reachable<const M: usize, const M0: usize>(n: usize) {
    const DIM: usize = 768;
    let mut rng = rng();

    let DatabaseHandle { env, database, tempdir: _ } =
        create_database_indices_with_items::<Cosine, DIM, M, M0, _>(0..1, n, &mut rng);
    let rtxn = env.read_txn().unwrap();

    // Check that all items were written correctly
    let reader = crate::Reader::<Cosine>::open(&rtxn, 0, database).unwrap();
    assert_eq!(reader.item_ids().len(), n as u64);
    assert!((0..n as u32).all(|i| reader.contains_item(&rtxn, i).unwrap()));

    let _found = reader.nns(n).ef_search(n).by_vector(&rtxn, &[0.0; DIM]).unwrap();
    let found = _found.into_nns();
    assert_eq!(&RoaringBitmap::from_iter(found.into_iter().map(|(id, _)| id)), reader.item_ids())
}

// ci takes too long on windows
#[cfg(not(windows))]
proptest! {
    #![proptest_config(ProptestConfig {
            cases: 10,.. ProptestConfig::default()
    })]

    #[test]
    fn all_items_are_reachable_3_3(n in 1..10000usize){
        all_items_are_reachable::<6,6>(n);
    }
}

// Recall regression gate: hnsw search results are compared against an exact
// linear scan over the same (seeded) dataset. Any change to the graph build,
// the traversal, or the storage format that degrades result quality fails
// here before it ships.
#[test]
fn recall_does_not_regress() {
    const DIM: usize = 768;
    const N: usize = 1000;
    const K: usize = 10;
    const N_QUERIES: usize = 50;
    const MIN_RECALL: f64 = 0.95;

    let mut rng = rng();
    let unif = Uniform::new(-1.0, 1.0);

    let DatabaseHandle { env, database, tempdir: _ } = create_database::<Cosine>();
    let mut wtxn = env.write_txn().unwrap();
    let writer = Writer::new(database, 0, DIM);

    let mut vectors = Vec::with_capacity(N);
    for id in 0..N {
        let vector: [f32; DIM] = std::array::from_fn(|_| rng.sample(unif));
        writer.add_item(&mut wtxn, id as u32, &vector).unwrap();
        vectors.push(vector);
    }
    // default ef_construction
    writer.builder(&mut rng).build::<M, M0>(&mut wtxn).unwrap();
    wtxn.commit().unwrap();

    let rtxn = env.read_txn().unwrap();
    let reader = Reader::<Cosine>::open(&rtxn, 0, database).unwrap();

    let mut hits = 0;
    for _ in 0..N_QUERIES {
        let query: [f32; DIM] = std::array::from_fn(|_| rng.sample(unif));

        // exact top-k using the same distance implementation as the index
        let q_item = Item::<Cosine>::new(query.to_vec());
        let mut exact: Vec<(f32, u32)> = vectors
            .iter()
            .enumerate()
            .map(|(id, v)| {
                let item = Item::<Cosine>::new(v.to_vec());
                (Cosine::distance(&q_item, &item), id as u32)
            })
            .collect();
        exact.sort_by(|(a, _), (b, _)| a.total_cmp(b));
        let exact_ids = RoaringBitmap::from_iter(exact[..K].iter().map(|&(_, id)| id));

        let found = reader.nns(K).by_vector(&rtxn, &query).unwrap().into_nns();
        assert_eq!(found.len(), K);
        hits += found.iter().filter(|(id, _)| exact_ids.contains(*id)).count();
    }

    let recall = hits as f64 / (K * N_QUERIES) as f64;
    eprintln!("mean recall@{K} over {N_QUERIES} queries: {recall:.3}");
    assert!(
        recall >= MIN_RECALL,
        "recall@{K} regressed: got {recall:.3}, expected >= {MIN_RECALL}"
    );
}

#[test]
fn search_by_item_does_not_contain_item() {
    const DIM: usize = 768;
    let mut rng = rng();

    let DatabaseHandle { env, database, tempdir: _ } =
        create_database_indices_with_items::<Cosine, DIM, M, M0, _>(0..1, 100, &mut rng);
    let rtxn = env.read_txn().unwrap();

    let reader = crate::Reader::<Cosine>::open(&rtxn, 0, database).unwrap();

    let found = reader.nns(10).by_item(&rtxn, 0).unwrap().unwrap().into_nns();
    assert!(found.len() == 10);
    assert!(!found.contains(&(0, 0.0)))
}

#[test]
fn search_by_item_returns_none_if_not_exists() {
    const DIM: usize = 768;
    let mut rng = rng();

    let DatabaseHandle { env, database, tempdir: _ } =
        create_database_indices_with_items::<Cosine, DIM, M, M0, _>(0..1, 100, &mut rng);
    let rtxn = env.read_txn().unwrap();

    let reader = crate::Reader::<Cosine>::open(&rtxn, 0, database).unwrap();

    // use an item id that does not exist
    let found = reader.nns(10).by_item(&rtxn, 101).unwrap();
    assert!(found.is_none());
}

#[test]
fn search_cancellation_works() {
    const DIM: usize = 768;
    let mut rng = rng();

    let DatabaseHandle { env, database, tempdir: _ } =
        create_database_indices_with_items::<Cosine, DIM, M, M0, _>(0..1, 100, &mut rng);
    let rtxn = env.read_txn().unwrap();

    let reader = crate::Reader::<Cosine>::open(&rtxn, 0, database).unwrap();

    // use an item id that does not exist
    let query: [f32; DIM] = std::array::from_fn(|_| rng.gen());

    // by vector
    let searched = reader.nns(10).by_vector_with_cancellation(&rtxn, &query, || false).unwrap();
    assert!(!searched.did_cancel());
    let searched = reader.nns(10).by_vector_with_cancellation(&rtxn, &query, || true).unwrap();
    assert!(searched.did_cancel());

    // by item
    let searched = reader.nns(10).by_item_with_cancellation(&rtxn, 0, || false).unwrap().unwrap();
    assert!(!searched.did_cancel());
    let searched = reader.nns(10).by_item_with_cancellation(&rtxn, 0, || true).unwrap().unwrap();
    assert!(searched.did_cancel());
}
