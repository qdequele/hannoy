use hannoy::distances::Cosine;
use hannoy::{Database, Writer};
use heed::{Env, EnvOpenOptions, RwTxn};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use tempfile::tempdir;

static M: usize = 16;
static M0: usize = 32;

fn rng() -> StdRng {
    StdRng::seed_from_u64(42)
}

// hnsw build and search benchmarks
mod hnsw {
    use hannoy::Reader;
    use rand::thread_rng;

    use super::*;

    fn setup_lmdb() -> Env {
        let temp_dir = tempdir().unwrap();
        let env = unsafe {
            EnvOpenOptions::new()
                .map_size(1024 * 1024 * 1024 * 2) // 2GiB
                .open(temp_dir)
        }
        .unwrap();
        env
    }

    fn create_db_and_fill_with_vecs<const DIM: usize>(
        env: &'_ Env,
        size: usize,
    ) -> hannoy::Result<(Writer<Cosine>, RwTxn<'_>, Database<Cosine>)> {
        let mut wtxn = env.write_txn().unwrap();

        let db: Database<Cosine> = env.create_database(&mut wtxn, None)?;
        let writer: Writer<Cosine> = Writer::new(db, 0, DIM);
        let mut rng = rng();

        // insert random vectors
        for vec_id in 0..size {
            let mut vec = [0.0; DIM];
            rng.fill(&mut vec);
            writer.add_item(&mut wtxn, vec_id as u32, &vec)?;
        }

        Ok((writer, wtxn, db))
    }

    // time hnsw build
    #[divan::bench(
        consts = [512, 768, 1536],
        max_time = 60.0,
    )]
    fn build_hnsw<const DIM: usize>(bencher: divan::Bencher) {
        let env = setup_lmdb();

        bencher
            .with_inputs(|| create_db_and_fill_with_vecs::<DIM>(&env, 5000).unwrap())
            .bench_local_values(|(writer, mut wtxn, _)| {
                let mut rng = rng();
                let mut builder = writer.builder(&mut rng);
                builder.ef_construction(32).build::<M, M0>(&mut wtxn).unwrap();
            });
    }

    // time hnsw search
    #[divan::bench(
        consts = [512, 768, 1536],
        sample_count = 100,
    )]
    fn search_hnsw<const DIM: usize>(bencher: divan::Bencher) {
        // first build a vector db
        let env = setup_lmdb();
        let (writer, mut wtxn, db) = create_db_and_fill_with_vecs::<DIM>(&env, 50000).unwrap();
        let mut rng = rng();
        let mut builder = writer.builder(&mut rng);
        builder.ef_construction(32).build::<M, M0>(&mut wtxn).unwrap();
        wtxn.commit().unwrap();

        // reader should have a lifetime to this
        let rtxn = env.read_txn().unwrap();

        bencher
            .with_inputs(|| {
                let mut query = [f32::default(); DIM];
                thread_rng().fill(&mut query);
                // Reader::open can incur some system calls that mess with profiling
                let reader = Reader::<Cosine>::open(&rtxn, 0, db).unwrap();
                (reader, query)
            })
            .bench_local_values(|(reader, query)| {
                reader.nns(10).by_vector(&rtxn, &query).unwrap();
            });
    }
}

// incremental indexing benchmarks: cost of small update batches against an
// already-built index. Tracks the O(N)-per-build behaviour of the link
// maintenance passes (fill_gaps_from_deleted / delete_links_from_db) and the
// LMDB commit cost they induce.
mod incremental {
    use std::cell::Cell;

    use super::*;

    const BASE: usize = 5000;
    const BATCH: usize = 50; // 1% of BASE

    fn setup_lmdb() -> Env {
        let temp_dir = tempdir().unwrap();
        let env = unsafe {
            EnvOpenOptions::new()
                .map_size(1024 * 1024 * 1024 * 2) // 2GiB
                .open(temp_dir)
        }
        .unwrap();
        env
    }

    fn build_base_index<const DIM: usize>(env: &Env) -> hannoy::Result<Database<Cosine>> {
        let mut wtxn = env.write_txn().unwrap();
        let db: Database<Cosine> = env.create_database(&mut wtxn, None)?;
        let writer: Writer<Cosine> = Writer::new(db, 0, DIM);
        let mut rng = rng();

        for vec_id in 0..BASE {
            let mut vec = [0.0; DIM];
            rng.fill(&mut vec);
            writer.add_item(&mut wtxn, vec_id as u32, &vec)?;
        }
        writer.builder(&mut rng).ef_construction(32).build::<M, M0>(&mut wtxn)?;
        wtxn.commit().unwrap();

        Ok(db)
    }

    // insert a 1% batch of new items into a pre-built index, then build + commit
    #[divan::bench(
        consts = [768],
        max_time = 60.0,
        sample_count = 10,
        sample_size = 1,
    )]
    fn insert_batch_into_built_index<const DIM: usize>(bencher: divan::Bencher) {
        let env = setup_lmdb();
        let db = build_base_index::<DIM>(&env).unwrap();
        let writer: Writer<Cosine> = Writer::new(db, 0, DIM);

        // each sample inserts a fresh range of item ids so batches never overlap
        let next_id = Cell::new(BASE as u32);

        bencher
            .with_inputs(|| {
                let start = next_id.get();
                next_id.set(start + BATCH as u32);
                start
            })
            .bench_local_values(|start: u32| {
                let mut rng = rng();
                let mut wtxn = env.write_txn().unwrap();
                for i in 0..BATCH as u32 {
                    let mut vec = [0.0; DIM];
                    rng.fill(&mut vec);
                    writer.add_item(&mut wtxn, start + i, &vec).unwrap();
                }
                writer.builder(&mut rng).ef_construction(32).build::<M, M0>(&mut wtxn).unwrap();
                wtxn.commit().unwrap();
            });
    }

    // delete a 1% batch of items from a pre-built index, then build + commit
    #[divan::bench(
        consts = [768],
        max_time = 60.0,
        sample_count = 10,
        sample_size = 1,
    )]
    fn delete_batch_from_built_index<const DIM: usize>(bencher: divan::Bencher) {
        let env = setup_lmdb();
        let db = build_base_index::<DIM>(&env).unwrap();
        let writer: Writer<Cosine> = Writer::new(db, 0, DIM);

        // each sample deletes a distinct range of the base ids
        let next_id = Cell::new(0u32);

        bencher
            .with_inputs(|| {
                let start = next_id.get();
                next_id.set(start + BATCH as u32);
                start
            })
            .bench_local_values(|start: u32| {
                let mut rng = rng();
                let mut wtxn = env.write_txn().unwrap();
                for i in 0..BATCH as u32 {
                    writer.del_item(&mut wtxn, start + i).unwrap();
                }
                writer.builder(&mut rng).ef_construction(32).build::<M, M0>(&mut wtxn).unwrap();
                wtxn.commit().unwrap();
            });
    }
}

fn main() {
    divan::main();
}
