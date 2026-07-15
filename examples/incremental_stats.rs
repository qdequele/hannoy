//! Measures the true storage cost of incremental index updates.
//!
//! Builds a base index, commits it, then applies a small batch of insertions
//! (and optionally deletions) followed by a rebuild, reporting for each step:
//! wall time, LMDB pages allocated, and on-disk growth. On a healthy
//! incremental implementation the batch cost should scale with the batch
//! size, not with the base index size.
//!
//! ```text
//! cargo run --release --example incremental_stats -- --base 100000 --batch 1000 --dim 768
//! ```

use std::time::Instant;

use clap::Parser;
use hannoy::distances::Cosine;
use hannoy::{Database, Writer};
use heed::{Env, EnvOpenOptions, WithTls};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const M: usize = 16;
const M0: usize = 32;

#[derive(Parser, Debug)]
struct Args {
    /// Number of vectors in the base index.
    #[arg(long, default_value_t = 100_000)]
    base: usize,

    /// Number of vectors inserted per incremental batch.
    #[arg(long, default_value_t = 1000)]
    batch: usize,

    /// Number of incremental batches to apply.
    #[arg(long, default_value_t = 3)]
    rounds: usize,

    /// Also delete this many items per round (from the base range).
    #[arg(long, default_value_t = 0)]
    deletes: usize,

    /// Vector dimensions.
    #[arg(long, default_value_t = 768)]
    dim: usize,

    /// ef_construction used for all builds.
    #[arg(long, default_value_t = 100)]
    ef_construction: usize,

    /// LMDB map size in GiB.
    #[arg(long, default_value_t = 16)]
    map_size_gib: usize,
}

struct DbStats {
    last_page_number: usize,
    non_free_bytes: u64,
    disk_bytes: u64,
    io_write_bytes: Option<u64>,
}

fn db_stats(env: &Env<WithTls>) -> DbStats {
    DbStats {
        last_page_number: env.info().last_page_number,
        non_free_bytes: env.non_free_pages_size().unwrap(),
        disk_bytes: env.real_disk_size().unwrap(),
        io_write_bytes: process_write_bytes(),
    }
}

/// Bytes actually written by this process (Linux only). This is the honest
/// measure of write amplification: LMDB reuses freed pages, so file growth
/// and `last_page_number` both under-count pages rewritten by a commit.
fn process_write_bytes() -> Option<u64> {
    let io = std::fs::read_to_string("/proc/self/io").ok()?;
    io.lines().find_map(|l| l.strip_prefix("write_bytes: ")).and_then(|v| v.trim().parse().ok())
}

fn fill_vec(rng: &mut StdRng, dim: usize, buf: &mut Vec<f32>) {
    buf.clear();
    buf.extend((0..dim).map(|_| rng.gen_range(-1.0f32..1.0)));
}

fn report(
    step: &str,
    items: usize,
    elapsed: std::time::Duration,
    before: &DbStats,
    after: &DbStats,
) {
    let page_size = page_size::get();
    let pages = after.last_page_number.saturating_sub(before.last_page_number);
    let written = match (before.io_write_bytes, after.io_write_bytes) {
        (Some(b), Some(a)) => format!("{:.1} MiB", (a - b) as f64 / (1024.0 * 1024.0)),
        _ => "n/a (Linux only)".to_string(),
    };
    println!(
        "{step:<28} {items:>8} items  {:>10.2?}  written: {written:>18}  \
         pages allocated: {pages:>9} (~{:.1} MiB)  non-free delta: {:>8.1} MiB  disk: {:.1} MiB",
        elapsed,
        (pages * page_size) as f64 / (1024.0 * 1024.0),
        (after.non_free_bytes as f64 - before.non_free_bytes as f64) / (1024.0 * 1024.0),
        after.disk_bytes as f64 / (1024.0 * 1024.0),
    );
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let dir = tempfile::tempdir()?;
    let env = unsafe {
        EnvOpenOptions::new().map_size(args.map_size_gib * 1024 * 1024 * 1024).open(dir.path())?
    };

    let mut rng = StdRng::seed_from_u64(42);
    let mut buf = Vec::with_capacity(args.dim);

    println!(
        "base={} batch={} rounds={} deletes/round={} dim={} ef_construction={} M={M} M0={M0}\n",
        args.base, args.batch, args.rounds, args.deletes, args.dim, args.ef_construction,
    );

    // 1. Base build
    let mut wtxn = env.write_txn()?;
    let db: Database<Cosine> = env.create_database(&mut wtxn, None)?;
    let writer: Writer<Cosine> = Writer::new(db, 0, args.dim);

    let before = db_stats(&env);
    let start = Instant::now();
    for id in 0..args.base {
        fill_vec(&mut rng, args.dim, &mut buf);
        writer.add_item(&mut wtxn, id as u32, &buf)?;
    }
    writer.builder(&mut rng).ef_construction(args.ef_construction).build::<M, M0>(&mut wtxn)?;
    wtxn.commit()?;
    let base_time = start.elapsed();
    report("base build+commit", args.base, base_time, &before, &db_stats(&env));

    // 2. Incremental rounds
    let mut next_id = args.base as u32;
    let mut next_del = 0u32;
    for round in 0..args.rounds {
        let mut wtxn = env.write_txn()?;

        let before = db_stats(&env);
        let start = Instant::now();
        for _ in 0..args.batch {
            fill_vec(&mut rng, args.dim, &mut buf);
            writer.add_item(&mut wtxn, next_id, &buf)?;
            next_id += 1;
        }
        for _ in 0..args.deletes {
            writer.del_item(&mut wtxn, next_del)?;
            next_del += 1;
        }
        writer.builder(&mut rng).ef_construction(args.ef_construction).build::<M, M0>(&mut wtxn)?;
        wtxn.commit()?;
        let elapsed = start.elapsed();

        report(
            &format!("incremental round {}", round + 1),
            args.batch + args.deletes,
            elapsed,
            &before,
            &db_stats(&env),
        );

        let batch_ratio = (args.batch + args.deletes) as f64 / args.base as f64;
        let time_ratio = elapsed.as_secs_f64() / base_time.as_secs_f64();
        println!(
            "{:<28} batch is {:.2}% of base; batch build took {:.2}% of base build time \
             ({:.1}x the proportional cost)",
            "",
            batch_ratio * 100.0,
            time_ratio * 100.0,
            time_ratio / batch_ratio,
        );
    }

    Ok(())
}
