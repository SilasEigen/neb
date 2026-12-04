//! The GPU worker on a chain whose ticket covers every model slot from a height on, with CPU scanners and a CPU
//! combiner in place of the device: the path of the digests of each slot, the combiner, the CPU check and the
//! replacement of a wrong kernel is the one that a CUDA device uses.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use neb_block::Target;
use neb_chain::demo;
use neb_gpuminer::{Combiner, DigestBuffer, Fallback, Lane, Scanner, spawn_worker_combined};
use neb_node::params::NetworkParams;
use neb_node::style::{ColorMode, Live, Log};
use neb_node::{Node, NodeConfig};
use neb_pow::shares::{Model, ShareBuffers, SharedDataset, SyntheticDataset, combined_ticket};

const CAPACITY: u32 = 64;

/// Gives the digests of its slot with the C reference; `wrong` makes every digest zero, as a broken kernel would.
struct DigestScanner {
    dataset: SharedDataset,
    model: Option<Model>,
    buffers: ShareBuffers,
    wrong: bool,
    capacity: u32,
}

impl DigestScanner {
    fn boxed(dataset: &SharedDataset, wrong: bool, capacity: u32) -> Box<dyn Scanner> {
        let (dataset, buffers) = (dataset.clone(), ShareBuffers::new());
        Box::new(DigestScanner { dataset, model: None, buffers, wrong, capacity })
    }
}

impl Scanner for DigestScanner {
    fn capacity(&self) -> u32 {
        self.capacity
    }

    fn set_model(&mut self, _: &[i8], _: &[i8]) -> Result<(), String> {
        unreachable!("the worker gives the model whole")
    }

    fn set_weights(&mut self, model: &Model) -> Result<(), String> {
        self.model = Some(model.clone());
        Ok(())
    }

    fn scan(&mut self, header: &[u8; 80], start: u32, count: u32, bound: &[u8; 32]) -> Result<Vec<u32>, String> {
        if count > self.capacity {
            return Err(format!("{count} nonces are more than the {} of one scan", self.capacity));
        }
        let model = self.model.as_ref().expect("a model was given before the first scan");
        let mut header = *header;
        let admitted = |nonce: &u32| {
            header[76..80].copy_from_slice(&nonce.to_le_bytes());
            Target(*bound).admits(&self.buffers.ticket(model, &*self.dataset, blake3::hash(&header).as_bytes()))
        };
        Ok((start..start + count).filter(admitted).collect())
    }

    fn gives_digests(&self) -> bool {
        true
    }

    fn digests(
        &mut self,
        header: &[u8; 80],
        slot: usize,
        start: u32,
        count: u32,
        out: DigestBuffer,
    ) -> Result<(), String> {
        let model = self.model.as_ref().expect("a model was given before the first scan");
        let mut header = *header;
        for i in 0..count {
            header[76..80].copy_from_slice(&(start + i).to_le_bytes());
            let key = blake3::hash(&header);
            let digest = self.buffers.slot_digest(model, &*self.dataset, key.as_bytes(), slot);
            for (j, word) in digest.as_chunks::<4>().0.iter().enumerate() {
                let word = if self.wrong { 0 } else { u32::from_le_bytes(*word) };
                // SAFETY: `out` is the buffer of a `HostCombiner`, 8 words for each of CAPACITY nonces, and the
                // worker asks for at most the capacity of the combiner.
                unsafe { out.0.add(8 * i as usize + j).write(word) };
            }
        }
        Ok(())
    }
}

/// Hashes the digests that the scanners wrote to its memory, as `pow/gpu/combined_cuda.cu` does on the device.
struct HostCombiner {
    digests: Vec<Vec<u32>>,
}

impl Combiner for HostCombiner {
    fn capacity(&self) -> u32 {
        CAPACITY
    }

    fn slots(&self) -> usize {
        self.digests.len()
    }

    fn buffer(&mut self, slot: usize) -> DigestBuffer {
        DigestBuffer(self.digests[slot].as_mut_ptr())
    }

    fn run(
        &mut self,
        header: &[u8; 80],
        start: u32,
        count: u32,
        k: usize,
        bound: &[u8; 32],
    ) -> Result<(Vec<u32>, usize), String> {
        let mut header = *header;
        let admitted = |i: &u32| {
            header[76..80].copy_from_slice(&(start + i).to_le_bytes());
            let digests: Vec<[u8; 32]> = self.digests[..k]
                .iter()
                .map(|d| {
                    let words = &d[8 * *i as usize..8 * *i as usize + 8];
                    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                    bytes.try_into().unwrap()
                })
                .collect();
            Target(*bound).admits(&combined_ticket(&digests, blake3::hash(&header).as_bytes()))
        };
        let hits: Vec<u32> = (0..count).filter(admitted).map(|i| start + i).collect();
        let found = hits.len();
        Ok((hits, found))
    }
}

fn wait_for<F: Fn() -> bool>(f: F, seconds: u64) -> bool {
    let deadline = Instant::now() + Duration::from_secs(seconds);
    while Instant::now() < deadline {
        if f() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    f()
}

/// Two slots, the ticket covers both from height 4. Returns the number of kernels that were replaced.
fn mine_through_the_height(wrong_slot: Option<usize>, magic_last: u8) -> u64 {
    let t0 = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() as u32;
    let dir = std::env::temp_dir().join(format!("neb-gpuminer-combined-{magic_last}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let datasets: Vec<SharedDataset> = vec![Arc::new(SyntheticDataset::new()), Arc::new(SyntheticDataset::new())];
    let mut chain = demo::easy_params(t0, demo::PROJECT_LOCK);
    (chain.datasets, chain.combined_from) = (datasets.clone(), Some(4));
    let network = NetworkParams {
        name: "test",
        magic: [0xAB, 0xCD, 0xEF, magic_last],
        p2p_port: 0,
        work_port: 0,
        rpc_port: 0,
        address_prefix: "neb",
        protocol_version: 1,
        max_peers: 8,
        user_agent: "neb-test",
        dataset_names: &[],
        genesis: demo::easy_genesis(t0),
        chain,
    };
    let node = Node::open(NodeConfig { network, data_dir: dir.clone(), verify_pow: true }).expect("node");
    let live = Live::new();
    let log = Arc::new(Log::new(live.clone(), ColorMode::Never));
    node.set_miner_lock(demo::MINER_LOCK);
    let work = node.start_work_service("127.0.0.1:0".parse().unwrap(), log, live).expect("work service");

    let lanes: Vec<Lane> = datasets
        .iter()
        .enumerate()
        .map(|(slot, ds)| {
            let wrong = wrong_slot == Some(slot);
            let faithful = ds.clone();
            let fallback =
                wrong.then(|| Box::new(move || Ok(DigestScanner::boxed(&faithful, false, CAPACITY / 4))) as Fallback);
            Lane { dataset: ds.clone(), scanner: DigestScanner::boxed(ds, wrong, CAPACITY), fallback }
        })
        .collect();
    let combiner: Box<dyn Combiner> = Box::new(HostCombiner { digests: vec![vec![0; 8 * CAPACITY as usize]; 2] });
    let (mismatches, fallbacks) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
    let miner = {
        let (mismatches, fallbacks) = (mismatches.clone(), fallbacks.clone());
        neb_cpuminer::start_with(work.addr, "test-gpu-combined", move |session| {
            let attempts = Arc::new(AtomicU64::new(0));
            vec![spawn_worker_combined(session.clone(), lanes, Some(combiner), attempts, mismatches, fallbacks)]
        })
        .expect("miner")
    };
    assert!(wait_for(|| node.height() >= 8, 120), "the chain stopped at height {}", node.height());
    let stats = miner.stats().clone();
    assert!(wait_for(|| stats.accepted.load(Ordering::Relaxed) >= 6, 20));
    assert_eq!(stats.rejected.load(Ordering::Relaxed), 0, "no solution was refused");
    assert_eq!(mismatches.load(Ordering::Relaxed), 0, "no wrong nonce reached the node");
    miner.stop();
    drop(work);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
    fallbacks.load(Ordering::Relaxed)
}

#[test]
fn the_gpu_worker_mines_the_blocks_whose_ticket_covers_every_slot() {
    assert_eq!(mine_through_the_height(None, 0x31), 0, "no kernel was replaced");
}

/// The digests of slot 1 are wrong from the height on, while its tickets of one slot before the height are right:
/// the check of the first combined job finds it and the kernel of that slot is replaced, by one that holds a
/// smaller batch: the worker goes on with batches of that size.
#[test]
fn a_kernel_with_wrong_digests_is_replaced() {
    assert_eq!(mine_through_the_height(Some(1), 0x32), 1, "the kernel of slot 1 was replaced once");
}
