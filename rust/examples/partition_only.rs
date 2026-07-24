use glm_product::config::load_config;
use glm_product::events::partition_events_from_config;
use glm_product::cohort::build_cohort_from_config;

fn main() {
    let cfg = load_config("configs/archive_glm.yaml").expect("cfg");
    eprintln!("partitioning...");
    let store = partition_events_from_config(&cfg).expect("part");
    eprintln!("events={} shards={} dir={:?}", store.n_events, store.n_shards, store.dir);
    // drop store and rebuild cohort via public API
    drop(store);
    eprintln!("building cohort...");
    let cohort = build_cohort_from_config(&cfg).expect("cohort");
    eprintln!("cohort rows={}", cohort.len());
}
