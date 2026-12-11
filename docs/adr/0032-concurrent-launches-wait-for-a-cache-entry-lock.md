# Concurrent launches wait for a cache entry's lock

Several launches can start on one cache root at the same time, for example one launch per fold with `run.folds` and a shared `run.run_id`. A launch that must write a cache entry holds an exclusive `flock` on a lock file inside that entry, `entry.lock`, next to `cache_metadata.json`. A launch that finds the lock taken waits for it, then reads the entry again and extracts only what is still missing. A launch that finds every sample it needs takes no lock. Every launch that prepares into a run directory holds `.fold_prepare.lock` in it while it does.

## Why

Without a lock, launches on a cold cache root race. Each one extracts the same slides. `cache_metadata.json` is replaced atomically, but it is updated by read, modify, write, so one launch can drop the samples another one committed. Launches of one run id also rewrite the run directory's tiling stub and extraction record at the same time. The only way out was to run one extraction-only launch first and pass its result to the others.

## Decisions

- **Wait instead of share.** A launch that needs an entry another launch is writing waits for it, then gets a cache hit. It does not take a part of the missing samples. Waiting needs no change to slide2vec or hs2p, and the extraction runs as it does alone.
- **`flock` instead of claim files with a heartbeat.** The kernel releases an `flock` when its holder dies, so a killed launch leaves no lock behind and no launch has to judge whether a claim is stale. soma's other locks (`.fold_prepare.lock`, `SOMA_DENSE_EXTRACT_LOCK`) are `flock` locks too. There is no timeout, no config option and no environment variable.
- **One lock per entry.** A launch holds the tiling entry's lock while it tiles, releases it, then holds its feature entry's lock while it extracts. Two launches with different encoders on the same slides wait for each other only while one of them tiles. A slide or patient extraction also writes to the tile entry it aggregates from, so it holds that entry's lock inside its own. No launch takes them in the other order.
- **Check first, lock only to write.** A launch reads an entry without the lock, in a mode that writes nothing. When every sample it needs is there, it is a cache hit and it never locks. Otherwise it takes the lock, resolves the entry again under it, and extracts what is still missing. A waiter thus gets a cache hit when its holder finishes, or resumes what a holder that died left.
- **A sample is listed only after its payload is complete.** A launch that reads without the lock may read an entry while another launch writes it. Feature entries commit a sample's signature after its payload is written. A tiling entry now writes its artifacts and its `process_list.csv` through a staging file and a rename.
- **The holder names itself.** It writes its host, process id and start time into the lock file. A waiter logs one line that names the entry and the holder when it starts to wait, and one line when it gets the lock. Nothing goes through the extraction progress hook.
- **The lock file stays.** An entry that is extracted again from scratch is emptied but keeps `entry.lock`: a waiter holds that file open, and a new file would let a later launch in beside it. `.fold_prepare.lock` is no longer deleted either: with independent launches, no launch knows whether another one still needs it. A directory that holds only a lock file is no entry.
- **The run directory's lock is outside, an entry's lock inside.** Every launch that prepares into a run directory takes `.fold_prepare.lock`, whether a `devices` launch spawned it or not. It takes entry locks only while it holds it.
- **A refused lock is a warning.** Where the file system refuses `flock`, soma logs a warning and goes on without the lock, as before.

## Considered and rejected

- **Share the work between launches.** Each launch would claim a part of the missing samples. It needs per-sample claims, a way to hand slide2vec a part of an entry, and a rule for a claim whose holder died. Launches that each extract a disjoint part of one entry are left for later.
- **Claim files with a heartbeat.** They would work where `flock` does not, but a launch must decide when a claim is stale. A launch that is slow to load its encoder would lose its claim, and a dead one would block the others until its heartbeat expires.
- **One lock per cache root.** Launches with different encoders would wait for each other during the whole extraction, not only during tiling.
- **Lock on every read.** A cache hit would wait for unrelated writes to the entry, and every hit would create a lock file.
- **A timeout.** A launch that waits cannot tell a long extraction from a stuck one. A user who wants to stop waiting stops the launch.

## Consequences

- A launch whose samples are all in an entry reads it while another launch writes it, and is not slowed down.
- Launches that need different samples of one entry take turns: the second extracts its samples after the first is done.
- On a network share mounted `soft`, such as the CIFS share, a network cut can make the server drop a lock while its holder still runs. The launches then race as they did without the lock. soma does not detect it.
- The lock has been tested on a local disk only. Whether it holds between machines on a network share is still to be checked.
- After a slide2vec upgrade, the first hit on an entry takes its lock once, to record the version it verified the entry with.
- ROI sampling entries take no lock. Each of their files is written through a staging file, and two launches write the same content, except `manifest.csv`, which keeps the rows of the last launch to write it.
