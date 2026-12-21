# Optimization Todo

- [x] Start with non-TT work only.
- [x] Inspect `docs/implementation_new.md` and the current CUDA path.
- [x] Implement the first low-risk speed win: avoid materializing legal move lists when only counts are needed, and short-circuit hot `depth == 1/2` perft cases.
- [ ] Measure CPU and GPU node-rate impact on representative depths.
- [ ] Profile whether `make_move()` occupancy recomputation is still a top cost.
- [ ] Revisit split-depth defaults so frontier batches are large enough to hide launch overhead.
- [ ] If move generation remains hot, benchmark alternate slider backends without touching TT work.

## Migration Tracker

- Active performance migration plan: `docs/perf_impl.md`
- Current status: architecture comparison done, implementation work not started.
