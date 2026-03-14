# PhaseSkateBenchmark

Cross-language benchmark suite for [PhaseSkate](https://github.com/dansprague/PhaseSkate) — comparing HMC/NUTS performance across Julia, Python (BlackJAX/NumPyro), R (CmdStan), and Stan.

## Benchmarks

### JointALM (177 parameters)
- `bench_phaseskate.jl` — PhaseSkate (Julia)
- `bench_blackjax.py` — BlackJAX (Python/JAX)
- `bench_stan.R` — CmdStanR
- `compare.jl` — Results comparison

### Survival frailty
- `survival/` — Weibull survival model benchmarks

### Scaling
- `scaling/` — Parameter-count scaling experiments

## Usage

```bash
# Generate shared dataset
julia generate_data.jl

# Run each backend
julia bench_phaseskate.jl
JAX_PLATFORMS=cpu python bench_blackjax.py
Rscript bench_stan.R

# Compare results
julia compare.jl
```

## License

MIT
